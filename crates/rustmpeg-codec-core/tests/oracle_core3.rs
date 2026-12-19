//! Oracle tests for the libavcodec core/framework ports added in wave 171
//! (`PROGRESS.json` entries):
//!
//! * `libavcodec/mpeg4audio.c` + `libavcodec/mpeg4audio_sample_rates.c`
//!   ([`rustmpeg_codec_core::mpeg4audio`])
//! * `libavcodec/hashtable.c` ([`rustmpeg_codec_core::hashtable`])
//! * `libavcodec/utils.c` ([`rustmpeg_codec_core::utils`])
//! * `libavcodec/codec_par.c` ([`rustmpeg_codec_core::codec_par`])
//!
//! The oracle is the C semantics (hand-derived vectors, the Robin Hood
//! invariants, the documented `avpriv_find_start_code` scanning contract)
//! plus the system ffmpeg CLI where a behaviour is observable: the
//! MPEG-4 AudioSpecificConfig parser is cross-checked against an ADTS stream
//! produced by the ffmpeg 9.1 AAC encoder (ADTS profile/sampling index/
//! channel config are the same fields the ASC carries).

use std::collections::BTreeMap;

use rustmpeg_codec_core::avcodec::{self, AVCodec, AVCodecKind};
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::{
    self, field_order, AVCodecParameters, ChannelLayout, AV_LEVEL_UNKNOWN, AV_PROFILE_UNKNOWN,
};
use rustmpeg_codec_core::hashtable::{self, FFHashtableContext};
use rustmpeg_codec_core::mpeg4audio::{self, aot, MPEG4AudioConfig};
use rustmpeg_codec_core::profiles::AVProfile;
use rustmpeg_codec_core::utils::{self, matrix_encoding, pix};
use rustmpeg_util::{
    av_frame_new_side_data, frame_side_data, AVRational, AVFrame, AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_NV12, AV_PIX_FMT_RGB24, AV_PIX_FMT_YUV420P, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16P,
    AV_SAMPLE_FMT_S64P, AV_SAMPLE_FMT_U8P,
};

// ---------------------------------------------------------------------------
// Bit helpers
// ---------------------------------------------------------------------------

/// MSB-first bit writer used to build AudioSpecificConfig payloads.
#[derive(Default)]
struct BitWriter {
    bits: Vec<u8>,
}

impl BitWriter {
    fn put(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.bits.push(((v >> i) & 1) as u8);
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.bits.len().div_ceil(8)];
        for (i, bit) in self.bits.iter().enumerate() {
            if *bit != 0 {
                out[i / 8] |= 0x80 >> (i % 8);
            }
        }
        out
    }
}

/// MSB-first bit reader for verifying SEI payload layouts.
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn get(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let byte = self.data[self.pos / 8];
            v = (v << 1) | u32::from((byte >> (7 - (self.pos % 8))) & 1);
            self.pos += 1;
        }
        v
    }
}

// ---------------------------------------------------------------------------
// libavcodec/mpeg4audio.c
// ---------------------------------------------------------------------------

/// Parse an AudioSpecificConfig built from `(bit count, value)` entries.
fn parse_asc(entries: &[(u32, u32)], sync_extension: bool) -> (i32, MPEG4AudioConfig) {
    let mut bw = BitWriter::default();
    for &(n, v) in entries {
        bw.put(n, v);
    }
    let data = bw.bytes();
    let mut c = MPEG4AudioConfig::default();
    let ret = mpeg4audio::avpriv_mpeg4audio_get_config2(
        &mut c,
        &data,
        data.len(),
        sync_extension,
    );
    (ret, c)
}

#[test]
fn mpeg4audio_aac_lc_stereo_and_mono() {
    // object_type=2, sampling_index=4 (44100), chan_config=2, frame_length_short=0
    let (ret, c) = parse_asc(&[(5, 2), (4, 4), (4, 2), (1, 0)], true);
    assert_eq!(ret, 13, "specific config is 13 bits");
    assert_eq!(c.object_type, aot::AOT_AAC_LC);
    assert_eq!(c.sampling_index, 4);
    assert_eq!(c.sample_rate, 44100);
    assert_eq!(c.chan_config, 2);
    assert_eq!(c.channels, 2);
    assert_eq!(c.sbr, -1);
    // stereo: channels & ~1 != 0 limits implicit PS
    assert_eq!(c.ps, 0);
    assert_eq!(c.ext_object_type, aot::AOT_NULL);
    assert_eq!(c.ext_sample_rate, 0);
    assert_eq!(c.frame_length_short, 0);
    assert_eq!(c.frame_length, 1024);

    // mono keeps the implicit PS marker (-1)
    let (ret, c) = parse_asc(&[(5, 2), (4, 4), (4, 1), (1, 0)], true);
    assert_eq!(ret, 13);
    assert_eq!(c.channels, 1);
    assert_eq!(c.ps, -1);

    // chan_config 13 maps to 24 channels through ff_mpeg4audio_channels
    let (_, c) = parse_asc(&[(5, 2), (4, 4), (4, 13), (1, 0)], true);
    assert_eq!(c.channels, 24);
}

#[test]
fn mpeg4audio_he_aac_keeps_implicit_ps() {
    // SBR: object_type 5, rate index 4, stereo, ext rate index 7 (22050),
    // inner object type 2, frame_length_short 0.
    let (ret, c) = parse_asc(&[(5, 5), (4, 4), (4, 2), (4, 7), (5, 2), (1, 0)], true);
    assert_eq!(ret, 22, "specific index is after the inner object type");
    assert_eq!(c.object_type, aot::AOT_AAC_LC);
    assert_eq!(c.ext_object_type, aot::AOT_SBR);
    assert_eq!(c.sbr, 1);
    assert_eq!(c.sample_rate, 44100);
    assert_eq!(c.ext_sampling_index, 7);
    assert_eq!(c.ext_sample_rate, 22050);
    assert_eq!(c.frame_length, 1024);
    // HE-AAC stereo: even channel count zeroes the implicit PS marker
    assert_eq!(c.ps, 0);

    // HE-AAC mono: the implicit PS marker survives
    let (_, c) = parse_asc(&[(5, 5), (4, 4), (4, 1), (4, 7), (5, 2), (1, 0)], true);
    assert_eq!(c.channels, 1);
    assert_eq!(c.sbr, 1);
    assert_eq!(c.ps, -1);
}

#[test]
fn mpeg4audio_channel_config_15_is_invalid() {
    let (ret, c) = parse_asc(&[(5, 2), (4, 4), (4, 15)], true);
    assert_eq!(ret, rustmpeg_util::error::AVERROR_INVALIDDATA);
    assert_eq!(c.chan_config, 15);
    assert_eq!(c.channels, 0);
}

#[test]
fn mpeg4audio_explicit_sample_rate_keeps_index_15() {
    let (ret, c) = parse_asc(&[(5, 2), (4, 15), (24, 48000), (4, 2), (1, 0)], true);
    // 5 (object) + 4 (index) + 24 (rate) + 4 (chan)
    assert_eq!(ret, 37);
    assert_eq!(c.sampling_index, 15);
    assert_eq!(c.sample_rate, 48000);
    assert_eq!(c.channels, 2);
}

#[test]
fn mpeg4audio_usac_frame_length() {
    // escape object type: 31 + 10 = 42 (USAC)
    let (ret, c) = parse_asc(
        &[(5, 31), (6, 10), (4, 4), (4, 2), (5, 0), (3, 0)],
        true,
    );
    assert_eq!(ret, 19);
    assert_eq!(c.object_type, aot::AOT_USAC);
    assert_eq!(c.frame_length_short, 1);
    assert_eq!(c.frame_length, 768); // 768 * 1 / 1
}

#[test]
fn mpeg4audio_als_overrides_rate_and_channels() {
    let entries = [
        (5, 31),
        (6, 4), // object type 36 = ALS
        (4, 4),
        (4, 2),
        (5, 0),          // skipped
        (24, 0),         // != '\0ALS' -> skipped
        (32, 0x414C5300), // 'ALS\0'
        (32, 48000),     // sample rate override
        (32, 0),         // number of samples (skipped)
        (16, 5),         // channels - 1
    ];
    let mut bw = BitWriter::default();
    for &(n, v) in &entries {
        bw.put(n, v);
    }
    let data = bw.bytes();
    let mut c = MPEG4AudioConfig::default();
    let ret = mpeg4audio::avpriv_mpeg4audio_get_config2(&mut c, &data, data.len(), true); println!("data={data:02x?} c={c:?} ret={ret}"); // 5+6+4+4 (header) + 5+24 (ALS pre-skip) = 48
    assert_eq!(ret, 48);
    assert_eq!(c.object_type, aot::AOT_ALS);
    assert_eq!(c.sample_rate, 48000);
    assert_eq!(c.chan_config, 0);
    assert_eq!(c.channels, 6);
}

#[test]
fn mpeg4audio_sync_extension() {
    // mono AAC-LC, then 0x2b7 SBR extension with PS 0x548.
    let (ret, c) = parse_asc(
        &[
            (5, 2),
            (4, 4),
            (4, 1),
            (1, 0),
            (11, 0x2b7),
            (5, 5), // extension object type SBR
            (1, 1), // sbr present
            (4, 7), // extension sample rate index
            (11, 0x548),
            (1, 1), // ps
        ],
        true,
    );
    assert_eq!(ret, 13);
    assert_eq!(c.ext_object_type, aot::AOT_SBR);
    assert_eq!(c.sbr, 1);
    assert_eq!(c.ext_sampling_index, 7);
    assert_eq!(c.ext_sample_rate, 22050);
    assert_eq!(c.ps, 1);

    // Same stream without sync_extension: the extension is not parsed.
    let (ret, c) = parse_asc(
        &[
            (5, 2),
            (4, 4),
            (4, 1),
            (1, 0),
            (11, 0x2b7),
            (5, 5),
            (1, 1),
            (4, 7),
            (11, 0x548),
            (1, 1),
        ],
        false,
    );
    assert_eq!(ret, 13);
    assert_eq!(c.ext_object_type, aot::AOT_NULL);
    assert_eq!(c.sbr, -1);
    assert_eq!(c.ps, -1);
}

#[test]
fn mpeg4audio_empty_buffer_is_invalid() {
    let mut c = MPEG4AudioConfig::default();
    assert_eq!(
        mpeg4audio::avpriv_mpeg4audio_get_config2(&mut c, &[], 0, false),
        rustmpeg_util::error::AVERROR_INVALIDDATA
    );
    // init_get_bits8 rejects sizes above INT_MAX / 8 with AVERROR(EINVAL)
    assert_eq!(
        mpeg4audio::avpriv_mpeg4audio_get_config2(&mut c, &[0], i32::MAX as usize / 8 + 1, false),
        -22
    );
}

/// ffmpeg CLI oracle: the ADTS header written by ffmpeg's AAC encoder carries
/// object type - 1, sampling index and channel config. Building the equivalent
/// AudioSpecificConfig and parsing it must reproduce those values and the
/// channel count ffmpeg reports for the stream.
#[test]
fn mpeg4audio_cli_adts_oracle() {
    let out = std::process::Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.1",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-f",
            "adts",
            "pipe:1",
        ])
        .output();
    let Ok(out) = out else {
        return; // ffmpeg not on PATH: documented skip
    };
    if !out.status.success() || out.stdout.len() < 7 {
        return;
    }
    let data = &out.stdout;
    assert_eq!(data[0], 0xFF);
    assert_eq!(data[1] & 0xF0, 0xF0, "ADTS syncword");
    let profile = (data[2] >> 6) & 0x3;
    let sf_index = (data[2] >> 2) & 0x0F;
    let chan_config = ((data[2] & 1) << 2) | ((data[3] >> 6) & 0x3);

    let mut bw = BitWriter::default();
    bw.put(5, u32::from(profile) + 1);
    bw.put(4, u32::from(sf_index));
    bw.put(4, u32::from(chan_config));
    bw.put(1, 0);
    let asc = bw.bytes();

    let mut c = MPEG4AudioConfig::default();
    let ret = mpeg4audio::avpriv_mpeg4audio_get_config2(&mut c, &asc, asc.len(), true);
    assert_eq!(ret, 13);
    assert_eq!(c.object_type, i32::from(profile) + 1);
    assert_eq!(c.sampling_index, i32::from(sf_index));
    assert_eq!(
        c.sample_rate,
        mpeg4audio::FF_MPEG4AUDIO_SAMPLE_RATES[usize::from(sf_index)]
    );
    assert_eq!(
        c.channels,
        i32::from(mpeg4audio::FF_MPEG4AUDIO_CHANNELS[usize::from(chan_config)])
    );
}

// ---------------------------------------------------------------------------
// libavcodec/hashtable.c
// ---------------------------------------------------------------------------

fn hkey(v: u32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn hval(v: u32) -> Vec<u8> {
    (u64::from(v) | 0x1100_0000_0000_0000).to_le_bytes().to_vec()
}

fn ht_set(ctx: &mut Option<FFHashtableContext>, k: &[u8], v: &[u8]) -> i32 {
    hashtable::ff_hashtable_set(ctx.as_mut().unwrap(), k, v)
}

fn ht_get(ctx: &Option<FFHashtableContext>, k: &[u8]) -> (i32, Vec<u8>) {
    let mut out = vec![0xEEu8; 8];
    let ret = hashtable::ff_hashtable_get(ctx.as_ref().unwrap(), k, &mut out);
    (ret, out)
}

fn ht_delete(ctx: &mut Option<FFHashtableContext>, k: &[u8]) -> i32 {
    hashtable::ff_hashtable_delete(ctx.as_mut().unwrap(), k)
}

#[test]
fn hashtable_lifecycle_and_full_table() {
    let mut ctx = None;
    assert_eq!(hashtable::ff_hashtable_alloc(&mut ctx, 4, 8, 3), 0);
    assert_eq!(ctx.as_ref().unwrap().max_entries(), 3);

    assert_eq!(ht_set(&mut ctx, &hkey(1), &hval(10)), 1);
    assert_eq!(ht_set(&mut ctx, &hkey(2), &hval(20)), 1);
    assert_eq!(ht_set(&mut ctx, &hkey(3), &hval(30)), 1);
    assert_eq!(ctx.as_ref().unwrap().nb_entries(), 3);

    // full: a new key cannot be inserted, an update still succeeds
    assert_eq!(ht_set(&mut ctx, &hkey(4), &hval(40)), 0);
    assert_eq!(ht_set(&mut ctx, &hkey(2), &hval(21)), 1);
    assert_eq!(ctx.as_ref().unwrap().nb_entries(), 3);

    assert_eq!(ht_get(&ctx, &hkey(1)).0, 1);
    assert_eq!(ht_get(&ctx, &hkey(2)), (1, hval(21)));
    assert_eq!(ht_get(&ctx, &hkey(3)).0, 1);
    assert_eq!(ht_get(&ctx, &hkey(4)), (0, vec![0xEE; 8]));

    assert_eq!(ht_delete(&mut ctx, &hkey(4)), 0);
    assert_eq!(ht_delete(&mut ctx, &hkey(2)), 1);
    assert_eq!(ht_get(&ctx, &hkey(2)).0, 0);
    assert_eq!(ht_set(&mut ctx, &hkey(4), &hval(40)), 1);

    hashtable::ff_hashtable_clear(ctx.as_mut().unwrap());
    assert_eq!(ctx.as_ref().unwrap().nb_entries(), 0);
    assert_eq!(ht_get(&ctx, &hkey(1)).0, 0);

    hashtable::ff_hashtable_freep(&mut ctx);
    assert!(ctx.is_none());
}

#[test]
fn hashtable_alloc_rejects_size_wraparound() {
    let mut ctx = None;
    // keyval_size wraps below key_size
    assert_eq!(
        hashtable::ff_hashtable_alloc(&mut ctx, usize::MAX, 1, 4),
        hashtable::AVERROR_ERANGE
    );
    assert!(ctx.is_none());
}

#[test]
fn hashtable_collision_robin_hood() {
    // max_entries 4: collect keys whose CRC home slot is 0 so every insert
    // exercises Robin Hood displacement.
    let max = 4usize;
    let mut keys = Vec::new();
    let mut v = 0u32;
    while keys.len() < 5 {
        let k = hkey(v);
        if rustmpeg_util::av_crc_with(rustmpeg_util::AvCrcId::Crc32Ieee, 0, &k) as usize % max == 0 {
            keys.push(k);
        }
        v += 1;
    }
    let mut ctx = None;
    assert_eq!(hashtable::ff_hashtable_alloc(&mut ctx, 4, 8, max), 0);
    for (i, k) in keys.iter().take(4).enumerate() {
        assert_eq!(ht_set(&mut ctx, k, &hval(i as u32)), 1);
    }
    assert_eq!(ht_set(&mut ctx, &keys[4], &hval(9)), 0);
    for (i, k) in keys.iter().take(4).enumerate() {
        assert_eq!(ht_get(&ctx, k), (1, hval(i as u32)));
    }
    // deleting a displaced entry shifts its followers
    assert_eq!(ht_delete(&mut ctx, &keys[1]), 1);
    assert_eq!(ht_get(&ctx, &keys[1]).0, 0);
    for i in [0usize, 2, 3] {
        assert_eq!(ht_get(&ctx, &keys[i]), (1, hval(i as u32)));
    }
    assert_eq!(ht_set(&mut ctx, &keys[4], &hval(9)), 1);
    assert_eq!(ht_get(&ctx, &keys[4]), (1, hval(9)));
}

/// Differential model test: the C API contract against `BTreeMap`.
#[test]
fn hashtable_matches_map_model() {
    let max = 16usize;
    let mut ctx = None;
    assert_eq!(hashtable::ff_hashtable_alloc(&mut ctx, 4, 8, max), 0);
    let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed
    };

    for step in 0..4000 {
        let key = hkey(next() % 24);
        let value = hval(next());
        match next() % 10 {
            0..=5 => {
                let expected = i32::from(model.contains_key(&key) || model.len() < max);
                if expected != 0 {
                    model.insert(key.clone(), value.clone());
                }
                assert_eq!(ht_set(&mut ctx, &key, &value), expected, "set step {step}");
            }
            6..=8 => {
                let (ret, got) = ht_get(&ctx, &key);
                match model.get(&key) {
                    Some(v) => {
                        assert_eq!(ret, 1, "get step {step}");
                        assert_eq!(&got, v, "get step {step}");
                    }
                    None => assert_eq!(ret, 0, "get step {step}"),
                }
            }
            _ => {
                let expected = i32::from(model.remove(&key).is_some());
                assert_eq!(ht_delete(&mut ctx, &key), expected, "delete step {step}");
            }
        }
        assert_eq!(
            ctx.as_ref().unwrap().nb_entries(),
            model.len(),
            "entry count step {step}"
        );
        if step % 500 == 499 {
            hashtable::ff_hashtable_clear(ctx.as_mut().unwrap());
            model.clear();
        }
    }
}

// ---------------------------------------------------------------------------
// libavcodec/utils.c
// ---------------------------------------------------------------------------

#[test]
fn xiphlacing_writes_255_chunks() {
    let mut s = [0u8; 8];
    assert_eq!(utils::av_xiphlacing(&mut s, 0), 1);
    assert_eq!(s[0], 0);
    assert_eq!(utils::av_xiphlacing(&mut s, 254), 1);
    assert_eq!(s[0], 254);
    assert_eq!(utils::av_xiphlacing(&mut s, 255), 2);
    assert_eq!(&s[..2], &[255, 0]);
    assert_eq!(utils::av_xiphlacing(&mut s, 510), 3);
    assert_eq!(&s[..3], &[255, 255, 0]);
    assert_eq!(utils::av_xiphlacing(&mut s, 511), 3);
    assert_eq!(&s[..3], &[255, 255, 1]);
}

#[test]
fn match_2uint16_first_index_or_size() {
    let tab = [[1u16, 2], [3, 4], [3, 4]];
    assert_eq!(utils::ff_match_2uint16(&tab, 3, 1, 2), 0);
    assert_eq!(utils::ff_match_2uint16(&tab, 3, 3, 4), 1);
    assert_eq!(utils::ff_match_2uint16(&tab, 3, 9, 9), 3);
    assert_eq!(utils::ff_match_2uint16(&tab, 1, 3, 4), 1);
}

#[test]
fn pcm_codec_mapping() {
    use rustmpeg_util::{
        AV_SAMPLE_FMT_DBLP, AV_SAMPLE_FMT_FLTP, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_U8,
    };
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_S16, 0), AV_CODEC_ID_PCM_S16LE);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_S16, 1), AV_CODEC_ID_PCM_S16BE);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_S16P, 1), AV_CODEC_ID_PCM_S16BE);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_U8, 0), AV_CODEC_ID_PCM_U8);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_U8P, 1), AV_CODEC_ID_PCM_U8);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_S32, 1), AV_CODEC_ID_PCM_S32BE);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_FLTP, 0), AV_CODEC_ID_PCM_F32LE);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_DBLP, 1), AV_CODEC_ID_PCM_F64BE);
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_S64P, 0), AV_CODEC_ID_PCM_S64LE);
    assert_eq!(utils::av_get_pcm_codec(99, 0), AV_CODEC_ID_NONE);
    // out-of-range `be` falls back to native endianness
    let native = if cfg!(target_endian = "big") {
        AV_CODEC_ID_PCM_S16BE
    } else {
        AV_CODEC_ID_PCM_S16LE
    };
    assert_eq!(utils::av_get_pcm_codec(AV_SAMPLE_FMT_S16, 7), native);
}

fn audio_par(codec_id: i32) -> AVCodecParameters {
    let mut p = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, codec_id);
    p.ch_layout = ChannelLayout::from_mask(0x3);
    p
}

#[test]
fn audio_frame_duration_table() {
    // exact bits per sample: frame_bytes * 8 / (bps * ch)
    assert_eq!(
        utils::av_get_audio_frame_duration2(&audio_par(AV_CODEC_ID_PCM_S16LE), 4000),
        1000
    );
    // fixed packet durations
    assert_eq!(
        utils::av_get_audio_frame_duration2(&audio_par(AV_CODEC_ID_AC3), 0),
        1536
    );
    assert_eq!(
        utils::av_get_audio_frame_duration2(&audio_par(AV_CODEC_ID_ADPCM_ADX), 0),
        32
    );
    // sample-rate derived
    let mut p = audio_par(AV_CODEC_ID_MP3);
    p.sample_rate = 44100;
    assert_eq!(utils::av_get_audio_frame_duration2(&p, 0), 1152);
    p.sample_rate = 22050;
    assert_eq!(utils::av_get_audio_frame_duration2(&p, 0), 576);
    let mut p = audio_par(AV_CODEC_ID_TTA);
    p.sample_rate = 44100;
    assert_eq!(utils::av_get_audio_frame_duration2(&p, 0), 46080);
    // frame_bytes/channels/block_align path
    let mut p = audio_par(AV_CODEC_ID_ADPCM_MS);
    p.block_align = 500;
    assert_eq!(utils::av_get_audio_frame_duration2(&p, 1000), 976);
    let mut p = audio_par(AV_CODEC_ID_ADPCM_IMA_WAV);
    p.block_align = 1024;
    p.bits_per_coded_sample = 4;
    assert_eq!(utils::av_get_audio_frame_duration2(&p, 2048), 2034);
    // WMA CBR fallback
    let mut p = audio_par(AV_CODEC_ID_WMAV1);
    p.bit_rate = 128_000;
    p.sample_rate = 44100;
    p.block_align = 1024;
    assert_eq!(utils::av_get_audio_frame_duration2(&p, 2048), 5644);
    // frame_size fallback for an unknown codec
    let mut p = audio_par(AV_CODEC_ID_NONE);
    p.frame_size = 1024;
    assert_eq!(utils::av_get_audio_frame_duration2(&p, 100), 1024);
    // negative results clamp to 0
    assert_eq!(
        utils::av_get_audio_frame_duration2(&audio_par(AV_CODEC_ID_NONE), 0),
        0
    );
}

#[test]
fn audio_frame_duration_from_context() {
    let mut ctx = avcodec::avcodec_alloc_context3(None);
    ctx.codec_id = AV_CODEC_ID_AC3;
    assert_eq!(utils::av_get_audio_frame_duration(&ctx, 0), 1536);
    ctx.codec_id = AV_CODEC_ID_PCM_S16LE;
    ctx.set_ch_layout(&rustmpeg_util::AVChannelLayout {
        order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE,
        nb_channels: 2,
        mask: 0x3,
        map: Vec::new(),
    });
    assert_eq!(utils::av_get_audio_frame_duration(&ctx, 4000), 1000);
}

/// Independent formulation of the `avpriv_find_start_code` contract: scan
/// `state` bytes followed by `buf` for the first `00 00 01` whose 01 is at
/// index >= 3, then return `min(j-2, end)` and the 4-byte window ending there.
fn ref_find_start_code(state: u32, buf: &[u8]) -> (usize, u32) {
    let end = buf.len();
    let mut combined = state.to_be_bytes().to_vec();
    combined.extend_from_slice(buf);
    let mut found = None;
    let mut j = 3usize;
    while j <= end + 2 {
        if combined[j - 2] == 0 && combined[j - 1] == 0 && combined[j] == 1 {
            found = Some(j);
            break;
        }
        j += 1;
    }
    let ret = match found {
        Some(j) => (j - 2).min(end),
        None => end,
    };
    let mut st = [0u8; 4];
    st.copy_from_slice(&combined[ret..ret + 4]);
    (ret, u32::from_be_bytes(st))
}

#[test]
fn find_start_code_matches_contract() {
    // explicit vectors
    let (ret, state) = {
        let mut st = 0u32;
        let ret = utils::avpriv_find_start_code(&[0, 0, 1, 0xB3], &mut st);
        (ret, st)
    };
    assert_eq!(ret, 4);
    assert_eq!(state, 0x0000_01B3);

    let (ret, state) = {
        let mut st = 0x0000_0001; // 00 00 01 already in the window
        let ret = utils::avpriv_find_start_code(&[0xB3, 0x11, 0x22], &mut st);
        (ret, st)
    };
    assert_eq!(ret, 1);
    assert_eq!(state, 0x0000_01B3);

    // empty buffer leaves the state untouched
    let mut st = 0xDEAD_BEEF;
    assert_eq!(utils::avpriv_find_start_code(&[], &mut st), 0);
    assert_eq!(st, 0xDEAD_BEEF);

    // random differential against the contract
    let mut seed = 0xC0FF_EE00u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        seed
    };
    for _ in 0..300 {
        let len = (next() % 40) as usize;
        let buf: Vec<u8> = (0..len)
            .map(|_| {
                // bias towards zero bytes so start codes occur
                match next() % 4 {
                    0 => 0,
                    1 => 1,
                    _ => (next() & 0xFF) as u8,
                }
            })
            .collect();
        let state = next();
        let expected = ref_find_start_code(state, &buf);
        let mut got_state = state;
        let got = utils::avpriv_find_start_code(&buf, &mut got_state);
        assert_eq!((got, got_state), expected, "buf={buf:?} state={state:#x}");
    }
}

#[test]
fn codec_predicates() {
    let base = AVCodec {
        name: "x",
        long_name: "x",
        media_type: AVMEDIA_TYPE_AUDIO,
        id: AV_CODEC_ID_AAC,
        capabilities: 0,
        kind: AVCodecKind::Decoder,
    };
    assert_eq!(utils::av_codec_is_decoder(Some(&base)), 1);
    assert_eq!(utils::av_codec_is_encoder(Some(&base)), 0);
    let enc = AVCodec {
        kind: AVCodecKind::Encoder,
        ..base
    };
    assert_eq!(utils::av_codec_is_encoder(Some(&enc)), 1);
    assert_eq!(utils::av_codec_is_decoder(Some(&enc)), 0);
    assert_eq!(utils::av_codec_is_encoder(None), 0);
    assert_eq!(utils::av_codec_is_decoder(None), 0);
}

#[test]
fn profile_name_lookup() {
    let profiles = [
        AVProfile {
            profile: rustmpeg_codec_core::profiles::AV_PROFILE_AAC_LOW,
            name: Some("LC"),
        },
        rustmpeg_codec_core::profiles::AV_PROFILE_TERMINATOR,
    ];
    assert_eq!(
        utils::av_get_profile_name(&profiles, rustmpeg_codec_core::profiles::AV_PROFILE_AAC_LOW),
        Some("LC")
    );
    assert_eq!(utils::av_get_profile_name(&profiles, 12345), None);
    assert_eq!(utils::av_get_profile_name(&profiles, AV_PROFILE_UNKNOWN), None);
    assert_eq!(utils::av_get_profile_name(&[], 1), None);
}

#[test]
fn set_sar_validates_and_clamps() {
    let mut ctx = avcodec::avcodec_alloc_context3(None);
    ctx.set_width_height(640, 480);
    assert_eq!(utils::ff_set_sar(&mut ctx, AVRational::new(4, 3)), 0);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(4, 3));
    // denominator <= 0 is invalid: error returned, SAR reset to 0/1
    assert_eq!(utils::ff_set_sar(&mut ctx, AVRational::new(1, 0)), -22);
    assert_eq!(ctx.sample_aspect_ratio(), AVRational::new(0, 1));
}

#[test]
fn matrix_encoding_side_data_created_and_updated() {
    let mut frame = AVFrame::new();
    assert_eq!(
        utils::ff_side_data_update_matrix_encoding(&mut frame, matrix_encoding::DPLII),
        0
    );
    let sd = rustmpeg_util::av_frame_get_side_data(&frame, frame_side_data::MATRIXENCODING)
        .expect("side data created");
    assert_eq!(sd.size(), 4);
    assert_eq!(i32::from_ne_bytes(sd.data().try_into().unwrap()), 2);

    assert_eq!(
        utils::ff_side_data_update_matrix_encoding(&mut frame, matrix_encoding::DOLBY),
        0
    );
    assert_eq!(frame.side_data.len(), 1, "updated in place, not appended");
    let sd = rustmpeg_util::av_frame_get_side_data(&frame, frame_side_data::MATRIXENCODING)
        .expect("side data present");
    assert_eq!(i32::from_ne_bytes(sd.data().try_into().unwrap()), 1);
}

#[test]
fn bits_per_pixel_from_descriptor() {
    let desc = rustmpeg_util::av_pix_fmt_desc_get(AV_PIX_FMT_YUV420P).unwrap();
    assert_eq!(utils::av_get_bits_per_pixel(desc), 12);
    let desc = rustmpeg_util::av_pix_fmt_desc_get(AV_PIX_FMT_RGB24).unwrap();
    assert_eq!(utils::av_get_bits_per_pixel(desc), 24);
    let desc = rustmpeg_util::av_pix_fmt_desc_get(AV_PIX_FMT_GRAY8).unwrap();
    assert_eq!(utils::av_get_bits_per_pixel(desc), 8);
}

#[test]
fn align_dimensions2_by_format_and_codec() {
    let mut ctx = avcodec::avcodec_alloc_context3(None);
    let mut lines = [0i32; 8];

    // H.264 + YUV420P: 16x32 alignment, then +2 rows and min width 32
    ctx.codec_id = AV_CODEC_ID_H264;
    ctx.set_pix_fmt(AV_PIX_FMT_YUV420P);
    let (mut w, mut h) = (33, 17);
    utils::avcodec_align_dimensions2(&ctx, &mut w, &mut h, &mut lines);
    assert_eq!((w, h), (48, 34));
    assert_eq!(&lines[..4], &[64, 64, 64, 64]);

    // Cinepak + RGB24: 4x4 alignment
    ctx.codec_id = AV_CODEC_ID_CINEPAK;
    ctx.set_pix_fmt(AV_PIX_FMT_RGB24);
    let (mut w, mut h) = (30, 10);
    utils::avcodec_align_dimensions2(&ctx, &mut w, &mut h, &mut lines);
    assert_eq!((w, h), (32, 12));

    // SVQ1 + YUV410P: 64x64
    ctx.codec_id = AV_CODEC_ID_SVQ1;
    ctx.set_pix_fmt(pix::AV_PIX_FMT_YUV410P);
    let (mut w, mut h) = (1, 1);
    utils::avcodec_align_dimensions2(&ctx, &mut w, &mut h, &mut lines);
    assert_eq!((w, h), (64, 64));

    // Bayer 8-bit: at least 2x2
    ctx.codec_id = AV_CODEC_ID_NONE;
    ctx.set_pix_fmt(pix::AV_PIX_FMT_BAYER_BGGR8);
    let (mut w, mut h) = (3, 3);
    utils::avcodec_align_dimensions2(&ctx, &mut w, &mut h, &mut lines);
    assert_eq!((w, h), (4, 4));

    // IFF_ILBM forces 16-pixel width alignment even for an unlisted format
    ctx.codec_id = AV_CODEC_ID_IFF_ILBM;
    ctx.set_pix_fmt(AV_PIX_FMT_NV12);
    let (mut w, mut h) = (17, 5);
    utils::avcodec_align_dimensions2(&ctx, &mut w, &mut h, &mut lines);
    assert_eq!((w, h), (32, 6));

    // lowres != 0 also triggers the +2 height / min 32 width path
    ctx.codec_id = AV_CODEC_ID_NONE;
    ctx.set_pix_fmt(AV_PIX_FMT_YUV420P);
    ctx.set_option_int("lowres", 1);
    let (mut w, mut h) = (33, 17);
    utils::avcodec_align_dimensions2(&ctx, &mut w, &mut h, &mut lines);
    assert_eq!((w, h), (48, 34));
}

#[test]
fn align_dimensions_uses_max_linesize_alignment() {
    let mut ctx = avcodec::avcodec_alloc_context3(None);
    ctx.codec_id = AV_CODEC_ID_H264;
    ctx.set_pix_fmt(AV_PIX_FMT_YUV420P);
    let (mut w, mut h) = (33, 17);
    utils::avcodec_align_dimensions(&ctx, &mut w, &mut h);
    // align2: 48x34; chroma linesizes shifted by 1 -> 128 -> width aligned 128
    assert_eq!((w, h), (128, 34));

    ctx.set_pix_fmt(pix::AV_PIX_FMT_GBRP);
    let (mut w, mut h) = (33, 17);
    utils::avcodec_align_dimensions(&ctx, &mut w, &mut h);
    // 48x34, chroma shift 0 -> align 64 -> width 64
    assert_eq!((w, h), (64, 34));
}

#[test]
fn cpb_properties_defaults() {
    let mut size = 0usize;
    let props = utils::av_cpb_properties_alloc(Some(&mut size));
    assert_eq!(size, std::mem::size_of::<utils::AVCPBProperties>());
    assert_eq!(size, 40);
    assert_eq!(props.vbv_delay, u64::MAX);
    assert_eq!(props.max_bitrate, 0);
    assert_eq!(props.min_bitrate, 0);
    assert_eq!(props.avg_bitrate, 0);
    assert_eq!(props.buffer_size, 0);
    let props = utils::av_cpb_properties_alloc(None);
    assert_eq!(props, utils::AVCPBProperties::default());
}

fn timecode_frame(words: &[u32]) -> AVFrame {
    let mut f = AVFrame::new();
    let sd =
        av_frame_new_side_data(&mut f, frame_side_data::S12M_TIMECODE, words.len() * 4).unwrap();
    for (i, w) in words.iter().enumerate() {
        sd.buf.as_mut_slice()[4 * i..4 * i + 4].copy_from_slice(&w.to_ne_bytes());
    }
    f
}

#[test]
fn timecode_sei_layout() {
    // SMPTE 01:02:03:04 (BCD) at 25 fps
    let frame = timecode_frame(&[1, 0x0403_0201, 0, 0]);
    let data = utils::ff_alloc_timecode_sei(Some(&frame), AVRational::new(25, 1), 2).unwrap();
    assert_eq!(data.len(), 2 + 16, "prefix + 16-byte SEI block");
    assert_eq!(&data[..2], &[0, 0]);
    let mut br = BitReader::new(&data[2..]);
    assert_eq!(br.get(2), 1, "num_clock_ts");
    assert_eq!(br.get(1), 1, "clock_timestamp_flag");
    assert_eq!(br.get(1), 1, "units_field_based_flag");
    assert_eq!(br.get(5), 0, "counting_type");
    assert_eq!(br.get(1), 1, "full_timestamp_flag");
    assert_eq!(br.get(1), 0, "discontinuity_flag");
    assert_eq!(br.get(1), 0, "cnt_dropped_flag");
    assert_eq!(br.get(9), 4, "frames");
    assert_eq!(br.get(6), 3, "seconds");
    assert_eq!(br.get(6), 2, "minutes");
    assert_eq!(br.get(5), 1, "hours");
    assert_eq!(br.get(5), 0, "time_offset_length");

    // no side data -> no SEI
    assert!(utils::ff_alloc_timecode_sei(None, AVRational::new(25, 1), 0).is_none());
    assert!(utils::ff_alloc_timecode_sei(Some(&AVFrame::new()), AVRational::new(25, 1), 0).is_none());
}

#[test]
fn timecode_av1_metadata_layout() {
    let frame = timecode_frame(&[1, 0x0403_0201, 0, 0]);
    let data = utils::ff_alloc_timecode_metadata_av1(Some(&frame), AVRational::new(25, 1)).unwrap();
    assert_eq!(data.len(), 5);
    let mut br = BitReader::new(&data);
    assert_eq!(br.get(5), 0, "counting_type");
    assert_eq!(br.get(1), 1, "full_timestamp_flag");
    assert_eq!(br.get(1), 0, "discontinuity_flag");
    assert_eq!(br.get(1), 0, "cnt_dropped_flag");
    assert_eq!(br.get(9), 4, "frames");
    assert_eq!(br.get(6), 3, "seconds");
    assert_eq!(br.get(6), 2, "minutes");
    assert_eq!(br.get(5), 1, "hours");
    assert_eq!(br.get(5), 1, "time_offset_length");
    assert_eq!(br.get(1), 0, "time_offset_value");

    // num_clock_ts == 0 -> no metadata
    let frame = timecode_frame(&[0, 0, 0, 0]);
    assert!(utils::ff_alloc_timecode_metadata_av1(Some(&frame), AVRational::new(25, 1)).is_none());
    assert!(utils::ff_alloc_timecode_metadata_av1(None, AVRational::new(25, 1)).is_none());
}

#[test]
fn guess_coded_bitrate() {
    let mut ctx = avcodec::avcodec_alloc_context3(None);
    ctx.set_width_height(320, 240);
    ctx.set_framerate(AVRational::new(25, 1));
    ctx.set_pix_fmt(AV_PIX_FMT_YUV420P);
    // 12 bits/pixel * 320 * 240 * 25
    assert_eq!(utils::ff_guess_coded_bitrate(&ctx), 23_040_000);

    ctx.set_option_int("bits_per_coded_sample", 8);
    assert_eq!(utils::ff_guess_coded_bitrate(&ctx), 15_360_000);

    // no framerate: falls back to the inverse time base
    ctx.set_option_int("bits_per_coded_sample", 0);
    ctx.set_framerate(AVRational::new(0, 1));
    ctx.set_time_base(AVRational::new(1, 50));
    assert_eq!(utils::ff_guess_coded_bitrate(&ctx), 12 * 320 * 240 * 50);

    // neither -> 0
    ctx.set_time_base(AVRational::new(0, 1));
    assert_eq!(utils::ff_guess_coded_bitrate(&ctx), 0);
}

// ---------------------------------------------------------------------------
// libavcodec/codec_par.c
// ---------------------------------------------------------------------------

#[test]
fn codec_par_alloc_defaults_and_free() {
    let p = codec_par::avcodec_parameters_alloc();
    assert_eq!(p.codec_type, AVMEDIA_TYPE_UNKNOWN);
    assert_eq!(p.codec_id, AV_CODEC_ID_NONE);
    assert_eq!(p.format, -1);
    assert_eq!(p.profile, AV_PROFILE_UNKNOWN);
    assert_eq!(p.level, AV_LEVEL_UNKNOWN);
    assert_eq!(p.sample_aspect_ratio, AVRational::new(0, 1));
    assert_eq!(p.framerate, AVRational::new(0, 1));
    assert_eq!(p.field_order, field_order::UNKNOWN);
    assert_eq!(p.color_primaries, codec_par::color::PRIM_UNSPECIFIED);
    assert_eq!(p.ch_layout.nb_channels, 0);
    assert!(p.extradata.is_empty());

    let mut q = Some(p);
    codec_par::avcodec_parameters_free(&mut q);
    assert!(q.is_none());
    // freeing NULL is a no-op
    codec_par::avcodec_parameters_free(&mut q);
}

#[test]
fn codec_par_copy_is_deep_and_resets_dst() {
    let mut src = codec_par::avcodec_parameters_alloc();
    src.codec_type = AVMEDIA_TYPE_AUDIO;
    src.codec_id = AV_CODEC_ID_AAC;
    src.extradata = vec![0x12, 0x10];
    src.sample_rate = 44100;
    src.ch_layout = ChannelLayout::from_mask(0x3);
    src.bit_rate = 128_000;

    let mut dst = codec_par::avcodec_parameters_alloc();
    dst.extradata = vec![0xAA; 4]; // must be replaced
    codec_par::avcodec_parameters_copy(&mut dst, &src).unwrap();

    assert_eq!(dst.codec_id, AV_CODEC_ID_AAC);
    assert_eq!(dst.sample_rate, 44100);
    assert_eq!(dst.ch_layout.nb_channels, 2);
    assert_eq!(dst.extradata, vec![0x12, 0x10]);
    assert_eq!(dst.bit_rate, 128_000);

    // deep copies: mutating the source does not touch the destination
    src.extradata[0] = 0xFF;
    src.sample_rate = 1;
    assert_eq!(dst.extradata, vec![0x12, 0x10]);
    assert_eq!(dst.sample_rate, 44100);
}

#[test]
fn codec_par_from_context_uses_literal_reset() {
    let ctx = avcodec::avcodec_alloc_context3(None);
    let mut par = codec_par::avcodec_parameters_alloc();
    par.extradata = vec![9, 9, 9];
    par.color_range = 2;

    avcodec::avcodec_parameters_from_context(&mut par, &ctx).unwrap();

    assert_eq!(par.codec_type, AVMEDIA_TYPE_UNKNOWN);
    assert_eq!(par.codec_id, AV_CODEC_ID_NONE);
    assert_eq!(par.format, -1);
    assert_eq!(par.profile, AV_PROFILE_UNKNOWN);
    assert!(par.extradata.is_empty(), "stale extradata cleared");
    assert_eq!(
        par.color_range,
        codec_par::color::RANGE_UNSPECIFIED,
        "stale color range cleared"
    );
}
