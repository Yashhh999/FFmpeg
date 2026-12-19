//! IAMF parsing: literal port of `libavformat/iamf_parse.c` (FFmpeg
//! release/9.1) plus the `get_leb()` helper of `libavcodec/leb.h`.
//!
//! # Mapping onto the workspace model
//!
//! * `void *s` / `void *logctx` are log contexts: `av_log()` diagnostics are
//!   not emitted by format ports in this workspace, so the argument is
//!   dropped (control flow is unchanged - every `av_log` path either
//!   continues or returns the same error it would without logging).
//! * `AVIOContext *pb` is `rustmpeg_format_core::aviobuf::AVIOContext<()>`
//!   over an in-memory buffer (`ffio_init_read_context`), exactly the
//!   `FFIOContext` the C parser creates for each OBU payload.
//! * `AVIAMFParamDefinition` subblocks are a `Vec` (see [`crate::iamf`]);
//!   the C `memcmp()` consistency check becomes a structural comparison.
//! * `IAMFParamDefinition::audio_element` is an index into the context's
//!   audio element list.
//!
//! # Documented limits / traps
//!
//! * C leaves `int ret` uninitialized on some paths (unknown codec tag in
//!   `codec_config_obu()`, the `default:` branch of the parameter loop in
//!   `audio_element_obu()`, the sequence-header `default:` branch of
//!   `read_descriptors()`). Reading it is undefined behaviour in C; the port
//!   initializes it to 0 per iteration, which is what the reference build
//!   observably does.
//! * `mix_presentation_obu()` dereferences the codec config of a referenced
//!   audio element without a NULL check; the port returns
//!   `AVERROR_INVALIDDATA` instead (the C dereference would crash).
//! * Language labels/annotations are `char *` in C; here they are `String`
//!   (lossy UTF-8) because the workspace dictionary stores `String` keys.
//! * `av_malloc` failures are not modelled (Rust allocation aborts).

#![allow(non_upper_case_globals)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_util::error::averror;
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};

/// `ENOSYS` (workspace errno convention).
const ENOSYS: i32 = 38;

use crate::iamf::*;
use crate::isom::{ff_codec_get_id, ff_mp4_read_descr, ff_mp4_obj_type, MP4DecConfigDescrTag, MP4DecSpecificDescrTag};

/// `FLAC_STREAMINFO_SIZE` (`libavcodec/flac.h`).
pub const FLAC_STREAMINFO_SIZE: i32 = 34;

/// `AOT_ESCAPE` (`libavcodec/mpeg4audio.h`).
const AOT_ESCAPE: i32 = 31;

/// `get_leb()` (`libavcodec/leb.h`) over a bit reader.
pub fn get_leb(gb: &mut GetBitContext) -> u32 {
    let mut more;
    let mut i = 0u32;
    let mut leb = 0u32;
    loop {
        let byte = gb.get_bits(8) as i32;
        let bits = (byte & 0x7f) as u32;
        more = byte & 0x80;
        if i <= 4 {
            leb |= bits << (i * 7);
        }
        i += 1;
        if i == 8 || more == 0 {
            break;
        }
    }
    leb
}

/// Output fields of `ff_iamf_parse_obu_header()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IamfObuHeader {
    pub obu_size: u32,
    pub start_pos: i32,
    pub type_: u32,
    pub skip_samples: u32,
    pub discard_padding: u32,
}

/// `ff_iamf_parse_obu_header()`: returns the OBU total size (`int`) and fills
/// `header`.
pub fn ff_iamf_parse_obu_header(
    buf: &[u8],
    buf_size: i32,
    header: &mut IamfObuHeader,
) -> Result<i32, i32> {
    let init_size = buf_size.min(MAX_IAMF_OBU_HEADER_SIZE as i32).max(0) as usize;
    let mut gb = GetBitContext::init_get_bits(&buf[..init_size]);

    header.type_ = gb.get_bits(5);
    gb.get_bits1(); // redundant
    let trimming = gb.get_bits1();
    let extension_flag = gb.get_bits1();

    let mut obu_size = get_leb(&mut gb);
    if obu_size > i32::MAX as u32 {
        return Err(AVERROR_INVALIDDATA);
    }

    let start = gb.get_bits_count() / 8;

    let mut skip = 0u32;
    let mut discard = 0u32;
    if trimming != 0 {
        discard = get_leb(&mut gb); // num_samples_to_trim_at_end
        skip = get_leb(&mut gb); // num_samples_to_trim_at_start
    }
    header.skip_samples = skip;
    header.discard_padding = discard;

    if extension_flag != 0 {
        let extension_bytes = get_leb(&mut gb);
        if extension_bytes > i32::MAX as u32 / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        gb.skip_bits_long((extension_bytes * 8) as i32);
    }

    if gb.bits_left() < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let size = obu_size.wrapping_add(start as u32);
    if size > i32::MAX as u32 {
        return Err(AVERROR_INVALIDDATA);
    }

    obu_size = obu_size.wrapping_sub(gb.get_bits_count() as u32 / 8 - start as u32);
    header.obu_size = obu_size;
    header.start_pos = size.wrapping_sub(obu_size) as i32;

    Ok(size as i32)
}

// ---------------------------------------------------------------------------
// Codec config OBU
// ---------------------------------------------------------------------------

/// `opus_decoder_config()`.
fn opus_decoder_config(
    codec_config: &mut IAMFCodecConfig,
    pb: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    let left = len - pb.avio_tell() as i32;

    if left < 11 || codec_config.audio_roll_distance >= 0 || left > i32::MAX - 8 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut extradata = vec![0u8; left as usize + 8];
    av_wb32(&mut extradata[0..], mkbetag(b'O', b'p', b'u', b's'));
    av_wb32(&mut extradata[4..], mkbetag(b'H', b'e', b'a', b'd'));
    let ret = pb.ffio_read_size(&mut extradata[8..]);
    if ret < 0 {
        return Err(ret);
    }

    codec_config.extradata = extradata;
    codec_config.sample_rate = 48000;

    Ok(())
}

/// `aac_decoder_config()`.
fn aac_decoder_config(
    codec_config: &mut IAMFCodecConfig,
    pb: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    if codec_config.audio_roll_distance >= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut tag = 0i32;
    ff_mp4_read_descr(pb, &mut tag);
    if tag != MP4DecConfigDescrTag {
        return Err(AVERROR_INVALIDDATA);
    }

    let object_type_id = pb.avio_r8();
    if object_type_id != 0x40 {
        return Err(AVERROR_INVALIDDATA);
    }

    let stream_type = pb.avio_r8();
    if ((stream_type >> 2) != 5) || ((stream_type >> 1) & 1) != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    pb.avio_skip(3); // buffer size db
    pb.avio_skip(4); // rc_max_rate
    pb.avio_skip(4); // avg bitrate

    let codec_id = ff_codec_get_id(ff_mp4_obj_type, object_type_id as u32);
    if codec_id != AV_CODEC_ID_NONE && codec_id != codec_config.codec_id {
        return Err(AVERROR_INVALIDDATA);
    }

    let left = ff_mp4_read_descr(pb, &mut tag);
    if tag != MP4DecSpecificDescrTag || left <= 0 || left > len - pb.avio_tell() as i32 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut extradata = vec![0u8; left as usize];
    let ret = pb.ffio_read_size(&mut extradata);
    if ret < 0 {
        return Err(ret);
    }

    let sample_rate = crate::isom::mpeg4audio_get_config2_sample_rate(&extradata)?;
    codec_config.sample_rate = sample_rate;
    if codec_config.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    codec_config.extradata = extradata;

    Ok(())
}

/// `flac_decoder_config()`.
fn flac_decoder_config(
    codec_config: &mut IAMFCodecConfig,
    pb: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    if codec_config.audio_roll_distance != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    pb.avio_skip(4); // METADATA_BLOCK_HEADER

    let left = len - pb.avio_tell() as i32;
    if left < FLAC_STREAMINFO_SIZE {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut extradata = vec![0u8; left as usize];
    let ret = pb.ffio_read_size(&mut extradata);
    if ret < 0 {
        return Err(ret);
    }

    codec_config.sample_rate = (av_rb24(&extradata[10..]) >> 4) as i32;
    if codec_config.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    codec_config.extradata = extradata;

    Ok(())
}

/// `ipcm_decoder_config()`.
fn ipcm_decoder_config(
    codec_config: &mut IAMFCodecConfig,
    pb: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    const SAMPLE_FMT: [[i32; 3]; 2] = [
        [
            AV_CODEC_ID_PCM_S16BE,
            AV_CODEC_ID_PCM_S24BE,
            AV_CODEC_ID_PCM_S32BE,
        ],
        [
            AV_CODEC_ID_PCM_S16LE,
            AV_CODEC_ID_PCM_S24LE,
            AV_CODEC_ID_PCM_S32LE,
        ],
    ];
    let sample_format = pb.avio_r8(); // 0 = BE, 1 = LE
    let sample_size = pb.avio_r8() / 8 - 2; // 16, 24, 32
    // C compares against `2U`: a negative size wraps to a huge unsigned value.
    if sample_format > 1 || !(0..=2).contains(&sample_size) || codec_config.audio_roll_distance != 0
    {
        return Err(AVERROR_INVALIDDATA);
    }

    codec_config.sample_rate = pb.avio_rb32() as i32;
    if codec_config.sample_rate <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    codec_config.codec_id = SAMPLE_FMT[sample_format as usize][sample_size as usize];

    if len - pb.avio_tell() as i32 != 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(())
}

/// `codec_config_obu()`.
pub fn codec_config_obu(
    c: &mut IAMFContext,
    pb: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    let mut buf = vec![0u8; len.max(0) as usize];
    let read = pb.ffio_read_size(&mut buf);
    if read < 0 {
        return Err(read);
    }

    let mut pbc = AVIOContext::ffio_init_read_context(buf, len);

    let codec_config_id = pbc.ffio_read_leb();
    let codec_id = pbc.avio_rb32();
    let nb_samples = pbc.ffio_read_leb();
    let audio_roll_distance = pbc.avio_rb16() as i16;

    let avcodec_id = match codec_id {
        x if x == mkbetag(b'O', b'p', b'u', b's') => AV_CODEC_ID_OPUS,
        x if x == mkbetag(b'm', b'p', b'4', b'a') => AV_CODEC_ID_AAC,
        x if x == mkbetag(b'f', b'L', b'a', b'C') => AV_CODEC_ID_FLAC,
        _ => AV_CODEC_ID_NONE,
    };

    if c
        .codec_configs
        .iter()
        .any(|cc| cc.codec_config_id == codec_config_id)
    {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut codec_config = IAMFCodecConfig {
        codec_config_id,
        codec_id: avcodec_id,
        nb_samples,
        audio_roll_distance: i32::from(audio_roll_distance),
        ..Default::default()
    };

    // C leaves `ret` uninitialized for an unknown codec tag (`default:
    // break;`); the port starts at 0, which is the observable behavior.
    let mut ret = Ok(());
    match codec_id {
        x if x == mkbetag(b'O', b'p', b'u', b's') => {
            ret = opus_decoder_config(&mut codec_config, &mut pbc, len);
        }
        x if x == mkbetag(b'm', b'p', b'4', b'a') => {
            ret = aac_decoder_config(&mut codec_config, &mut pbc, len);
        }
        x if x == mkbetag(b'f', b'L', b'a', b'C') => {
            ret = flac_decoder_config(&mut codec_config, &mut pbc, len);
        }
        x if x == mkbetag(b'i', b'p', b'c', b'm') => {
            ret = ipcm_decoder_config(&mut codec_config, &mut pbc, len);
        }
        _ => {}
    }
    ret?;

    if codec_config.nb_samples > i32::MAX as u32
        || codec_config.nb_samples == 0
        || (-i64::from(codec_config.audio_roll_distance))
            > i64::from(i32::MAX) / i64::from(codec_config.nb_samples)
    {
        return Err(AVERROR_INVALIDDATA);
    }

    c.codec_configs.push(codec_config);

    // Underread warning omitted (logging).

    Ok(())
}

// ---------------------------------------------------------------------------
// Extradata fix-up
// ---------------------------------------------------------------------------

/// `get_bits64()` (`libavcodec/get_bits.h`): 64-bit read as two 32-bit reads.
fn get_bits64(gb: &mut GetBitContext, n: i32) -> u64 {
    if n <= 32 {
        u64::from(gb.get_bits_long(n))
    } else {
        let ret = u64::from(gb.get_bits_long(32));
        (ret << (n - 32)) | u64::from(gb.get_bits_long(n - 32))
    }
}

/// `update_extradata()`: rewrite the per-substream extradata for the number
/// of channels of the substream.
pub fn update_extradata(codecpar: &mut rustmpeg_codec_core::codec_par::AVCodecParameters) -> Result<(), i32> {
    match codecpar.codec_id {
        AV_CODEC_ID_OPUS => {
            // C indexes extradata + 16 unconditionally (OpusHead is 19 bytes).
            if codecpar.extradata.len() < 19 {
                return Err(AVERROR_INVALIDDATA);
            }
            let e = &mut codecpar.extradata;
            e[9] = codecpar.ch_layout.nb_channels as u8;
            let v = av_rb16a(&e[10..]);
            av_wl16(&mut e[10..], v); // Byte swap pre-skip
            let v = av_rb32a(&e[12..]);
            av_wl32(&mut e[12..], v); // Byte swap sample rate
            let v = av_rb16a(&e[16..]);
            av_wl16(&mut e[16..], v); // Byte swap Output Gain
        }
        AV_CODEC_ID_AAC => {
            let size = codecpar.extradata.len().min(6);
            let mut buf = [0u8; 6];
            let mut pb = PutBitContext::with_capacity(buf.len());
            let mut gb = GetBitContext::init_get_bits(&codecpar.extradata[..size]);

            let mut ret = gb.get_bits(5);
            pb.put_bits(5, u64::from(ret));
            if ret == AOT_ESCAPE as u32 {
                // violates section 3.11.2, but better check for it
                pb.put_bits(6, u64::from(gb.get_bits(6)));
            }
            ret = gb.get_bits(4);
            pb.put_bits(4, u64::from(ret));
            if ret == 0x0f {
                pb.put_bits(24, u64::from(gb.get_bits(24)));
            }

            gb.skip_bits(4);
            pb.put_bits(4, codecpar.ch_layout.nb_channels as u64); // set channel config
            let mut ret = gb.bits_left();
            if ret < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            ret = ret.min(pb.put_bits_left(buf.len()));
            while ret >= 32 {
                pb.put_bits32(gb.get_bits_long(32));
                ret -= 32;
            }
            pb.put_bits(ret, u64::from(gb.get_bits_long(ret)));
            pb.flush_put_bits();

            let out = pb.output();
            let n = out.len().min(buf.len());
            buf[..n].copy_from_slice(&out[..n]);
            codecpar.extradata[..n].copy_from_slice(&buf[..n]);
        }
        AV_CODEC_ID_FLAC => {
            let size = codecpar.extradata.len().min(13);
            let mut buf = [0u8; 13];
            let mut pb = PutBitContext::with_capacity(buf.len());
            let mut gb = GetBitContext::init_get_bits(&codecpar.extradata[..size]);

            pb.put_bits32(gb.get_bits_long(32)); // min/max blocksize
            pb.put_bits63(48, get_bits64(&mut gb, 48)); // min/max framesize
            pb.put_bits(20, u64::from(gb.get_bits(20))); // samplerate
            gb.skip_bits(3);
            pb.put_bits(3, (codecpar.ch_layout.nb_channels - 1) as u64);
            let mut ret = gb.bits_left();
            if ret < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            ret = ret.min(pb.put_bits_left(buf.len()));
            pb.put_bits(ret, u64::from(gb.get_bits(ret)));
            pb.flush_put_bits();

            let out = pb.output();
            let n = out.len().min(buf.len());
            buf[..n].copy_from_slice(&out[..n]);
            codecpar.extradata[..n].copy_from_slice(&buf[..n]);
        }
        _ => {}
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Audio element OBU
// ---------------------------------------------------------------------------

/// `parse_coupled_substream()`: appends the next coupled channel pair.
///
/// The C code writes `out->u.map[n++]` unchecked; `n` is bounded by the
/// caller's final `n != nb_channels` check for valid input. An out-of-range
/// write (malformed input) is dropped here instead of corrupting memory, and
/// the incremented `n` still makes the caller's check fail.
fn parse_coupled_substream(out: &mut rustmpeg_util::AVChannelLayout, input: &mut rustmpeg_util::AVChannelLayout, mut n: i32) -> i32 {
    let mask = input.mask;
    let pairs: [(u64, i32, i32); 7] = [
        (AV_CH_LAYOUT_STEREO, chan::FRONT_LEFT, chan::FRONT_RIGHT),
        (
            AV_CH_FRONT_LEFT_OF_CENTER | AV_CH_FRONT_RIGHT_OF_CENTER,
            chan::FRONT_LEFT_OF_CENTER,
            chan::FRONT_RIGHT_OF_CENTER,
        ),
        (AV_CH_SIDE_LEFT | AV_CH_SIDE_RIGHT, chan::SIDE_LEFT, chan::SIDE_RIGHT),
        (AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT, chan::BACK_LEFT, chan::BACK_RIGHT),
        (
            AV_CH_TOP_FRONT_LEFT | AV_CH_TOP_FRONT_RIGHT,
            chan::TOP_FRONT_LEFT,
            chan::TOP_FRONT_RIGHT,
        ),
        (
            AV_CH_TOP_SIDE_LEFT | AV_CH_TOP_SIDE_RIGHT,
            chan::TOP_SIDE_LEFT,
            chan::TOP_SIDE_RIGHT,
        ),
        (
            AV_CH_TOP_BACK_LEFT | AV_CH_TOP_BACK_RIGHT,
            chan::TOP_BACK_LEFT,
            chan::TOP_BACK_RIGHT,
        ),
    ];
    for (pair_mask, first, second) in pairs {
        if mask & pair_mask != 0 {
            if let Some(c) = out.map.get_mut(n as usize) {
                c.id = first;
            }
            n += 1;
            if let Some(c) = out.map.get_mut(n as usize) {
                c.id = second;
            }
            n += 1;
            input.mask &= !pair_mask;
            break;
        }
    }
    n
}

/// `scalable_channel_layout_config()`.
pub fn scalable_channel_layout_config(
    pb: &mut AVIOContext<()>,
    audio_element: &mut IAMFAudioElement,
) -> Result<(), i32> {
    let nb_layers = pb.avio_r8() >> 5; // get_bits(&gb, 3);
    // skip_bits(&gb, 5); // reserved

    if nb_layers > 6 || nb_layers == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    audio_element.layers = vec![IAMFLayer::default(); nb_layers as usize];

    let mut k = 0i32;
    let mut n = 0i32;
    for i in 0..nb_layers as usize {
        let mut expanded_loudspeaker_layout = -1i32;
        let byte = pb.avio_r8();
        let loudspeaker_layout = byte >> 4;
        let output_gain_is_present_flag = (byte >> 3) & 1;

        audio_element.element.layers.push(AVIAMFLayer::default());
        if (byte >> 2) & 1 != 0 {
            audio_element
                .element
                .layers
                .last_mut()
                .unwrap()
                .flags |= AV_IAMF_LAYER_FLAG_RECON_GAIN;
        }
        let substream_count = pb.avio_r8();
        let mut coupled_substream_count = pb.avio_r8();

        if substream_count == 0
            || coupled_substream_count > substream_count
            || substream_count + k > audio_element.substreams.len() as i32
        {
            return Err(AVERROR_INVALIDDATA);
        }

        audio_element.layers[i].substream_count = substream_count as u32;
        audio_element.layers[i].coupled_substream_count = coupled_substream_count as u32;
        if output_gain_is_present_flag != 0 {
            let output_gain_flags = pb.avio_r8() as u32 >> 2; // get_bits(&gb, 6);
            let output_gain = av_make_q(sign_extend(pb.avio_rb16() as i32, 16), 1 << 8);
            let layer = audio_element.element.layers.last_mut().unwrap();
            layer.output_gain_flags = output_gain_flags;
            layer.output_gain = output_gain;
        }

        // The previous layer's layout is read several times around the
        // mutable borrow of the new layer; C aliases it freely.
        let prev_layout = if i != 0 {
            Some(audio_element.element.layers[i - 1].ch_layout.clone())
        } else {
            None
        };

        if loudspeaker_layout == 15 {
            if i != 0 {
                // "expanded_loudspeaker_layout set with more than one layer in
                // Audio Element #%d"
                return Err(AVERROR_INVALIDDATA);
            }
            expanded_loudspeaker_layout = pb.avio_r8();
        }
        let mut ch_layout = if (0..13).contains(&expanded_loudspeaker_layout) {
            channel_layout_from_mask(
                FF_IAMF_EXPANDED_SCALABLE_CH_LAYOUTS[expanded_loudspeaker_layout as usize],
            )
        } else if loudspeaker_layout < 10 {
            let mut cl = channel_layout_from_mask(
                FF_IAMF_SCALABLE_CH_LAYOUTS[loudspeaker_layout as usize],
            );
            if i != 0 {
                let prev = prev_layout.as_ref().unwrap();
                let mask = prev.subset(u64::MAX);
                // When the first layer is Mono, the second layer may not have the C channel (e.g. Stereo)
                if prev.nb_channels == 1 {
                    n -= 1;
                } else if (cl.mask & mask) != mask {
                    return Err(AVERROR_INVALIDDATA);
                }
                cl.mask &= !mask;
            }
            cl
        } else {
            // avpriv_request_sample(): unsupported layout
            return Err(AVERROR_PATCHWELCOME);
        };

        let mut channels = ch_layout.nb_channels;
        if i != 0 {
            let prev_nb_channels = prev_layout.as_ref().unwrap().nb_channels;
            if ch_layout.nb_channels <= prev_nb_channels {
                return Err(AVERROR_INVALIDDATA);
            }
            channels -= prev_nb_channels;
        }
        if channels != substream_count + coupled_substream_count {
            return Err(AVERROR_INVALIDDATA);
        }

        for _ in 0..substream_count {
            let substream = &mut audio_element.substreams[k as usize];
            k += 1;

            substream.codecpar.ch_layout = if coupled_substream_count > 0 {
                rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(AV_CH_LAYOUT_STEREO)
            } else {
                rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(AV_CH_LAYOUT_MONO)
            };
            coupled_substream_count -= 1;

            update_extradata(&mut substream.codecpar)?;
        }

        let mut coupled = audio_element.layers[i].coupled_substream_count;
        let layer = &mut audio_element.element.layers[i];
        let ret = layer.ch_layout.custom_init(ch_layout.nb_channels);
        if ret < 0 {
            return Err(ret);
        }
        for j in 0..n {
            let from = prev_layout
                .as_ref()
                .map_or(rustmpeg_util::AV_CHAN_NONE, |prev| {
                    prev.channel_from_index(j as u32)
                });
            if let Some(c) = layer.ch_layout.map.get_mut(j as usize) {
                c.id = from;
            }
        }

        while coupled > 0 {
            n = parse_coupled_substream(&mut layer.ch_layout, &mut ch_layout, n);
            coupled -= 1;
        }

        let mut substream_count = substream_count - audio_element.layers[i].coupled_substream_count as i32;
        n = parse_coupled_substream(&mut layer.ch_layout, &mut ch_layout, n); // In case the first layer is Mono
        while substream_count > 0 {
            if ch_layout.mask & AV_CH_FRONT_CENTER != 0 {
                if let Some(c) = layer.ch_layout.map.get_mut(n as usize) {
                    c.id = chan::FRONT_CENTER;
                }
                n += 1;
                ch_layout.mask &= !AV_CH_FRONT_CENTER;
            }
            if ch_layout.mask & AV_CH_LOW_FREQUENCY != 0 {
                if let Some(c) = layer.ch_layout.map.get_mut(n as usize) {
                    c.id = chan::LOW_FREQUENCY;
                }
                n += 1;
                ch_layout.mask &= !AV_CH_LOW_FREQUENCY;
            }
            substream_count -= 1;
        }

        if n != ch_layout.nb_channels {
            return Err(AVERROR_INVALIDDATA);
        }

        let ret = layer.ch_layout.retype(rustmpeg_util::AV_CHANNEL_ORDER_NATIVE, 0);
        if ret < 0 && ret != averror(ENOSYS) {
            return Err(ret);
        }
    }

    if k != audio_element.substreams.len() as i32 {
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(())
}

/// `ambisonics_config()`.
pub fn ambisonics_config(
    pb: &mut AVIOContext<()>,
    audio_element: &mut IAMFAudioElement,
) -> Result<(), i32> {
    let ambisonics_mode = pb.ffio_read_leb();
    if ambisonics_mode > 1 {
        return Err(AVERROR_INVALIDDATA);
    }

    let output_channel_count = pb.avio_r8(); // C
    let substream_count = pb.avio_r8(); // N
    if audio_element.substreams.len() != substream_count as usize || output_channel_count == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let order = ((output_channel_count - 1) as f64).sqrt().floor() as i32;
    /* incomplete order - some harmonics are missing */
    if (order + 1) * (order + 1) != output_channel_count {
        return Err(AVERROR_INVALIDDATA);
    }

    audio_element.layers = vec![IAMFLayer::default()];
    audio_element.layers[0].substream_count = substream_count as u32;

    if ambisonics_mode == AV_IAMF_AMBISONICS_MODE_MONO as u32 {
        for substream in audio_element
            .substreams
            .iter_mut()
            .take(substream_count as usize)
        {
            substream.codecpar.ch_layout =
                rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(AV_CH_LAYOUT_MONO);

            update_extradata(&mut substream.codecpar)?;
        }

        let layer = audio_element.element.add_layer();
        layer.ambisonics_mode = ambisonics_mode as i32;

        let ret = layer.ch_layout.custom_init(output_channel_count);
        if ret < 0 {
            return Err(ret);
        }

        for i in 0..output_channel_count {
            layer.ch_layout.map[i as usize].id =
                pb.avio_r8() + rustmpeg_util::AV_CHAN_AMBISONIC_BASE;
        }

        let ret = layer
            .ch_layout
            .retype(rustmpeg_util::AV_CHANNEL_ORDER_AMBISONIC, 0);
        if ret < 0 && ret != averror(ENOSYS) {
            return Err(ret);
        }
    } else {
        let mut coupled_substream_count = pb.avio_r8(); // M
        let count = substream_count + coupled_substream_count;
        let nb_demixing_matrix = count * output_channel_count;

        audio_element.layers[0].coupled_substream_count = coupled_substream_count as u32;

        let layer = audio_element.element.add_layer();
        layer.ambisonics_mode = ambisonics_mode as i32;
        layer.ch_layout = rustmpeg_util::AVChannelLayout {
            order: rustmpeg_util::AV_CHANNEL_ORDER_AMBISONIC,
            nb_channels: output_channel_count,
            mask: 0,
            map: Vec::new(),
        };
        layer.demixing_matrix = vec![av_make_q(0, 1); nb_demixing_matrix as usize];

        for i in 0..layer.demixing_matrix.len() {
            layer.demixing_matrix[i] = av_make_q(sign_extend(pb.avio_rb16() as i32, 16), 1 << 15);
        }

        for substream in audio_element
            .substreams
            .iter_mut()
            .take(substream_count as usize)
        {
            substream.codecpar.ch_layout = if coupled_substream_count > 0 {
                rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(AV_CH_LAYOUT_STEREO)
            } else {
                rustmpeg_codec_core::codec_par::ChannelLayout::from_mask(AV_CH_LAYOUT_MONO)
            };
            coupled_substream_count -= 1;

            update_extradata(&mut substream.codecpar)?;
        }
    }

    Ok(())
}

/// `param_parse()`: parses one parameter definition into the returned value
/// and registers it in the context.
///
/// `audio_element` is the C `const IAMFAudioElement *` argument split in two:
/// `element` is the mutable element being parsed (only the demixing subblock
/// reads `default_w`), `element_index` is what gets stored in the
/// [`IAMFParamDefinition`] (the element is appended to the context after the
/// OBU finishes).
pub fn param_parse(
    c: &mut IAMFContext,
    pb: &mut AVIOContext<()>,
    type_: u32,
    mut element: Option<&mut AVIAMFAudioElement>,
    element_index: Option<usize>,
    codec_config: &IAMFCodecConfig,
) -> Result<AVIAMFParamDefinition, i32> {
    let parameter_id = pb.ffio_read_leb();

    let param_definition_idx = c
        .param_definitions
        .iter()
        .position(|p| p.param.parameter_id == parameter_id);

    let parameter_rate = pb.ffio_read_leb();
    if parameter_rate == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mode = pb.avio_r8() as u32 >> 7;

    let mut duration = 0u32;
    let mut constant_subblock_duration = 0u32;
    let mut nb_subblocks = 0u32;
    let mut total_duration = 0u32;

    if mode == 0 {
        duration = pb.ffio_read_leb();
        if duration == 0
            || i64::from(duration)
                > rustmpeg_util::av_rescale(
                    i64::from(codec_config.nb_samples),
                    i64::from(codec_config.sample_rate),
                    i64::from(parameter_rate),
                )
        {
            // "Invalid block duration in parameter_id %u"
            return Err(AVERROR_INVALIDDATA);
        }
        constant_subblock_duration = pb.ffio_read_leb();
        if constant_subblock_duration == 0 {
            nb_subblocks = pb.ffio_read_leb();
        } else {
            if constant_subblock_duration > duration {
                return Err(AVERROR_INVALIDDATA);
            }
            nb_subblocks = duration / constant_subblock_duration;
            total_duration = duration;
        }
    }

    if nb_subblocks > duration {
        // "Invalid duration or subblock count in parameter_id %u"
        return Err(AVERROR_INVALIDDATA);
    }

    let mut param = av_iamf_param_definition_alloc(type_, nb_subblocks)
        .ok_or(rustmpeg_util::error::averror(12))?; // AVERROR(ENOMEM) in C

    for i in 0..nb_subblocks {
        let mut subblock_duration = constant_subblock_duration;

        if constant_subblock_duration == 0 {
            subblock_duration = pb.ffio_read_leb();
            if subblock_duration > duration.wrapping_sub(total_duration) {
                // "Invalid subblock durations in parameter_id %u"
                return Err(AVERROR_INVALIDDATA);
            }
            total_duration = total_duration.wrapping_add(subblock_duration);
        } else if i == nb_subblocks - 1 {
            subblock_duration = duration.wrapping_sub(i.wrapping_mul(constant_subblock_duration));
        }

        match param.get_subblock_mut(i) {
            Some(AVIAMFParamSubblock::MixGain(mix)) => {
                mix.subblock_duration = subblock_duration;
            }
            Some(AVIAMFParamSubblock::Demixing(demix)) => {
                demix.subblock_duration = subblock_duration;
                // DefaultDemixingInfoParameterData
                demix.dmixp_mode = pb.avio_r8() as u32 >> 5;
                let el = element.as_deref_mut().ok_or(AVERROR_INVALIDDATA)?;
                el.default_w = pb.avio_r8() as u32 >> 4;
            }
            Some(AVIAMFParamSubblock::ReconGain(recon)) => {
                recon.subblock_duration = subblock_duration;
            }
            None => return Err(AVERROR_INVALIDDATA),
        }
    }

    if mode == 0 && constant_subblock_duration == 0 && total_duration != duration {
        // "Invalid subblock durations in parameter_id %u"
        return Err(AVERROR_INVALIDDATA);
    }

    param.parameter_id = parameter_id;
    param.parameter_rate = parameter_rate;
    param.duration = duration;
    param.constant_subblock_duration = constant_subblock_duration;
    param.nb_subblocks = nb_subblocks;

    if let Some(idx) = param_definition_idx {
        let existing = &c.param_definitions[idx];
        if existing.param != param {
            // "Inconsistent parameters for parameter_id %u"
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        c.param_definitions.push(IAMFParamDefinition {
            param: param.clone(),
            mode: i32::from(mode == 0),
            audio_element: element_index,
        });
    }

    Ok(param)
}

/// `audio_element_obu()`.
pub fn audio_element_obu(
    c: &mut IAMFContext,
    pb: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    let mut buf = vec![0u8; len.max(0) as usize];
    let read = pb.ffio_read_size(&mut buf);
    if read < 0 {
        return Err(read);
    }
    let mut pbc = AVIOContext::ffio_init_read_context(buf, len);

    let audio_element_id = pbc.ffio_read_leb();

    if c
        .audio_elements
        .iter()
        .any(|e| e.audio_element_id == audio_element_id)
    {
        // "Duplicate audio_element_id %d"
        return Err(AVERROR_INVALIDDATA);
    }

    let audio_element_type = pbc.avio_r8() >> 5;
    if audio_element_type > AV_IAMF_AUDIO_ELEMENT_TYPE_SCENE {
        // "Unknown audio_element_type referenced in an audio element. Ignoring"
        return Ok(());
    }

    let codec_config_id = pbc.ffio_read_leb();

    let codec_config = match c.get_codec_config(codec_config_id) {
        Some(cc) => cc.clone(),
        None => {
            // "Non existent codec config id %d referenced in an audio element"
            return Err(AVERROR_INVALIDDATA);
        }
    };

    if codec_config.codec_id == AV_CODEC_ID_NONE {
        // "Unknown codec id referenced in an audio element. Ignoring"
        return Ok(());
    }

    let nb_substreams = pbc.ffio_read_leb();
    /* Each substream consumes at least one byte (its leb128 id) from the
     * remaining OBU buffer, so a count larger than that cannot be valid and
     * would only serve to force an oversized allocation. */
    if i64::from(nb_substreams) > i64::from(len) - pbc.avio_tell() || nb_substreams == 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut audio_element = IAMFAudioElement {
        codec_config_id,
        audio_element_id,
        substreams: vec![IAMFSubStream::default(); nb_substreams as usize],
        ..Default::default()
    };

    audio_element.element.audio_element_type = audio_element_type;

    for substream in &mut audio_element.substreams {
        // avcodec_parameters_alloc(): reset to the C defaults first.
        substream.codecpar = rustmpeg_codec_core::codec_par::AVCodecParameters::new(0, 0);
        substream.audio_substream_id = pbc.ffio_read_leb();

        let par = &mut substream.codecpar;
        par.codec_type = AVMEDIA_TYPE_AUDIO;
        par.codec_id = codec_config.codec_id;
        par.frame_size = codec_config.nb_samples as i32;
        par.sample_rate = codec_config.sample_rate;
        par.seek_preroll = -codec_config.audio_roll_distance * codec_config.nb_samples as i32;

        match par.codec_id {
            AV_CODEC_ID_AAC | AV_CODEC_ID_FLAC | AV_CODEC_ID_OPUS => {
                par.extradata = codec_config.extradata.clone();
            }
            _ => {}
        }
    }

    let num_parameters = pbc.ffio_read_leb();
    if num_parameters > 2 && audio_element_type == AV_IAMF_AUDIO_ELEMENT_TYPE_CHANNEL {
        // "Audio Element parameter count %u is invalid for Channel representations"
        return Err(AVERROR_INVALIDDATA);
    }
    if num_parameters != 0 && audio_element_type != AV_IAMF_AUDIO_ELEMENT_TYPE_CHANNEL {
        // "Audio Element parameter count %u is invalid for Scene representations"
        return Err(AVERROR_INVALIDDATA);
    }

    let element_index = c.audio_elements.len();
    for _ in 0..num_parameters {
        // C leaves `ret` from the previous iteration for the skipped branch;
        // initialize to 0 (see module docs).
        let mut ret: Result<(), i32> = Ok(());

        let type_ = pbc.ffio_read_leb();
        if type_ == AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN {
            ret = Err(AVERROR_INVALIDDATA);
        } else if type_ == AV_IAMF_PARAMETER_DEFINITION_DEMIXING {
            if audio_element.element.demixing_info.is_some() {
                return Err(AVERROR_INVALIDDATA);
            }
            ret = param_parse(
                c,
                &mut pbc,
                type_,
                Some(&mut audio_element.element),
                Some(element_index),
                &codec_config,
            )
            .map(|p| audio_element.element.demixing_info = Some(p));
        } else if type_ == AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN {
            if audio_element.element.recon_gain_info.is_some() {
                return Err(AVERROR_INVALIDDATA);
            }
            ret = param_parse(
                c,
                &mut pbc,
                type_,
                Some(&mut audio_element.element),
                Some(element_index),
                &codec_config,
            )
            .map(|p| audio_element.element.recon_gain_info = Some(p));
        } else {
            let param_definition_size = pbc.ffio_read_leb();
            pbc.avio_skip(i64::from(param_definition_size));
        }
        ret?;
    }

    if audio_element_type == AV_IAMF_AUDIO_ELEMENT_TYPE_CHANNEL {
        scalable_channel_layout_config(&mut pbc, &mut audio_element)?;
    } else if audio_element_type == AV_IAMF_AUDIO_ELEMENT_TYPE_SCENE {
        ambisonics_config(&mut pbc, &mut audio_element)?;
    }

    c.audio_elements.push(audio_element);

    // Underread warning omitted (logging).

    Ok(())
}

// ---------------------------------------------------------------------------
// Mix presentation OBU
// ---------------------------------------------------------------------------

/// `label_string()`.
fn label_string(pb: &mut AVIOContext<()>) -> Result<String, i32> {
    let mut buf = [0u8; 128];

    pb.avio_get_str(buf.len() as i32, &mut buf);

    if pb.error != 0 {
        return Err(pb.error);
    }
    if pb.eof_reached {
        return Err(AVERROR_INVALIDDATA);
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    // C keeps raw bytes; the workspace dictionary is String-keyed.
    Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
}

/// `mix_presentation_obu()`.
pub fn mix_presentation_obu(
    c: &mut IAMFContext,
    pb: &mut AVIOContext<()>,
    len: i32,
) -> Result<(), i32> {
    let mut buf = vec![0u8; len.max(0) as usize];
    let read = pb.ffio_read_size(&mut buf);
    if read < 0 {
        return Err(read);
    }
    let mut pbc = AVIOContext::ffio_init_read_context(buf, len);

    let mix_presentation_id = pbc.ffio_read_leb();

    if c
        .mix_presentations
        .iter()
        .any(|m| m.mix_presentation_id == mix_presentation_id)
    {
        // "Duplicate mix_presentation_id %d"
        return Err(AVERROR_INVALIDDATA);
    }

    let mut mix_presentation = IAMFMixPresentation {
        mix_presentation_id,
        ..Default::default()
    };

    let count_label = pbc.ffio_read_leb();
    if i64::from(count_label) > i64::from(len) - pbc.avio_tell() {
        return Err(AVERROR_INVALIDDATA);
    }
    mix_presentation.language_label = vec![String::new(); count_label as usize];

    for i in 0..count_label as usize {
        mix_presentation.language_label[i] = label_string(&mut pbc)?;
    }

    for i in 0..count_label as usize {
        let annotation = label_string(&mut pbc)?;
        rustmpeg_util::opt::av_dict_set(
            &mut mix_presentation.mix.annotations,
            Some(&mix_presentation.language_label[i]),
            Some(&annotation),
            rustmpeg_util::opt::AV_DICT_DONT_STRDUP_VAL | rustmpeg_util::opt::AV_DICT_DONT_OVERWRITE,
        );
    }

    let nb_submixes = pbc.ffio_read_leb();
    if nb_submixes == 0 {
        // "Mix presentation %u has no submixes"
        return Err(AVERROR_INVALIDDATA);
    }

    let mut codec_config: Option<IAMFCodecConfig> = None;

    for i in 0..nb_submixes {
        let sub_mix = mix_presentation.mix.add_submix();

        let nb_elements = pbc.ffio_read_leb();
        if nb_elements == 0 {
            // "Submix %d from Mix presentation %u has no audio elements"
            return Err(AVERROR_INVALIDDATA);
        }

        for _ in 0..nb_elements {
            let submix_element = sub_mix.add_element();

            submix_element.audio_element_id = pbc.ffio_read_leb();

            let audio_element_idx = c
                .audio_elements
                .iter()
                .position(|e| e.audio_element_id == submix_element.audio_element_id);
            let Some(audio_element_idx) = audio_element_idx else {
                // "Invalid Audio Element with id %u referenced by Mix Parameters %u"
                return Err(AVERROR_INVALIDDATA);
            };
            let config = c
                .get_codec_config(c.audio_elements[audio_element_idx].codec_config_id)
                .cloned()
                .ok_or(AVERROR_INVALIDDATA)?;

            for k in 0..count_label as usize {
                let annotation = label_string(&mut pbc)?;
                rustmpeg_util::opt::av_dict_set(
                    &mut submix_element.annotations,
                    Some(&mix_presentation.language_label[k]),
                    Some(&annotation),
                    rustmpeg_util::opt::AV_DICT_DONT_STRDUP_VAL
                        | rustmpeg_util::opt::AV_DICT_DONT_OVERWRITE,
                );
            }

            submix_element.headphones_rendering_mode = pbc.avio_r8() >> 6;

            let rendering_config_extension_size = pbc.ffio_read_leb();
            pbc.avio_skip(i64::from(rendering_config_extension_size));

            submix_element.element_mix_config = Some(param_parse(
                c,
                &mut pbc,
                AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN,
                None,
                Some(audio_element_idx),
                &config,
            )?);
            submix_element.default_mix_gain = av_make_q(sign_extend(pbc.avio_rb16() as i32, 16), 1 << 8);

            if codec_config.as_ref().is_none_or(|cc| {
                i64::from(config.nb_samples)
                    > rustmpeg_util::av_rescale(
                        i64::from(cc.nb_samples),
                        i64::from(cc.sample_rate),
                        i64::from(config.sample_rate),
                    )
            }) {
                codec_config = Some(config);
            }
        }

        sub_mix.output_mix_config = Some(param_parse(
            c,
            &mut pbc,
            AV_IAMF_PARAMETER_DEFINITION_MIX_GAIN,
            None,
            None,
            codec_config.as_ref().ok_or(AVERROR_INVALIDDATA)?,
        )?);
        sub_mix.default_mix_gain = av_make_q(sign_extend(pbc.avio_rb16() as i32, 16), 1 << 8);

        let nb_layouts = pbc.ffio_read_leb();
        for _ in 0..nb_layouts {
            let byte = pbc.avio_r8();

            let submix_layout = sub_mix.add_layout();

            submix_layout.layout_type = byte >> 6;
            if !(AV_IAMF_SUBMIX_LAYOUT_TYPE_LOUDSPEAKERS..=AV_IAMF_SUBMIX_LAYOUT_TYPE_BINAURAL)
                .contains(&submix_layout.layout_type)
            {
                // "Invalid Layout type %u in a submix from Mix Presentation %u"
                return Err(AVERROR_INVALIDDATA);
            }
            if submix_layout.layout_type == 2 {
                let sound_system = ((byte >> 2) & 0xF) as usize;
                if sound_system >= FF_IAMF_SOUND_SYSTEM_MAP.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                submix_layout.sound_system =
                    channel_layout_from_mask(FF_IAMF_SOUND_SYSTEM_MAP[sound_system].layout);
            } else {
                submix_layout.sound_system = channel_layout_from_mask(AV_CH_LAYOUT_BINAURAL);
            }

            let info_type = pbc.avio_r8();
            submix_layout.integrated_loudness =
                av_make_q(sign_extend(pbc.avio_rb16() as i32, 16), 1 << 8);
            submix_layout.digital_peak = av_make_q(sign_extend(pbc.avio_rb16() as i32, 16), 1 << 8);

            if info_type & 1 != 0 {
                submix_layout.true_peak = av_make_q(sign_extend(pbc.avio_rb16() as i32, 16), 1 << 8);
            }
            if info_type & 2 != 0 {
                let num_anchored_loudness = pbc.avio_r8();
                for _ in 0..num_anchored_loudness {
                    let anchor_element = pbc.avio_r8() as u32;
                    let anchored_loudness =
                        av_make_q(sign_extend(pbc.avio_rb16() as i32, 16), 1 << 8);
                    if anchor_element == IAMF_ANCHOR_ELEMENT_DIALOGUE {
                        submix_layout.dialogue_anchored_loudness = anchored_loudness;
                    } else if anchor_element <= IAMF_ANCHOR_ELEMENT_ALBUM {
                        submix_layout.album_anchored_loudness = anchored_loudness;
                    }
                    // else "Unknown anchor_element. Ignoring"
                }
            }

            if info_type & 0xFC != 0 {
                let info_type_size = pbc.ffio_read_leb();
                pbc.avio_skip(i64::from(info_type_size));
            }
        }

        let _ = i;
    }

    c.mix_presentations.push(mix_presentation);

    // Underread warning omitted (logging).

    Ok(())
}

// ---------------------------------------------------------------------------
// Descriptor loop
// ---------------------------------------------------------------------------

/// `read_descriptors()`: parse the descriptor OBUs (sequence header, codec
/// config, audio element, mix presentation, ...) until a non-descriptor OBU
/// (parameter block or audio frame) or the end of `max_size`.
pub fn read_descriptors(
    c: &mut IAMFContext,
    pb: &mut AVIOContext<()>,
    max_size: i32,
) -> Result<(), i32> {
    let mut max_size = max_size;
    let mut header = [0u8; MAX_IAMF_OBU_HEADER_SIZE + rustmpeg_codec_core::codec_par::AV_INPUT_BUFFER_PADDING_SIZE];

    loop {
        let ret = pb.ffio_ensure_seekback(i64::from(
            MAX_IAMF_OBU_HEADER_SIZE.min(max_size.max(0) as usize) as i32,
        ));
        if ret < 0 {
            return Err(ret);
        }

        let want = MAX_IAMF_OBU_HEADER_SIZE.min(max_size.max(0) as usize);
        let size = pb.avio_read(&mut header[..want]);
        if size < 0 {
            return Err(size);
        }
        for b in &mut header[size as usize..] {
            *b = 0;
        }

        let mut obu = IamfObuHeader::default();
        let len = ff_iamf_parse_obu_header(&header, size, &mut obu);
        match len {
            Err(e) => {
                // "Failed to read obu header"
                pb.avio_seek(-i64::from(size), 1); // SEEK_CUR
                return Err(e);
            }
            Ok(_) if obu.obu_size > max_size as u32 => {
                // C returns the positive header length here (the caller
                // treats a non-negative value as success).
                pb.avio_seek(-i64::from(size), 1); // SEEK_CUR
                return Ok(());
            }
            Ok(_) => {}
        }

        if obu.type_ >= IAMF_OBU_IA_PARAMETER_BLOCK && obu.type_ < IAMF_OBU_IA_SEQUENCE_HEADER {
            pb.avio_seek(-i64::from(size), 1);
            break;
        }

        pb.avio_seek(-i64::from(size - obu.start_pos), 1);
        // C leaves `ret` from the previous iteration in the `default:`
        // branch; initialize per iteration (see module docs).
        let mut ret: Result<(), i32> = Ok(());
        match obu.type_ {
            IAMF_OBU_IA_CODEC_CONFIG => ret = codec_config_obu(c, pb, obu.obu_size as i32),
            IAMF_OBU_IA_AUDIO_ELEMENT => ret = audio_element_obu(c, pb, obu.obu_size as i32),
            IAMF_OBU_IA_MIX_PRESENTATION => ret = mix_presentation_obu(c, pb, obu.obu_size as i32),
            _ => {
                let offset = pb.avio_skip(i64::from(obu.obu_size));
                if offset < 0 {
                    ret = Err(offset as i32);
                }
            }
        }
        if let Err(e) = ret {
            // "Failed to read obu type %d"
            return Err(e);
        }
        max_size = max_size.wrapping_sub((obu.obu_size as i32).wrapping_add(obu.start_pos));
        if max_size < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if max_size == 0 {
            break;
        }
    }

    Ok(())
}

/// `ff_iamfdec_read_descriptors()`.
pub fn ff_iamfdec_read_descriptors(
    c: &mut IAMFContext,
    pb: &mut AVIOContext<()>,
    max_size: i32,
) -> Result<(), i32> {
    let ret = read_descriptors(c, pb, max_size);

    if ret.is_err() {
        c.uninit();
    }
    ret
}

/// `AVERROR_EOF` re-export used by the demuxer packet loop.
pub const EOF: i32 = AVERROR_EOF;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn obu_header_sequence_header() {
        // IAMF sequence header: type 31, size 6, "iamf" 0 0
        let buf = [0xF8, 0x06, b'i', b'a', b'm', b'f', 0, 0];
        let mut h = IamfObuHeader::default();
        let size = ff_iamf_parse_obu_header(&buf, buf.len() as i32, &mut h).unwrap();
        assert_eq!(size, 8);
        assert_eq!(h.type_, IAMF_OBU_IA_SEQUENCE_HEADER);
        assert_eq!(h.obu_size, 6);
        assert_eq!(h.start_pos, 2);
        assert_eq!(h.skip_samples, 0);
        assert_eq!(h.discard_padding, 0);
    }

    #[test]
    fn obu_header_trimming() {
        // type 6 (audio frame id0), trimming flag, size 3, discard 2, skip 1
        let buf = [0x36, 0x03, 0x02, 0x01];
        let mut h = IamfObuHeader::default();
        let size = ff_iamf_parse_obu_header(&buf, buf.len() as i32, &mut h).unwrap();
        assert_eq!(h.type_, IAMF_OBU_IA_AUDIO_FRAME_ID0);
        assert_eq!(h.discard_padding, 2);
        assert_eq!(h.skip_samples, 1);
        // obu_size excludes the trimming fields
        assert_eq!(size, 2 + 3);
        assert_eq!(h.obu_size, 1);
        assert_eq!(h.start_pos, 4);
    }

    #[test]
    fn get_leb_truncates_like_c() {
        // 0x80 0x80 0x80 0x80 0x80 0x80 0x80 0x80 -> eight bytes, value 0
        let data = [0x80u8; 8];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(get_leb(&mut gb), 0);
        let data = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(get_leb(&mut gb), u32::MAX);
    }

    #[test]
    fn aac_codec_config_parses() {
        let mut payload = Vec::new();
        payload.push(0x00); // codec_config_id
        payload.extend_from_slice(&mkbetag(b'm', b'p', b'4', b'a').to_be_bytes());
        payload.extend_from_slice(&[0x80, 0x08]); // nb_samples = 1024
        payload.extend_from_slice(&[0xFF, 0xFF]); // audio_roll_distance = -1
        payload.extend_from_slice(&[0x04, 0x0F]); // DecoderConfigDescriptor
        payload.push(0x40); // object type (MPEG-4 audio)
        payload.push(0x15); // stream type (audio)
        payload.extend_from_slice(&[0u8; 11]); // buffer size / max rate / avg bitrate
        payload.extend_from_slice(&[0x05, 0x02]); // DecSpecificInfoDescriptor
        payload.extend_from_slice(&[0x12, 0x10]); // AAC-LC, 44100 Hz, 2 channels

        let mut c = IAMFContext::default();
        let mut pb = AVIOContext::ffio_init_read_context(payload.clone(), payload.len() as i32);
        codec_config_obu(&mut c, &mut pb, payload.len() as i32).unwrap();

        assert_eq!(c.codec_configs.len(), 1);
        assert_eq!(c.codec_configs[0].codec_id, AV_CODEC_ID_AAC);
        assert_eq!(c.codec_configs[0].sample_rate, 44100);
        assert_eq!(c.codec_configs[0].nb_samples, 1024);
        assert_eq!(c.codec_configs[0].extradata, vec![0x12, 0x10]);
    }

    #[test]
    fn ipcm_codec_config_rejects_bad_sample_size() {
        // sample_size = avio_r8()/8 - 2 == -1 for 8 bits; C compares with 2U.
        let mut payload = Vec::new();
        payload.push(0x00);
        payload.extend_from_slice(&mkbetag(b'i', b'p', b'c', b'm').to_be_bytes());
        payload.extend_from_slice(&[0x80, 0x08]);
        payload.extend_from_slice(&[0x00, 0x00]);
        payload.push(1); // little endian
        payload.push(8); // 8 bits -> sample_size -1
        payload.extend_from_slice(&44100u32.to_be_bytes());

        let mut c = IAMFContext::default();
        let mut pb = AVIOContext::ffio_init_read_context(payload.clone(), payload.len() as i32);
        assert_eq!(
            codec_config_obu(&mut c, &mut pb, payload.len() as i32),
            Err(AVERROR_INVALIDDATA)
        );
    }
}
