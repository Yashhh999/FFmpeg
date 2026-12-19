//! IAMF muxing helpers: literal port of `libavformat/iamf_writer.c`
//! (FFmpeg release/9.1).
//!
//! # Mapping onto the workspace model
//!
//! * `AVFormatContext *s` is [`AVFormatContext`]; `AVStreamGroup *stg` is the
//!   local [`StreamGroup`] model. Stream group entries are always stream
//!   entries in this model (`AV_STREAM_GROUP_ENTRY_STREAM`).
//! * `AVIOContext *pb` and the intermediate `avio_open_dyn_buf()` contexts are
//!   `AVIOContext<DynBuffer>` (the muxer writes into an in-memory dynamic
//!   buffer; a caller flushes it to an [`AvioWrite`] sink).
//! * `AVPacket` is `rustmpeg_util::AVPacket`; the IAMF parameter side data
//!   (raw C struct bytes upstream) is the documented serialization of
//!   [`AVIAMFParamDefinition::to_side_data`].
//! * `av_malloc` failures are not modelled (Rust allocation aborts); C's
//!   `ENOMEM` returns become unreachable.
//! * Error messages passed through `AVBPrint`/`av_log` are dropped (format
//!   ports in this workspace do not log); every failing check still returns
//!   the same error code.
//!
//! # Documented traps
//!
//! * `fill_codec_config()` compares a fresh (zeroed) codec config with
//!   existing ones including `codec_config_id`, so only entry 0 can match;
//!   the port keeps that behaviour literally.
//! * C dereferences `ff_iamf_get_param_definition()` results without a NULL
//!   check in several writers; the port returns `AVERROR_INVALIDDATA`
//!   instead of crashing.

#![allow(non_upper_case_globals)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::aviobuf::{AVIOContext, DynBuffer, avio_get_dyn_buf, avio_open_dyn_buf};
use rustmpeg_format_core::context::AVStream;
use rustmpeg_util::frame::AVPacket;
use rustmpeg_util::opt::{AVDictionary, av_dict_count, av_dict_iterate};
use rustmpeg_util::{
    AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVRational, av_clip_int16, av_rescale,
};

use crate::iamf::*;

/// Workspace errno constants.
const EINVAL: i32 = 22;

/// `AV_INPUT_BUFFER_PADDING_SIZE` (`libavcodec/defs.h`).
const AV_INPUT_BUFFER_PADDING_SIZE: usize = 64;

/// `MKTAG('f','L','a','C')` / `MKTAG('i','p','c','m')` (codec tags consulted by
/// the audio element writer).
const MKTAG_FLAC: u32 = mktag(b'f', b'L', b'a', b'C');
const MKTAG_IPCM: u32 = mktag(b'i', b'p', b'c', b'm');

/// `get_bits64()` (`libavcodec/get_bits.h`).
fn get_bits64(gb: &mut GetBitContext, n: i32) -> u64 {
    if n <= 32 {
        u64::from(gb.get_bits_long(n))
    } else {
        let ret = u64::from(gb.get_bits_long(32));
        (ret << (n - 32)) | u64::from(gb.get_bits_long(n - 32))
    }
}

/// Write a byte-aligned bit field sequence and return the bytes.
fn bits_bytes(fields: &[(i32, u64)]) -> Vec<u8> {
    let total: i32 = fields.iter().map(|f| f.0).sum();
    let mut pb = PutBitContext::with_capacity(((total + 7) / 8) as usize);
    for &(n, v) in fields {
        pb.put_bits(n, v);
    }
    pb.flush_put_bits();
    pb.output().to_vec()
}

fn write_obu_header(pb: &mut AVIOContext<DynBuffer>, type_: u32, flags: u64) {
    let bytes = bits_bytes(&[(5, u64::from(type_)), (3, flags)]);
    pb.avio_write(&bytes);
}

/// `update_extradata()`.
fn update_extradata(codec_config: &mut IAMFCodecConfig) -> Result<(), i32> {
    match codec_config.codec_id {
        AV_CODEC_ID_OPUS => {
            if codec_config.extradata.len() != 19 {
                return Err(AVERROR_INVALIDDATA);
            }
            let e = &mut codec_config.extradata;
            let version = av_rl8(&e[8..]);
            let pre_skip = av_rl16(&e[10..]);
            let sample_rate = av_rl32a(&e[12..]);
            let mapping_family = av_rl8(&e[18..]);
            av_wb8(&mut e[0..], version);
            av_wb8(&mut e[1..], 2); // set channels to stereo
            av_wb16(&mut e[2..], pre_skip); // Byte swap pre-skip
            av_wb32(&mut e[4..], sample_rate); // Byte swap sample rate
            av_wb16(&mut e[8..], 0); // set Output Gain to 0
            av_wb8(&mut e[10..], mapping_family);
            e.truncate(11); // extradata_size -= 8
        }
        AV_CODEC_ID_FLAC => {
            let mut buf = [0u8; 13];

            let mut pb = PutBitContext::with_capacity(buf.len());
            let mut gb = GetBitContext::init_get_bits(&codec_config.extradata);

            pb.put_bits32(gb.get_bits_long(32)); // min/max blocksize
            pb.put_bits63(48, get_bits64(&mut gb, 48)); // min/max framesize
            pb.put_bits(20, u64::from(gb.get_bits(20))); // samplerate
            gb.skip_bits(3);
            pb.put_bits(3, 1); // set channels to stereo
            let ret = pb.put_bits_left(buf.len());
            pb.put_bits(ret, u64::from(gb.get_bits(ret)));
            pb.flush_put_bits();

            let out = pb.output();
            let n = out.len().min(buf.len());
            buf[..n].copy_from_slice(&out[..n]);
            codec_config.extradata[..n].copy_from_slice(&buf[..n]);
        }
        _ => {}
    }

    Ok(())
}

/// `populate_audio_roll_distance()`.
fn populate_audio_roll_distance(codec_config: &mut IAMFCodecConfig) -> Result<(), i32> {
    match codec_config.codec_id {
        AV_CODEC_ID_OPUS => {
            if codec_config.nb_samples == 0 {
                return Err(EINVAL);
            }
            // ceil(3840 / nb_samples)
            codec_config.audio_roll_distance =
                -(1 + ((3840 - 1) / codec_config.nb_samples as i32));
        }
        AV_CODEC_ID_AAC => codec_config.audio_roll_distance = -1,
        AV_CODEC_ID_FLAC
        | AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S32LE => codec_config.audio_roll_distance = 0,
        _ => return Err(EINVAL),
    }

    Ok(())
}

/// `memcmp(a, b, offsetof(IAMFCodecConfig, extradata))`: every field before
/// `extradata` (its size is the vector length).
fn codec_config_prefix_eq(a: &IAMFCodecConfig, b: &IAMFCodecConfig) -> bool {
    a.codec_config_id == b.codec_config_id
        && a.codec_id == b.codec_id
        && a.codec_tag == b.codec_tag
        && a.nb_samples == b.nb_samples
        && a.audio_roll_distance == b.audio_roll_distance
        && a.sample_rate == b.sample_rate
        && a.extradata.len() == b.extradata.len()
}

/// `fill_codec_config()`: returns the codec config index.
fn fill_codec_config(
    iamf: &mut IAMFContext,
    stg: &StreamGroup,
    streams: &[AVStream],
    codec_config: &mut IAMFCodecConfig,
) -> Result<usize, i32> {
    let st = stg
        .stream_indexes
        .first()
        .and_then(|idx| streams.get(*idx as usize))
        .ok_or(EINVAL)?;

    if st.codecpar.frame_size == 0 {
        // "frame_size is unset for stream id %d"
        return Err(EINVAL);
    }

    codec_config.codec_id = st.codecpar.codec_id;
    codec_config.codec_tag = st.codecpar.codec_tag;
    match codec_config.codec_id {
        AV_CODEC_ID_OPUS => {
            codec_config.sample_rate = 48000;
            codec_config.nb_samples = av_rescale(
                i64::from(st.codecpar.frame_size),
                48000,
                i64::from(st.codecpar.sample_rate),
            ) as u32;
        }
        _ => {
            codec_config.sample_rate = st.codecpar.sample_rate;
            codec_config.nb_samples = st.codecpar.frame_size as u32;
        }
    }
    populate_audio_roll_distance(codec_config)?;
    if !st.codecpar.extradata.is_empty() {
        if st.codecpar.extradata.len() > i32::MAX as usize - AV_INPUT_BUFFER_PADDING_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        codec_config.extradata = st.codecpar.extradata.clone();
        update_extradata(codec_config)?;
    }

    let mut j = 0usize;
    while j < iamf.codec_configs.len() {
        let existing = &iamf.codec_configs[j];
        if codec_config_prefix_eq(existing, codec_config)
            && (codec_config.extradata.is_empty()
                || existing.extradata == codec_config.extradata)
        {
            break;
        }
        j += 1;
    }

    if j < iamf.codec_configs.len() {
        iamf.codec_configs[j] = codec_config.clone();
        return Ok(j);
    }

    codec_config.codec_config_id = iamf.codec_configs.len() as u32;
    iamf.codec_configs.push(codec_config.clone());
    Ok(iamf.codec_configs.len() - 1)}

/// `add_param_definition()`.
fn add_param_definition(
    iamf: &mut IAMFContext,
    param: &mut AVIAMFParamDefinition,
    audio_element: Option<usize>,
) -> Result<(), i32> {
    let codec_config = audio_element.and_then(|idx| {
        iamf
            .audio_elements
            .get(idx)
            .and_then(|el| iamf.codec_configs.get(el.codec_config_id as usize))
            .cloned()
    });

    if param.parameter_rate == 0 {
        let Some(cc) = &codec_config else {
            // "parameter_rate needed but not set for parameter_id %u"
            return Err(EINVAL);
        };
        param.parameter_rate = cc.sample_rate as u32;
    }
    if let Some(cc) = &codec_config {
        if param.duration == 0 {
            param.duration = av_rescale(
                i64::from(cc.nb_samples),
                i64::from(param.parameter_rate),
                i64::from(cc.sample_rate),
            ) as u32;
        }
        if param.constant_subblock_duration == 0 {
            param.constant_subblock_duration = av_rescale(
                i64::from(cc.nb_samples),
                i64::from(param.parameter_rate),
                i64::from(cc.sample_rate),
            ) as u32;
        }
    }

    iamf.param_definitions.push(IAMFParamDefinition {
        mode: i32::from(param.duration != 0),
        param: param.clone(),
        audio_element,
    });

    Ok(())
}

/// `av_channel_layout_subset(layout, UINT64_MAX)` for a mask-table entry.
fn subset_all(layout: &rustmpeg_util::AVChannelLayout) -> u64 {
    layout.subset(u64::MAX)
}

/// `ff_iamf_add_audio_element()`.
pub fn ff_iamf_add_audio_element(
    iamf: &mut IAMFContext,
    stg: &StreamGroup,
    streams: &[AVStream],
) -> Result<(), i32> {
    let StreamGroupParams::IamfAudioElement(iamf_audio_element) = &stg.params else {
        return Err(EINVAL);
    };

    if stg.stream_indexes.is_empty() {
        // "Audio Element id %"PRId64" has no streams"
        return Err(EINVAL);
    }

    if iamf_audio_element.audio_element_type == AV_IAMF_AUDIO_ELEMENT_TYPE_SCENE {
        let Some(layer) = iamf_audio_element.layers.first() else {
            return Err(EINVAL);
        };
        if iamf_audio_element.layers.len() != 1 {
            // "Invalid amount of layers for SCENE_BASED audio element. Must be 1"
            return Err(EINVAL);
        }
        if layer.ch_layout.order != rustmpeg_util::AV_CHANNEL_ORDER_CUSTOM
            && layer.ch_layout.order != rustmpeg_util::AV_CHANNEL_ORDER_AMBISONIC
        {
            // "Invalid channel layout for SCENE_BASED audio element"
            return Err(EINVAL);
        }
        if layer.ambisonics_mode > AV_IAMF_AMBISONICS_MODE_PROJECTION {
            // "Unsupported ambisonics mode %d"
            return Err(AVERROR_PATCHWELCOME);
        }
        for idx in &stg.stream_indexes {
            let st = streams.get(*idx as usize).ok_or(EINVAL)?;
            if st.codecpar.ch_layout.nb_channels > 1 {
                // "Invalid amount of channels in a stream for MONO mode ambisonics"
                return Err(EINVAL);
            }
        }
    } else {
        if iamf_audio_element.layers.is_empty() {
            // "Invalid amount of layers for CHANNEL_BASED audio element. Must be >= 1"
            return Err(EINVAL);
        }

        for (i, layer) in iamf_audio_element.layers.iter().enumerate() {
            let mut j = FF_IAMF_SCALABLE_CH_LAYOUTS
                .iter()
                .position(|m| subset_all(&layer.ch_layout) == *m);
            if j.is_none() {
                j = FF_IAMF_EXPANDED_SCALABLE_CH_LAYOUTS
                    .iter()
                    .position(|m| subset_all(&layer.ch_layout) == *m);
                if j.is_none() {
                    // "Unsupported channel layout in Audio Element id ..."
                    return Err(EINVAL);
                }
            }

            if i == 0 {
                continue;
            }

            let prev_layer = &iamf_audio_element.layers[i - 1];
            let prev_mask = subset_all(&prev_layer.ch_layout);
            if layer.ch_layout.subset(prev_mask) != prev_mask
                || layer.ch_layout.nb_channels <= prev_layer.ch_layout.nb_channels
            {
                // "Channel layout ... can't follow channel layout ..."
                return Err(EINVAL);
            }
        }
    }

    if iamf
        .audio_elements
        .iter()
        .any(|e| i64::from(e.audio_element_id) == stg.id)
    {
        // "Duplicated Audio Element id %"PRId64
        return Err(EINVAL);
    }

    let mut codec_config = IAMFCodecConfig::default();
    let codec_config_id = fill_codec_config(iamf, stg, streams, &mut codec_config)?;

    let element_index = iamf.audio_elements.len();
    let mut audio_element = IAMFAudioElement {
        element: iamf_audio_element.clone(),
        audio_element_id: stg.id as u32,
        codec_config_id: codec_config_id as u32,
        substreams: vec![IAMFSubStream::default(); stg.stream_indexes.len()],
        layers: vec![IAMFLayer::default(); iamf_audio_element.layers.len()],
        ..Default::default()
    };

    let mut j = 0usize;
    for (i, layer_el) in iamf_audio_element.layers.iter().enumerate() {
        let mut nb_channels = layer_el.ch_layout.nb_channels;
        if i != 0 {
            nb_channels -= iamf_audio_element.layers[i - 1].ch_layout.nb_channels;
        }
        while nb_channels > 0 && j < stg.stream_indexes.len() {
            let st = streams.get(stg.stream_indexes[j] as usize).ok_or(EINVAL)?;
            audio_element.substreams[j].audio_substream_id = st.id as u32;
            audio_element.layers[i].substream_count += 1;
            audio_element.layers[i].coupled_substream_count +=
                u32::from(st.codecpar.ch_layout.nb_channels == 2);
            nb_channels -= st.codecpar.ch_layout.nb_channels;
            j += 1;
        }
        if nb_channels != 0 {
            // "Invalid channel count across substreams in layer %u from stream group %u"
            return Err(EINVAL);
        }
    }

    for i in 0..audio_element.substreams.len() {
        for j in i + 1..audio_element.substreams.len() {
            if audio_element.substreams[i].audio_substream_id
                == audio_element.substreams[j].audio_substream_id
            {
                // "Duplicate id %u in streams %u and %u from stream group %u"
                return Err(EINVAL);
            }
        }
    }

    if let Some(param) = iamf_audio_element.demixing_info.clone() {
        let mut param = param;
        let param_definition = iamf.get_param_definition(param.parameter_id).cloned();

        if param.nb_subblocks != 1 {
            // "nb_subblocks in demixing_info for stream group %u is not 1"
            return Err(EINVAL);
        }

        if param_definition.is_none() {
            add_param_definition(iamf, &mut param, Some(element_index))?;
        }
    }
    if let Some(param) = iamf_audio_element.recon_gain_info.clone() {
        let mut param = param;
        let param_definition = iamf.get_param_definition(param.parameter_id).cloned();

        if param.nb_subblocks != 1 {
            // "nb_subblocks in recon_gain_info for stream group %u is not 1"
            return Err(EINVAL);
        }

        if param_definition.is_none() {
            add_param_definition(iamf, &mut param, Some(element_index))?;
        }
    }

    iamf.audio_elements.push(audio_element);

    Ok(())
}

/// `ff_iamf_add_mix_presentation()`.
pub fn ff_iamf_add_mix_presentation(
    iamf: &mut IAMFContext,
    stg: &StreamGroup,
    _streams: &[AVStream],
) -> Result<(), i32> {
    let StreamGroupParams::IamfMixPresentation(mix) = &stg.params else {
        return Err(EINVAL);
    };

    if stg.stream_indexes.is_empty() {
        // "Mix Presentation id %"PRId64" has no streams"
        return Err(EINVAL);
    }

    if iamf
        .mix_presentations
        .iter()
        .any(|m| i64::from(m.mix_presentation_id) == stg.id)
    {
        // "Duplicate Mix Presentation id %"PRId64
        return Err(EINVAL);
    }

    for (i, submix) in mix.submixes.iter().enumerate() {
        let Some(param) = &submix.output_mix_config else {
            // "output_mix_config is not present in submix %u ..."
            let _ = i;
            return Err(EINVAL);
        };
        if iamf.get_param_definition(param.parameter_id).is_none() {
            let mut p = param.clone();
            add_param_definition(iamf, &mut p, None)?;
        }

        for (j, element) in submix.elements.iter().enumerate() {
            let Some(param) = &element.element_mix_config else {
                // "element_mix_config is not present for element %u ..."
                let _ = j;
                return Err(EINVAL);
            };
            if iamf.get_param_definition(param.parameter_id).is_none() {
                let mut p = param.clone();
                add_param_definition(iamf, &mut p, None)?;
            }
        }
    }

    iamf.mix_presentations.push(IAMFMixPresentation {
        mix: mix.clone(),
        mix_presentation_id: stg.id as u32,
        language_label: Vec::new(),
    });

    Ok(())
}

/// `iamf_write_codec_config()`.
fn iamf_write_codec_config(
    _iamf: &IAMFContext,
    codec_config: &IAMFCodecConfig,
    pb: &mut AVIOContext<DynBuffer>,
) -> Result<(), i32> {
    let mut dyn_bc = avio_open_dyn_buf();

    dyn_bc.ffio_write_leb(codec_config.codec_config_id);
    dyn_bc.avio_wl32(codec_config.codec_tag);

    dyn_bc.ffio_write_leb(codec_config.nb_samples);
    dyn_bc.avio_wb16(codec_config.audio_roll_distance as u32);

    match codec_config.codec_id {
        AV_CODEC_ID_OPUS => dyn_bc.avio_write(&codec_config.extradata),
        AV_CODEC_ID_AAC => return Err(AVERROR_PATCHWELCOME),
        AV_CODEC_ID_FLAC => {
            dyn_bc.avio_w8(0x80);
            dyn_bc.avio_wb24(codec_config.extradata.len() as u32);
            dyn_bc.avio_write(&codec_config.extradata);
        }
        AV_CODEC_ID_PCM_S16LE => {
            dyn_bc.avio_w8(1);
            dyn_bc.avio_w8(16);
            dyn_bc.avio_wb32(codec_config.sample_rate as u32);
        }
        AV_CODEC_ID_PCM_S24LE => {
            dyn_bc.avio_w8(1);
            dyn_bc.avio_w8(24);
            dyn_bc.avio_wb32(codec_config.sample_rate as u32);
        }
        AV_CODEC_ID_PCM_S32LE => {
            dyn_bc.avio_w8(1);
            dyn_bc.avio_w8(32);
            dyn_bc.avio_wb32(codec_config.sample_rate as u32);
        }
        AV_CODEC_ID_PCM_S16BE => {
            dyn_bc.avio_w8(0);
            dyn_bc.avio_w8(16);
            dyn_bc.avio_wb32(codec_config.sample_rate as u32);
        }
        AV_CODEC_ID_PCM_S24BE => {
            dyn_bc.avio_w8(0);
            dyn_bc.avio_w8(24);
            dyn_bc.avio_wb32(codec_config.sample_rate as u32);
        }
        AV_CODEC_ID_PCM_S32BE => {
            dyn_bc.avio_w8(0);
            dyn_bc.avio_w8(32);
            dyn_bc.avio_wb32(codec_config.sample_rate as u32);
        }
        _ => {}
    }

    let (dyn_size, dyn_buf) = avio_get_dyn_buf(&mut dyn_bc);
    write_obu_header(pb, IAMF_OBU_IA_CODEC_CONFIG, 0);
    pb.ffio_write_leb(dyn_size as u32);
    pb.avio_write(&dyn_buf);

    Ok(())
}

/// `rescale_rational()`.
fn rescale_rational(q: AVRational, b: i32) -> i32 {
    i32::from(av_clip_int16(av_rescale(i64::from(q.num), i64::from(b), i64::from(q.den)) as i32))
}

/// `get_loudspeaker_layout()`: `(layout, expanded_layout)`.
fn get_loudspeaker_layout(layer: &AVIAMFLayer) -> (i32, i32) {
    let expanded_layout;

    let mut layout = FF_IAMF_SCALABLE_CH_LAYOUTS
        .iter()
        .position(|m| layer.ch_layout.compare(&channel_layout_from_mask(*m)) == 0);
    if layout.is_none() {
        layout = FF_IAMF_SCALABLE_CH_LAYOUTS
            .iter()
            .position(|m| subset_all(&layer.ch_layout) == *m);
    }
    if layout.is_none() {
        expanded_layout = FF_IAMF_EXPANDED_SCALABLE_CH_LAYOUTS
            .iter()
            .position(|m| layer.ch_layout.compare(&channel_layout_from_mask(*m)) == 0)
            .map_or(-1, |e| e as i32);
        let expanded_layout = if expanded_layout < 0 {
            FF_IAMF_EXPANDED_SCALABLE_CH_LAYOUTS
                .iter()
                .position(|m| subset_all(&layer.ch_layout) == *m)
                .map_or(-1, |e| e as i32)
        } else {
            expanded_layout
        };
        // C has `av_assert0((expanded_layout > 0 && expanded_layout < 13) ||
        // layout < 10)` here; the port returns the values instead of aborting.
        return (15, expanded_layout);
    }

    (layout.unwrap() as i32, -1)
}

/// `scalable_channel_layout_config()` (writer).
fn scalable_channel_layout_config(
    audio_element: &IAMFAudioElement,
    dyn_bc: &mut AVIOContext<DynBuffer>,
) -> Result<(), i32> {
    let element = &audio_element.element;

    let header = bits_bytes(&[(3, u64::from(element.nb_layers())), (5, 0)]);
    dyn_bc.avio_write(&header);

    for i in 0..element.layers.len() {
        let layer = &element.layers[i];
        let (layout, expanded_layout) = get_loudspeaker_layout(layer);
        let header = bits_bytes(&[
            (4, u64::from(layout as u32)),
            (1, u64::from(layer.output_gain_flags != 0)),
            (1, u64::from(layer.flags & AV_IAMF_LAYER_FLAG_RECON_GAIN != 0)),
            (2, 0), // reserved
            (8, u64::from(audio_element.layers[i].substream_count)),
            (8, u64::from(audio_element.layers[i].coupled_substream_count)),
        ]);
        dyn_bc.avio_write(&header);
        if layer.output_gain_flags != 0 {
            let header = bits_bytes(&[
                (6, u64::from(layer.output_gain_flags)),
                (2, 0),
                (16, rescale_rational(layer.output_gain, 1 << 8) as u32 as u64),
            ]);
            dyn_bc.avio_write(&header);
        }
        if expanded_layout >= 0 {
            dyn_bc.avio_w8(expanded_layout);
        }
    }

    Ok(())
}

/// `ambisonics_config()` (writer).
#[allow(clippy::similar_names)]
fn ambisonics_config(
    audio_element: &IAMFAudioElement,
    dyn_bc: &mut AVIOContext<DynBuffer>,
) -> Result<(), i32> {
    let element = &audio_element.element;
    let ilayer = &audio_element.layers[0];
    let layer = &element.layers[0];

    if audio_element.substreams.len() as u32 != ilayer.substream_count {
        return Err(EINVAL);
    }

    dyn_bc.ffio_write_leb(layer.ambisonics_mode as u32);
    dyn_bc.avio_w8(layer.ch_layout.nb_channels); // output_channel_count
    dyn_bc.avio_w8(audio_element.substreams.len() as i32); // substream_count

    if layer.ambisonics_mode == AV_IAMF_AMBISONICS_MODE_MONO {
        if layer.ch_layout.order == rustmpeg_util::AV_CHANNEL_ORDER_AMBISONIC {
            for i in 0..layer.ch_layout.nb_channels {
                dyn_bc.avio_w8(i);
            }
        } else {
            for i in 0..layer.ch_layout.nb_channels {
                dyn_bc.avio_w8(layer.ch_layout.map[i as usize].id);
            }
        }
    } else {
        let nb_demixing_matrix = (ilayer.coupled_substream_count + ilayer.substream_count)
            * layer.ch_layout.nb_channels as u32;
        if nb_demixing_matrix != layer.nb_demixing_matrix() {
            return Err(EINVAL);
        }
        dyn_bc.avio_w8(ilayer.coupled_substream_count as i32);
        for q in &layer.demixing_matrix {
            dyn_bc.avio_wb16(rescale_rational(*q, 1 << 15) as u32);
        }
    }

    Ok(())
}

/// `param_definition()`.
fn param_definition(
    _iamf: &IAMFContext,
    param_def: &IAMFParamDefinition,
    dyn_bc: &mut AVIOContext<DynBuffer>,
) -> Result<(), i32> {
    let param = &param_def.param;

    dyn_bc.ffio_write_leb(param.parameter_id);
    dyn_bc.ffio_write_leb(param.parameter_rate);
    dyn_bc.avio_w8(if param.duration != 0 { 0 } else { 1 << 7 });
    if param.duration != 0 {
        dyn_bc.ffio_write_leb(param.duration);
        dyn_bc.ffio_write_leb(param.constant_subblock_duration);
        if param.constant_subblock_duration == 0 {
            dyn_bc.ffio_write_leb(param.nb_subblocks);
            for subblock in &param.subblocks {
                dyn_bc.ffio_write_leb(subblock.subblock_duration());
            }
        }
    }

    Ok(())
}

/// `iamf_write_audio_element()`.
fn iamf_write_audio_element(
    iamf: &IAMFContext,
    audio_element: &IAMFAudioElement,
    pb: &mut AVIOContext<DynBuffer>,
) -> Result<(), i32> {
    let element = &audio_element.element;
    let codec_config = iamf
        .codec_configs
        .get(audio_element.codec_config_id as usize)
        .ok_or(EINVAL)?;
    let mut param_definition_types = AV_IAMF_PARAMETER_DEFINITION_DEMIXING;

    let mut dyn_bc = avio_open_dyn_buf();

    dyn_bc.ffio_write_leb(audio_element.audio_element_id);

    let header = bits_bytes(&[
        (3, element.audio_element_type as u64),
        (5, 0),
    ]);
    dyn_bc.avio_write(&header);

    dyn_bc.ffio_write_leb(audio_element.codec_config_id);
    dyn_bc.ffio_write_leb(audio_element.substreams.len() as u32);

    for substream in &audio_element.substreams {
        dyn_bc.ffio_write_leb(substream.audio_substream_id);
    }

    /* When audio_element_type = 1, num_parameters SHALL be set to 0 */
    if element.audio_element_type == AV_IAMF_AUDIO_ELEMENT_TYPE_SCENE {
        param_definition_types = 0;
    } else {
        let (layout, _expanded_layout) = get_loudspeaker_layout(
            element.layers.first().ok_or(EINVAL)?,
        );
        /* When the loudspeaker_layout = 15, the type PARAMETER_DEFINITION_DEMIXING SHALL NOT be present. */
        if layout == 15 {
            param_definition_types &= !AV_IAMF_PARAMETER_DEFINITION_DEMIXING;
            /* expanded_loudspeaker_layout SHALL only be present when num_layers = 1 and loudspeaker_layout is set to 15 */
            if element.layers.len() > 1 {
                // "expanded_loudspeaker_layout present when using more than one layer ..."
                return Err(EINVAL);
            }
        }
        /* When the loudspeaker_layout of the (non-)scalable channel audio (i.e., num_layers = 1) is less than or equal to 3.1.2ch,
         * (i.e., Mono, Stereo, or 3.1.2ch), the type PARAMETER_DEFINITION_DEMIXING SHALL NOT be present. */
        else if element.layers.len() == 1 && (layout == 0 || layout == 1 || layout == 8) {
            param_definition_types &= !AV_IAMF_PARAMETER_DEFINITION_DEMIXING;
        }
        /* When num_layers > 1, the type PARAMETER_DEFINITION_RECON_GAIN SHALL be present */
        if element.layers.len() > 1 {
            param_definition_types |= AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN;
        }
        /* When codec_id = fLaC or ipcm, the type PARAMETER_DEFINITION_RECON_GAIN SHALL NOT be present. */
        if codec_config.codec_tag == MKTAG_FLAC || codec_config.codec_tag == MKTAG_IPCM {
            param_definition_types &= !AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN;
        }
        if (param_definition_types & AV_IAMF_PARAMETER_DEFINITION_DEMIXING != 0)
            && element.demixing_info.is_none()
        {
            if element.layers.len() > 1 {
                let (layout, _) =
                    get_loudspeaker_layout(&element.layers[element.layers.len() - 1]);
                /* When the highest loudspeaker_layout of the scalable channel audio (i.e., num_layers > 1) is greater than 3.1.2ch,
                 * (i.e., 5.1.2ch, 5.1.4ch, 7.1.2ch, or 7.1.4ch), type PARAMETER_DEFINITION_DEMIXING SHALL be present. */
                if layout == 3 || layout == 4 || layout == 6 || layout == 7 {
                    // "demixing_info needed but not set in Stream Group #%u"
                    return Err(EINVAL);
                }
            }
            param_definition_types &= !AV_IAMF_PARAMETER_DEFINITION_DEMIXING;
        }
    }

    dyn_bc.ffio_write_leb(param_definition_types.count_ones()); // num_parameters

    if param_definition_types & AV_IAMF_PARAMETER_DEFINITION_DEMIXING != 0 {
        let param = element.demixing_info.as_ref().ok_or(EINVAL)?;
        let param_def = iamf
            .get_param_definition(param.parameter_id)
            .ok_or(AVERROR_INVALIDDATA)?;
        let AVIAMFParamSubblock::Demixing(demix) =
            param.get_subblock(0).ok_or(AVERROR_INVALIDDATA)?
        else {
            return Err(AVERROR_INVALIDDATA);
        };
        dyn_bc.ffio_write_leb(AV_IAMF_PARAMETER_DEFINITION_DEMIXING); // type

        param_definition(iamf, param_def, &mut dyn_bc)?;

        dyn_bc.avio_w8((demix.dmixp_mode << 5) as i32); // dmixp_mode
        dyn_bc.avio_w8((element.default_w << 4) as i32); // default_w
    }
    if param_definition_types & AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN != 0 {
        let param = element.recon_gain_info.as_ref().ok_or(EINVAL)?;

        // "recon_gain_info needed but not set in Stream Group #%u"
        dyn_bc.ffio_write_leb(AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN); // type

        let param_def = iamf
            .get_param_definition(param.parameter_id)
            .ok_or(AVERROR_INVALIDDATA)?;
        param_definition(iamf, param_def, &mut dyn_bc)?;
    }

    if element.audio_element_type == AV_IAMF_AUDIO_ELEMENT_TYPE_CHANNEL {
        scalable_channel_layout_config(audio_element, &mut dyn_bc)?;
    } else {
        ambisonics_config(audio_element, &mut dyn_bc)?;
    }

    let (dyn_size, dyn_buf) = avio_get_dyn_buf(&mut dyn_bc);
    write_obu_header(pb, IAMF_OBU_IA_AUDIO_ELEMENT, 0);
    pb.ffio_write_leb(dyn_size as u32);
    pb.avio_write(&dyn_buf);

    Ok(())
}

/// `iamf_write_mixing_presentation()`.
fn iamf_write_mixing_presentation(
    iamf: &IAMFContext,
    mix_presentation: &IAMFMixPresentation,
    pb: &mut AVIOContext<DynBuffer>,
) -> Result<(), i32> {
    let mix = &mix_presentation.mix;

    let mut dyn_bc = avio_open_dyn_buf();

    dyn_bc.ffio_write_leb(mix_presentation.mix_presentation_id); // mix_presentation_id
    dyn_bc.ffio_write_leb(av_dict_count(mix.annotations.as_ref()) as u32); // count_label

    // C shares one `tag` iterator across all annotation loops; after the key
    // loop it points at the last key, so the value loop of a non-empty
    // dictionary writes nothing (upstream quirk kept literal).
    let mut tag: Option<&rustmpeg_util::opt::AVDictionaryEntry> = None;
    while let Some(e) = av_dict_iterate(mix.annotations.as_ref(), tag) {
        dyn_bc.avio_put_str(Some(&e.key));
        tag = Some(e);
    }
    while let Some(e) = av_dict_iterate(mix.annotations.as_ref(), tag) {
        dyn_bc.avio_put_str(e.value.as_deref());
        tag = Some(e);
    }

    dyn_bc.ffio_write_leb(mix.submixes.len() as u32);
    for (i, sub_mix) in mix.submixes.iter().enumerate() {
        dyn_bc.ffio_write_leb(sub_mix.elements.len() as u32);
        for (j, submix_element) in sub_mix.elements.iter().enumerate() {
            let audio_element = iamf
                .audio_elements
                .iter()
                .find(|e| i64::from(e.audio_element_id) == i64::from(submix_element.audio_element_id))
                .ok_or(AVERROR_INVALIDDATA)?;
            dyn_bc.ffio_write_leb(submix_element.audio_element_id);

            if av_dict_count(submix_element.annotations.as_ref())
                != av_dict_count(mix.annotations.as_ref())
            {
                // "Inconsistent amount of labels in submix %d from Mix Presentation id #%u"
                let _ = (i, j, audio_element);
                return Err(EINVAL);
            }
            while let Some(e) = av_dict_iterate(submix_element.annotations.as_ref(), tag) {
                dyn_bc.avio_put_str(e.value.as_deref());
                tag = Some(e);
            }

            let header = bits_bytes(&[
                (2, submix_element.headphones_rendering_mode as u64),
                (6, 0),
            ]);
            dyn_bc.avio_write(&header);
            dyn_bc.ffio_write_leb(0); // rendering_config_extension_size

            let param_def = iamf
                .get_param_definition(
                    submix_element
                        .element_mix_config
                        .as_ref()
                        .ok_or(EINVAL)?
                        .parameter_id,
                )
                .ok_or(AVERROR_INVALIDDATA)?;
            param_definition(iamf, param_def, &mut dyn_bc)?;

            dyn_bc.avio_wb16(rescale_rational(submix_element.default_mix_gain, 1 << 8) as u32);
        }

        let param_def = iamf
            .get_param_definition(sub_mix.output_mix_config.as_ref().ok_or(EINVAL)?.parameter_id)
            .ok_or(AVERROR_INVALIDDATA)?;
        param_definition(iamf, param_def, &mut dyn_bc)?;
        dyn_bc.avio_wb16(rescale_rational(sub_mix.default_mix_gain, 1 << 8) as u32);

        dyn_bc.ffio_write_leb(sub_mix.layouts.len() as u32); // nb_layouts
        for submix_layout in &sub_mix.layouts {
            let dialogue = submix_layout.dialogue_anchored_loudness.num != 0
                && submix_layout.dialogue_anchored_loudness.den != 0;
            let album = submix_layout.album_anchored_loudness.num != 0
                && submix_layout.album_anchored_loudness.den != 0;

            let mut layout = usize::MAX;
            if submix_layout.layout_type == AV_IAMF_SUBMIX_LAYOUT_TYPE_LOUDSPEAKERS {
                layout = FF_IAMF_SOUND_SYSTEM_MAP
                    .iter()
                    .position(|m| {
                        submix_layout.sound_system.compare(&channel_layout_from_mask(m.layout))
                            == 0
                    })
                    .unwrap_or(usize::MAX);
                if layout >= FF_IAMF_SOUND_SYSTEM_MAP.len() {
                    // "Invalid Sound System value in a submix"
                    return Err(EINVAL);
                }
            } else if submix_layout.layout_type != AV_IAMF_SUBMIX_LAYOUT_TYPE_BINAURAL {
                // "Unsupported Layout Type value in a submix"
                return Err(EINVAL);
            }
            let header = if submix_layout.layout_type == AV_IAMF_SUBMIX_LAYOUT_TYPE_LOUDSPEAKERS {
                bits_bytes(&[
                    (2, submix_layout.layout_type as u64), // layout_type
                    (4, u64::from(FF_IAMF_SOUND_SYSTEM_MAP[layout].id)), // sound_system
                    (2, 0),                              // reserved
                ])
            } else {
                bits_bytes(&[
                    (2, submix_layout.layout_type as u64), // layout_type
                    (6, 0),                               // reserved
                ])
            };
            dyn_bc.avio_write(&header);

            let mut info_type = i32::from(
                submix_layout.true_peak.num != 0 && submix_layout.true_peak.den != 0,
            );
            info_type |= i32::from(dialogue || album) << 1;
            dyn_bc.avio_w8(info_type);
            dyn_bc.avio_wb16(rescale_rational(submix_layout.integrated_loudness, 1 << 8) as u32);
            dyn_bc.avio_wb16(rescale_rational(submix_layout.digital_peak, 1 << 8) as u32);
            if info_type & 1 != 0 {
                dyn_bc.avio_wb16(rescale_rational(submix_layout.true_peak, 1 << 8) as u32);
            }
            if info_type & 2 != 0 {
                dyn_bc.avio_w8(i32::from(dialogue) + i32::from(album)); // num_anchored_loudness
                if dialogue {
                    dyn_bc.avio_w8(IAMF_ANCHOR_ELEMENT_DIALOGUE as i32);
                    dyn_bc.avio_wb16(
                        rescale_rational(submix_layout.dialogue_anchored_loudness, 1 << 8) as u32,
                    );
                }
                if album {
                    dyn_bc.avio_w8(IAMF_ANCHOR_ELEMENT_ALBUM as i32);
                    dyn_bc.avio_wb16(
                        rescale_rational(submix_layout.album_anchored_loudness, 1 << 8) as u32,
                    );
                }
            }
        }
    }

    let (dyn_size, dyn_buf) = avio_get_dyn_buf(&mut dyn_bc);
    write_obu_header(pb, IAMF_OBU_IA_MIX_PRESENTATION, 0);
    pb.ffio_write_leb(dyn_size as u32);
    pb.avio_write(&dyn_buf);

    Ok(())
}

/// `ff_iamf_write_descriptors()`.
pub fn ff_iamf_write_descriptors(
    iamf: &IAMFContext,
    pb: &mut AVIOContext<DynBuffer>,
) -> Result<(), i32> {
    // Sequence Header
    pb.avio_w8((IAMF_OBU_IA_SEQUENCE_HEADER << 3) as i32);

    pb.ffio_write_leb(6);
    pb.avio_wb32(mkbetag(b'i', b'a', b'm', b'f'));
    pb.avio_w8(i32::from(iamf.audio_elements.len() > 1)); // primary_profile
    pb.avio_w8(i32::from(iamf.audio_elements.len() > 1)); // additional_profile

    for codec_config in &iamf.codec_configs {
        iamf_write_codec_config(iamf, codec_config, pb)?;
    }

    for audio_element in &iamf.audio_elements {
        iamf_write_audio_element(iamf, audio_element, pb)?;
    }

    for mix_presentation in &iamf.mix_presentations {
        iamf_write_mixing_presentation(iamf, mix_presentation, pb)?;
    }

    Ok(())
}

/// `write_parameter_block()`.
fn write_parameter_block(
    iamf: &IAMFContext,
    pb: &mut AVIOContext<DynBuffer>,
    param: &AVIAMFParamDefinition,
) -> Result<(), i32> {
    let param_definition = iamf
        .get_param_definition(param.parameter_id)
        .ok_or(EINVAL)?;

    if param.type_ > AV_IAMF_PARAMETER_DEFINITION_RECON_GAIN {
        // "Ignoring side data with unknown type %u"
        return Ok(());
    }

    if param.type_ != param_definition.param.type_ {
        // "Inconsistent values for Parameter Definition with ID %u in a packet"
        return Err(EINVAL);
    }

    let mut dyn_bc = avio_open_dyn_buf();

    write_obu_header(pb, IAMF_OBU_IA_PARAMETER_BLOCK, 0);

    dyn_bc.ffio_write_leb(param.parameter_id);
    if param_definition.mode == 0 {
        dyn_bc.ffio_write_leb(param.duration);
        dyn_bc.ffio_write_leb(param.constant_subblock_duration);
        if param.constant_subblock_duration == 0 {
            dyn_bc.ffio_write_leb(param.nb_subblocks);
        }
    }

    for i in 0..param.nb_subblocks {
        let subblock = param.get_subblock(i).ok_or(AVERROR_INVALIDDATA)?;

        match subblock {
            AVIAMFParamSubblock::MixGain(mix) => {
                if param_definition.mode == 0 && param.constant_subblock_duration == 0 {
                    dyn_bc.ffio_write_leb(mix.subblock_duration);
                }

                dyn_bc.ffio_write_leb(mix.animation_type as u32);

                dyn_bc.avio_wb16(rescale_rational(mix.start_point_value, 1 << 8) as u32);
                if mix.animation_type >= AV_IAMF_ANIMATION_TYPE_LINEAR as i32 {
                    dyn_bc.avio_wb16(rescale_rational(mix.end_point_value, 1 << 8) as u32);
                }
                if mix.animation_type == AV_IAMF_ANIMATION_TYPE_BEZIER as i32 {
                    dyn_bc.avio_wb16(rescale_rational(mix.control_point_value, 1 << 8) as u32);
                    dyn_bc.avio_w8(i32::from(rustmpeg_util::av_clip_uint8(av_rescale(
                        i64::from(mix.control_point_relative_time.num),
                        1 << 8,
                        i64::from(mix.control_point_relative_time.den),
                    ) as i32)));
                }
            }
            AVIAMFParamSubblock::Demixing(demix) => {
                if param_definition.mode == 0 && param.constant_subblock_duration == 0 {
                    dyn_bc.ffio_write_leb(demix.subblock_duration);
                }

                dyn_bc.avio_w8((demix.dmixp_mode << 5) as i32);
            }
            AVIAMFParamSubblock::ReconGain(recon) => {
                let audio_element = param_definition
                    .audio_element
                    .and_then(|idx| iamf.audio_elements.get(idx))
                    .map(|e| &e.element)
                    .ok_or(EINVAL)?;

                if param_definition.mode == 0 && param.constant_subblock_duration == 0 {
                    dyn_bc.ffio_write_leb(recon.subblock_duration);
                }

                for (j, layer) in audio_element.layers.iter().enumerate() {
                    if layer.flags & AV_IAMF_LAYER_FLAG_RECON_GAIN != 0 {
                        let mut recon_gain_flags = 0u32;
                        let mut k = 0i32;

                        while k < 7 {
                            recon_gain_flags |= (1 << k)
                                * u32::from(recon.recon_gain[j][k as usize] != 0);
                            k += 1;
                        }
                        while k < 12 {
                            recon_gain_flags |= (2 << k)
                                * u32::from(recon.recon_gain[j][k as usize] != 0);
                            k += 1;
                        }
                        if recon_gain_flags >> 8 != 0 {
                            recon_gain_flags |= 1 << k;
                        }

                        dyn_bc.ffio_write_leb(recon_gain_flags);
                        for k in 0..12 {
                            if recon.recon_gain[j][k] != 0 {
                                dyn_bc.avio_w8(i32::from(recon.recon_gain[j][k]));
                            }
                        }
                    }
                }
            }
        }
    }

    let (dyn_size, dyn_buf) = avio_get_dyn_buf(&mut dyn_bc);
    pb.ffio_write_leb(dyn_size as u32);
    pb.avio_write(&dyn_buf);

    Ok(())
}

/// `ff_iamf_write_parameter_blocks()`: writes the parameter block OBUs of
/// the packet's IAMF side data (mix, demixing, recon gain - in that order).
pub fn ff_iamf_write_parameter_blocks(
    iamf: &IAMFContext,
    pb: &mut AVIOContext<DynBuffer>,
    pkt: &AVPacket,
) -> Result<(), i32> {
    use rustmpeg_codec_core::avcodec::{
        AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM, AV_PKT_DATA_IAMF_MIX_GAIN_PARAM,
        AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
    };

    let get = |type_: i64| -> Result<Option<AVIAMFParamDefinition>, i32> {
        let Some(sd) = pkt.side_data.iter().find(|sd| i64::from(sd.0) == type_) else {
            return Ok(None);
        };
        AVIAMFParamDefinition::from_side_data(&sd.1).map(Some)
    };

    if let Some(mix) = get(AV_PKT_DATA_IAMF_MIX_GAIN_PARAM)? {
        write_parameter_block(iamf, pb, &mix)?;
    }
    if let Some(demix) = get(AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM)? {
        write_parameter_block(iamf, pb, &demix)?;
    }
    if let Some(recon) = get(AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM)? {
        write_parameter_block(iamf, pb, &recon)?;
    }

    Ok(())
}

/// `get_audio_element()`.
fn get_audio_element(c: &IAMFContext, audio_substream_id: u32) -> Option<&IAMFAudioElement> {
    c.audio_elements.iter().find(|audio_element| {
        audio_element
            .substreams
            .iter()
            .any(|substream| substream.audio_substream_id == audio_substream_id)
    })
}

/// `ff_iamf_write_audio_frame()`.
pub fn ff_iamf_write_audio_frame(
    iamf: &mut IAMFContext,
    pb: &mut AVIOContext<DynBuffer>,
    audio_substream_id: u32,
    pkt: &AVPacket,
) -> Result<(), i32> {
    use rustmpeg_codec_core::avcodec::{AV_PKT_DATA_NEW_EXTRADATA, AV_PKT_DATA_SKIP_SAMPLES};

    let type_ = if audio_substream_id <= 17 {
        audio_substream_id + IAMF_OBU_IA_AUDIO_FRAME_ID0
    } else {
        IAMF_OBU_IA_AUDIO_FRAME
    };

    let codec_config_id = get_audio_element(iamf, audio_substream_id)
        .ok_or(EINVAL)?
        .codec_config_id;
    if iamf.codec_configs.get(codec_config_id as usize).is_none() {
        return Err(EINVAL);
    }

    if pkt.size() == 0 {
        let new_extradata = pkt
            .side_data
            .iter()
            .find(|sd| i64::from(sd.0) == AV_PKT_DATA_NEW_EXTRADATA)
            .map(|sd| sd.1.clone());
        let Some(new_extradata) = new_extradata else {
            return Err(AVERROR_INVALIDDATA);
        };
        if new_extradata.len() > i32::MAX as usize - AV_INPUT_BUFFER_PADDING_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let codec_config = &mut iamf.codec_configs[codec_config_id as usize];
        codec_config.extradata = new_extradata;
        return update_extradata(codec_config);
    }

    let mut skip_samples = 0u32;
    let mut discard_padding = 0u32;
    if let Some(side_data) = pkt
        .side_data
        .iter()
        .find(|sd| i64::from(sd.0) == AV_PKT_DATA_SKIP_SAMPLES)
        .map(|sd| sd.1.as_slice())
    {
        if side_data.len() >= 10 {
            skip_samples = av_rl32(side_data);
            discard_padding = av_rl32(&side_data[4..]);
        }
    }

    let codec_config = iamf
        .codec_configs
        .get(codec_config_id as usize)
        .ok_or(EINVAL)?
        .clone();
    if codec_config.codec_id == AV_CODEC_ID_OPUS {
        // IAMF's num_samples_to_trim_at_start is the same as Opus's pre-skip.
        if skip_samples == 0 {
            skip_samples = if pkt.dts < 0 {
                av_rescale(pkt.dts.wrapping_neg(), 48000, i64::from(pkt.time_base.den)) as u32
            } else {
                0
            };
        }
        discard_padding = av_rescale(
            i64::from(discard_padding),
            48000,
            i64::from(pkt.time_base.den),
        ) as u32;
    }

    let mut dyn_bc = avio_open_dyn_buf();

    let header = bits_bytes(&[
        (5, u64::from(type_)),
        (1, 0), // obu_redundant_copy
        (1, u64::from(skip_samples != 0 || discard_padding != 0)),
        (1, 0), // obu_extension_flag
    ]);
    pb.avio_write(&header);

    if skip_samples != 0 || discard_padding != 0 {
        dyn_bc.ffio_write_leb(discard_padding);
        dyn_bc.ffio_write_leb(skip_samples);
    }

    if audio_substream_id > 17 {
        dyn_bc.ffio_write_leb(audio_substream_id);
    }

    let (dyn_size, dyn_buf) = avio_get_dyn_buf(&mut dyn_bc);
    pb.ffio_write_leb((dyn_size as u32).wrapping_add(pkt.size() as u32));
    pb.avio_write(&dyn_buf);
    pb.avio_write(pkt.data());

    Ok(())
}

fn av_rl32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rescale_rational_clips() {
        assert_eq!(rescale_rational(AVRational::new(0, 1), 256), 0);
        assert_eq!(rescale_rational(AVRational::new(1, 1), 256), 256);
        assert_eq!(rescale_rational(AVRational::new(1, 2), 256), 128);
        assert_eq!(rescale_rational(AVRational::new(1000, 1), 256), 32767);
    }

    #[test]
    fn leb_and_bits_helpers() {
        assert_eq!(bits_bytes(&[(5, 31), (3, 0)]), vec![0xF8]);
        assert_eq!(bits_bytes(&[(2, 2), (4, 0), (2, 0)]), vec![0x80]);
    }

    #[test]
    fn opus_audio_frame_trimming_uses_dts() {
        use rustmpeg_codec_core::codec_id::AV_CODEC_ID_OPUS;
        use rustmpeg_util::AVRational;

        let mut iamf = IAMFContext::default();
        let mut el = IAMFAudioElement::default();
        el.substreams.push(IAMFSubStream {
            audio_substream_id: 0,
            ..Default::default()
        });
        iamf.audio_elements.push(el);
        iamf.codec_configs.push(IAMFCodecConfig {
            codec_config_id: 0,
            codec_id: AV_CODEC_ID_OPUS,
            ..Default::default()
        });

        let mut pb = avio_open_dyn_buf();
        let mut pkt = AVPacket::new(&[1, 2, 3, 4]);
        pkt.dts = -312;
        pkt.time_base = AVRational::new(1, 48000);
        ff_iamf_write_audio_frame(&mut iamf, &mut pb, 0, &pkt).unwrap();

        let (size, data) = avio_get_dyn_buf(&mut pb);
        // header(1) + leb size(1) + discard leb(1) + skip leb(2) + payload(4)
        assert_eq!(size, 9);
        assert_eq!(data[0], 0x32); // type 6 (id0), trimming flag
        assert_eq!(data[1], 7); // payload 3 (trim fields) + 4
        assert_eq!(data[2], 0); // discard padding
        assert_eq!(&data[3..5], &[0xB8, 0x02]); // 312
        assert_eq!(&data[5..9], &[1, 2, 3, 4]);
    }
}
