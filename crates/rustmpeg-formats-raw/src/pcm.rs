//! Shared `libavformat/pcm.c` helpers used by the PVF, RSO and SoX demuxers,
//! plus the `av_get_packet` / `ffio_limit` AVIO semantics needed by MSF/SIFF.
//!
//! Upstream: `ff_pcm_default_packet_size`, `ff_pcm_read_packet`,
//! `ff_pcm_read_seek` (libavformat/pcm.c), `av_get_packet` /
//! `append_packet_chunked` (libavformat/utils.c), `ffio_limit`
//! (libavformat/aviobuf.c) and the `av_get_bits_per_sample` /
//! `av_get_exact_bits_per_sample` subset (libavcodec/utils.c).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{AVERROR_EOF, AVPacket, AvRounding, av_rescale_rnd_raw, pkt_flag};

/// `SANE_CHUNK_SIZE` (utils.c).
const SANE_CHUNK_SIZE: i32 = 50_000_000;
/// `PCM_DEMUX_TARGET_FPS` (pcm.c).
const PCM_DEMUX_TARGET_FPS: i64 = 10;

/// Shared PCM cursor state (`data_offset` is `AVFormatContext.data_offset`,
/// `pts` mirrors `ffstream(st)->cur_dts` updated by `ff_pcm_read_seek`).
#[derive(Debug, Default, Clone, Copy)]
pub struct PcmState {
    pub data_offset: i64,
    pub pts: i64,
}

/// `av_get_exact_bits_per_sample` subset covering every codec these demuxers
/// can create (libavcodec/utils.c).
#[must_use]
pub fn exact_bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_PCM_S8 | AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => 8,
        AV_CODEC_ID_PCM_S16BE
        | AV_CODEC_ID_PCM_S16LE
        | AV_CODEC_ID_PCM_U16BE
        | AV_CODEC_ID_PCM_U16LE => 16,
        AV_CODEC_ID_DERF_DPCM | AV_CODEC_ID_WADY_DPCM => 8,
        AV_CODEC_ID_PCM_S24BE
        | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_U24BE
        | AV_CODEC_ID_PCM_U24LE => 24,
        AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_S32LE
        | AV_CODEC_ID_PCM_U32BE
        | AV_CODEC_ID_PCM_U32LE
        | AV_CODEC_ID_PCM_F32BE
        | AV_CODEC_ID_PCM_F32LE => 32,
        AV_CODEC_ID_PCM_F64BE
        | AV_CODEC_ID_PCM_F64LE
        | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_S64LE => 64,
        _ => 0,
    }
}

/// `av_get_bits_per_sample` (libavcodec/utils.c): exact table plus the ADPCM
/// special cases relevant to these formats.
#[must_use]
pub fn bits_per_sample(codec_id: i32) -> i32 {
    match codec_id {
        AV_CODEC_ID_ADPCM_IMA_WAV
        | AV_CODEC_ID_ADPCM_MS
        | AV_CODEC_ID_ADPCM_IMA_QT
        | AV_CODEC_ID_ADPCM_AICA => 4,
        _ => exact_bits_per_sample(codec_id),
    }
}

/// `av_log2` for the non-negative ints this code uses (floor(log2); 0 -> 0).
fn av_log2(v: i64) -> i64 {
    if v <= 0 {
        0
    } else {
        i64::from(63 - (v as u64).leading_zeros())
    }
}

/// `ff_pcm_default_packet_size` (libavformat/pcm.c), literal port.
#[must_use]
pub fn pcm_default_packet_size(par: &AVCodecParameters) -> i64 {
    if par.block_align <= 0 {
        return -22; // AVERROR(EINVAL)
    }
    let ba = i64::from(par.block_align);
    let max_samples = i64::from(i32::MAX) / ba;
    let bits = bits_per_sample(par.codec_id);
    let mut bitrate = par.bit_rate;

    // Don't trust the codecpar bitrate if we can calculate it ourselves.
    if bits > 0
        && par.sample_rate > 0
        && par.ch_layout.nb_channels > 0
        && i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels)
            < i64::MAX / i64::from(bits)
    {
        bitrate =
            i64::from(bits) * i64::from(par.sample_rate) * i64::from(par.ch_layout.nb_channels);
    }

    let nb_samples = if bitrate > 0 {
        let v = (bitrate / 8 / PCM_DEMUX_TARGET_FPS / ba).clamp(1, max_samples);
        1i64 << av_log2(v)
    } else {
        // Fallback to a size based method for a non-pcm codec with unknown bitrate.
        (4096 / ba).clamp(1, max_samples)
    };
    ba * nb_samples
}

/// `ffio_limit` (libavformat/aviobuf.c).
///
/// The C `FFIOContext.maxsize` starts at 0 for a freshly opened input and is
/// lazily resolved to the file size here; the stateless local `AvioRead`
/// reproduces that by recomputing the same value on every call (observably
/// identical for a file-backed source).
pub fn ffio_limit(io: &mut dyn AvioRead, size: i32) -> i32 {
    let mut maxsize: i64 = 0;
    let mut size = size;
    if maxsize >= 0 {
        let pos = io.avio_tell();
        let mut remaining = maxsize - pos;
        if remaining < i64::from(size) {
            let newsize = io.avio_size();
            if maxsize == 0 || maxsize < newsize {
                maxsize = newsize - i64::from(newsize == 0);
            }
            if pos > maxsize && maxsize >= 0 {
                maxsize = -5; // AVERROR(EIO)
            }
            if maxsize >= 0 {
                remaining = maxsize - pos;
            }
        }
        if maxsize >= 0 && remaining < i64::from(size) && size > 1 {
            // remaining + !remaining, truncated to int.
            size = (remaining + i64::from(remaining == 0)) as i32;
        }
    }
    size
}

/// `av_get_packet` (libavformat/utils.c): read up to `size` bytes into a new
/// packet, `pos` recorded before the read. A short read keeps the bytes read
/// and sets `AV_PKT_FLAG_CORRUPT`; an immediate EOF is `AVERROR_EOF`.
pub fn av_get_packet(io: &mut dyn AvioRead, size: i32) -> Result<AVPacket, i32> {
    let pos = io.avio_tell();
    let mut data: Vec<u8> = Vec::new();
    let mut remaining = size;
    let mut ret: i32;
    loop {
        let mut read_size = remaining;
        if read_size > SANE_CHUNK_SIZE / 10 {
            read_size = ffio_limit(io, read_size);
            // If filesize/maxsize is unknown, limit to SANE_CHUNK_SIZE.
            read_size = read_size.min(SANE_CHUNK_SIZE);
        }
        let prev = data.len();
        if read_size < 0 {
            // av_grow_packet(): AVERROR(EINVAL) for negative sizes.
            ret = -22;
            break;
        }
        if data.try_reserve_exact(read_size as usize).is_err() {
            ret = -12; // AVERROR(ENOMEM)
            break;
        }
        data.resize(prev + read_size as usize, 0);
        ret = match io.avio_read(&mut data[prev..]) {
            Ok(0) if read_size > 0 => AVERROR_EOF,
            Ok(n) => n as i32,
            Err(e) => e,
        };
        if ret != read_size {
            data.truncate(prev + ret.max(0) as usize);
            break;
        }
        remaining -= read_size;
        if remaining <= 0 {
            break;
        }
    }
    let corrupt = remaining > 0;
    let mut pkt = AVPacket::new(&data);
    pkt.pos = pos;
    if corrupt {
        pkt.flags |= pkt_flag::CORRUPT;
    }
    if data.is_empty() && ret < 0 {
        Err(ret)
    } else {
        Ok(pkt)
    }
}

/// Replace a packet's payload while keeping every other field.
fn set_packet_data(pkt: &mut AVPacket, data: &[u8], flags: i32) {
    let pts = pkt.pts;
    let dts = pkt.dts;
    let duration = pkt.duration;
    let stream_index = pkt.stream_index;
    let pos = pkt.pos;
    let time_base = pkt.time_base;
    let side_data = std::mem::take(&mut pkt.side_data);
    *pkt = AVPacket::new(data);
    pkt.flags = flags;
    pkt.pts = pts;
    pkt.dts = dts;
    pkt.duration = duration;
    pkt.stream_index = stream_index;
    pkt.pos = pos;
    pkt.time_base = time_base;
    pkt.side_data = side_data;
}

/// `append_packet_chunked` (libavformat/utils.c), literal port.
///
/// Reads in sane-sized chunks, growing the packet as it goes. A short read
/// keeps the bytes read and sets `AV_PKT_FLAG_CORRUPT`; the return value is
/// the number of bytes appended when the packet grew, otherwise the last
/// read result (which can be negative).
fn append_packet_chunked(
    io: &mut dyn AvioRead,
    pkt: &mut AVPacket,
    mut size: i32,
) -> Result<i32, i32> {
    let orig_size = pkt.size();
    let mut data = pkt.data().to_vec();
    let mut flags = pkt.flags;
    let mut ret: i32 = 0;

    while size > 0 {
        let prev_size = data.len();
        let mut read_size = size;
        if read_size > SANE_CHUNK_SIZE / 10 {
            read_size = ffio_limit(io, read_size);
            read_size = read_size.min(SANE_CHUNK_SIZE);
        }

        // av_grow_packet(pkt, read_size).
        if read_size < 0 {
            ret = -22;
            break;
        }
        let max_grow = i32::MAX as usize - 64;
        if data.len() > max_grow || read_size as usize > max_grow - data.len() {
            ret = -22;
            break;
        }
        if data.try_reserve_exact(read_size as usize).is_err() {
            ret = -12; // AVERROR(ENOMEM)
            break;
        }
        data.resize(prev_size + read_size as usize, 0);

        ret = match io.avio_read(&mut data[prev_size..]) {
            Ok(0) if read_size > 0 => AVERROR_EOF,
            Ok(n) => n as i32,
            Err(e) => e,
        };
        if ret != read_size {
            // av_shrink_packet(pkt, prev_size + FFMAX(ret, 0));
            data.truncate(prev_size + ret.max(0) as usize);
            break;
        }
        size -= read_size;
    }
    if size > 0 {
        flags |= pkt_flag::CORRUPT;
    }
    if data.is_empty() {
        // av_packet_unref(): the packet is reset, flags included.
        flags = 0;
    }
    set_packet_data(pkt, &data, flags);

    let appended = data.len() as i64 - orig_size as i64;
    if appended > 0 {
        Ok(appended as i32)
    } else if ret < 0 {
        // The C caller compares the returned int against 0; keep the exact
        // negative value by turning it into the local error channel.
        Err(ret)
    } else {
        Ok(ret)
    }
}

/// `av_append_packet` (libavformat/utils.c): an empty packet starts with
/// `av_get_packet`, otherwise the chunked append above runs.
pub fn av_append_packet(
    io: &mut dyn AvioRead,
    pkt: &mut AVPacket,
    size: i32,
) -> Result<i32, i32> {
    if pkt.size() == 0 {
        let fresh = av_get_packet(io, size)?;
        let len = fresh.size() as i32;
        *pkt = fresh;
        return Ok(len);
    }
    append_packet_chunked(io, pkt, size)
}

/// `ff_pcm_read_packet` (libavformat/pcm.c), literal port.
pub fn pcm_read_packet(ctx: &AVFormatContext, io: &mut dyn AvioRead) -> Result<AVPacket, i32> {
    let Some(st) = ctx.streams.first() else {
        return Err(-22);
    };
    let size = pcm_default_packet_size(&st.codecpar);
    if size < 0 {
        return Err(size as i32);
    }
    let mut pkt = av_get_packet(io, size as i32)?;
    pkt.flags &= !pkt_flag::CORRUPT;
    pkt.stream_index = 0;
    // Local harness convention: the packet carries the stream time base
    // (upstream sets AVPacket.time_base in the mux path only).
    pkt.time_base = st.time_base;
    Ok(pkt)
}

/// `ff_pcm_read_seek` (libavformat/pcm.c), literal port.
///
/// Upstream ignores `AVSEEK_FLAG_BYTE`: the timestamp is always in the stream
/// time base and only `AVSEEK_FLAG_BACKWARD` changes the rounding mode. The
/// local trait has no flags argument, so `by_bytes` is informational and the
/// forward (`AV_ROUND_UP`) mode is used, like the AU/W64 ports.
pub fn pcm_read_seek(
    state: &mut PcmState,
    ctx: &AVFormatContext,
    io: &mut dyn AvioRead,
    timestamp: i64,
    _by_bytes: bool,
) -> Result<(), i32> {
    let Some(st) = ctx.streams.first() else {
        return Err(-1);
    };
    let par = &st.codecpar;
    let block_align = if par.block_align != 0 {
        par.block_align
    } else {
        (bits_per_sample(par.codec_id) * par.ch_layout.nb_channels) >> 3
    };
    let byte_rate = if par.bit_rate != 0 {
        par.bit_rate >> 3
    } else {
        i64::from(block_align) * i64::from(par.sample_rate)
    };
    let tb_num = i64::from(st.time_base.num);
    let tb_den = i64::from(st.time_base.den);

    if block_align <= 0 || byte_rate <= 0 || timestamp.max(tb_num) > i64::MAX / byte_rate {
        return Err(-1);
    }
    let timestamp = timestamp.max(0);

    // pos = av_rescale_rnd(timestamp * byte_rate, tb.num,
    //                      tb.den * block_align, AV_ROUND_UP);
    let scaled = av_rescale_rnd_raw(
        timestamp.wrapping_mul(byte_rate),
        tb_num,
        tb_den.wrapping_mul(i64::from(block_align)),
        AvRounding::Up.as_i32(),
    );
    if scaled < 0 {
        return Err(-1);
    }
    if scaled > (i64::MAX - state.data_offset.max(0)) / i64::from(block_align) {
        return Err(-1);
    }
    let pos = scaled * i64::from(block_align);

    // ffstream(st)->cur_dts = av_rescale(pos, tb.den, byte_rate * tb.num);
    state.pts = rustmpeg_util::av_rescale(pos, tb_den, byte_rate.wrapping_mul(tb_num));
    io.avio_seek(pos + state.data_offset, 0)?;
    Ok(())
}
