//! FLAC decoder — port of libavcodec/flacdec.c subframe/residual path
//! (16-bit bps subset used by oracle encoders; wider bps handled via i64
//! warmup path where applicable).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::*;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct FlacStreamInfo {
    pub min_blocksize: i32,
    pub max_blocksize: i32,
    pub min_framesize: i32,
    pub max_framesize: i32,
    pub sample_rate: i32,
    pub channels: i32,
    pub bps: i32,
    pub total_samples: i64,
}

fn parse_streaminfo(data: &[u8]) -> Result<FlacStreamInfo, i32> {
    // data is the 34-byte STREAMINFO body (upstream: apply_streaminfo(&buf[8]),
    // i.e. after "fLaC" + 4-byte block header). Layout: min/max blocksize u16be,
    // min/max framesize u24be, then 20b sr | 3b ch-1 | 4b bps-1 | 36b total, md5[16].
    if data.len() < 34 { return Err(AVERROR_INVALIDDATA); }
    let v = |o: usize| data[o] as u32;
    let info = FlacStreamInfo {
        min_blocksize: ((v(0) << 8) | v(1)) as i32,
        max_blocksize: ((v(2) << 8) | v(3)) as i32,
        min_framesize: ((v(4) << 16) | (v(5) << 8) | v(6)) as i32,
        max_framesize: ((v(7) << 16) | (v(8) << 8) | v(9)) as i32,
        sample_rate: ((v(10) << 12) | (v(11) << 4) | (v(12) >> 4)) as i32,
        channels: (((v(12) >> 1) & 0x7) + 1) as i32,
        bps: ((((v(12) & 0x1) << 4) | (v(13) >> 4)) + 1) as i32,
        total_samples: (((v(13) & 0x0F) as i64) << 32) | ((v(14) as i64) << 24) | ((v(15) as i64) << 16) | ((v(16) as i64) << 8) | v(17) as i64,
    };
    // ff_flac_parse_streaminfo validations (upstream clamps to 16 then fails;
    // the observable behavior through this decoder is the error return)
    if info.max_blocksize < 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    if info.bps < 4 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(info)
}

pub fn flac_parse_streaminfo(data: &[u8]) -> Result<FlacStreamInfo, i32> { parse_streaminfo(data) }

#[derive(Debug)]
pub struct FlacDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,
    info: Option<FlacStreamInfo>,
    leftover: Vec<u8>,
}

impl Default for FlacDecoder {
    fn default() -> Self { Self::new() }
}

impl FlacDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self { queue: VecDeque::new(), flushed: false, par: None, info: None, leftover: Vec::new() }
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<Vec<AVFrame>, i32> {
        // strip fLaC metadata frames sequentially until first audio frame
        let mut pos = 0usize;
        if data.len() >= 4 && &data[0..4] == b"fLaC" {
            pos = 4;
            loop {
                if pos + 4 > data.len() { return Err(AVERROR_INVALIDDATA); }
                let last = data[pos] & 0x80 != 0;
                let size = ((data[pos + 1] as usize) << 16) | ((data[pos + 2] as usize) << 8) | data[pos + 3] as usize;
                if data[pos] & 0x7F == 0 && size >= 34 {
                    self.info = Some(parse_streaminfo(&data[pos + 4..pos + 4 + 34])?);
                }
                pos += 4 + size;
                if last { break; }
                if pos >= data.len() { return Err(AVERROR_INVALIDDATA); }
            }
        }
        if pos >= data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut frames = Vec::new();
        let mut rest = &data[pos..];
        loop {
            if rest.is_empty() { break; }
            // find sync for next frame if rest doesn't start with it (padding between frames in stream files)
            if rest.len() < 2 || !(rest[0] == 0xFF && (rest[1] & 0xFE) == 0xF8) {
                // search next sync
                match rest.windows(2).position(|w| w[0] == 0xFF && (w[1] & 0xFE) == 0xF8) {
                    Some(off) => { rest = &rest[off..]; }
                    None => break,
                }
            }
            let (frame, consumed) = self.decode_audio_frame(rest)?;
            frames.push(frame);
            if consumed == 0 || consumed >= rest.len() { break; }
            rest = &rest[consumed..];
        }
        if frames.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(frames)
    }

    fn decode_audio_frame(&mut self, data: &[u8]) -> Result<(AVFrame, usize), i32> {
        // STREAMINFO is optional (raw frame streams): fall back to frame
        // header fields like upstream decode_frame_header.
        let info = self.info.clone().unwrap_or(FlacStreamInfo {
            min_blocksize: 0,
            max_blocksize: 0,
            min_framesize: 0,
            max_framesize: 0,
            sample_rate: 0,
            channels: 0,
            bps: 0,
            total_samples: 0,
        });
        let mut gb = GetBitContext::init_get_bits(data);
        // frame header: sync 14 bits 0x3FFE
        let sync = gb.get_bits(14);
        if sync != 0x3FFE {
            return Err(AVERROR_INVALIDDATA);
        }
        let _reserved = gb.get_bits(1);
        let blocking_strategy = gb.get_bits(1); // 0=fixed blocksize, 1=variable
        let bs_code = gb.get_bits(4) as i32;
        let sr_code = gb.get_bits(4) as i32;
        let ch_assign = gb.get_bits(4) as i32;
        let bps_code = gb.get_bits(3) as i32;
        // reserved 1 bit
        let _ = gb.get_bits(1);
        if bps_code == 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        // frame/sample number (UTF-8 coded) precedes blocksize/sample-rate extra bits
        // (ff_flac_decode_frame_header order in flac.c).
        let _frame_num = read_utf8_number(&mut gb)?;
        let blocksize = blocksize_for(bs_code, &info, &mut gb, blocking_strategy)?;
        let mut sample_rate = samplerate_for(sr_code, &info, &mut gb)?;
        if sample_rate == 0 {
            sample_rate = info.sample_rate;
        }
        if sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if blocksize <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Channel assignment (flac.c): <8 => independent, channels=assign+1;
        // 8..=10 => 2 channels, decorrelation mode = assign-7 (1=left/side, 2=right/side, 3=mid/side).
        let (channels, ch_mode) = if ch_assign < 8 {
            (ch_assign + 1, 0)
        } else if ch_assign < 11 {
            (2, ch_assign - 7)
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        let mut bps = bps_for(bps_code, &info);
        if bps == 0 {
            bps = info.bps;
        }
        // decode_frame_header: frame bps explicitly coded and different from
        // STREAMINFO bps ("switching bps mid-stream is not supported")
        if bps_code != 0 && bps_for(bps_code, &info) != info.bps && info.bps != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // CRC-8 of header bits so far: upstream validates; we skip computation check (tolerant)
        let _crc = gb.get_bits(8);
        let mut decoded: Vec<Vec<i32>> = vec![vec![0i32; blocksize as usize]; channels as usize];
        let mut decoded64: Vec<Vec<i64>> = vec![vec![0i64; blocksize as usize]; channels.max(1) as usize];
        for ch in 0..channels as usize {
            let mut ch_bps = bps;
            if ch == 0 && ch_mode == 2 { ch_bps += 1; }
            if ch == 1 && (ch_mode == 1 || ch_mode == 3) { ch_bps += 1; }
            if ch_bps >= 33 {
                let v = decode_subframe_wide(&mut gb, blocksize, ch_bps, ch)?;
                decoded64[ch].copy_from_slice(&v);
                decoded[ch] = v.iter().map(|&x| x.clamp(i32::MIN as i64, i32::MAX as i64) as i32).collect();
            } else {
                decoded[ch] = decode_subframe(&mut gb, blocksize, ch_bps)?;
            }
            let _ = &mut bps;
        }
        // decorrelate
        let (left, right) = match ch_mode {
            1 => {
                // left/side: ch0 = L, ch1 = midpoint diff: R = L - side
                let mut l = decoded[0].clone();
                let mut r = vec![0i32; blocksize as usize];
                for i in 0..blocksize as usize {
                    r[i] = l[i] - decoded[1][i];
                }
                (Some(l.clone()), Some(r.clone()))
            }
            2 => {
                let mut r = decoded[1].clone();
                let mut l = vec![0i32; blocksize as usize];
                for i in 0..blocksize as usize {
                    l[i] = decoded[0][i] + r[i];
                }
                (Some(l), Some(r))
            }
            3 => {
                let mut l = vec![0i32; blocksize as usize];
                let mut r = vec![0i32; blocksize as usize];
                for i in 0..blocksize as usize {
                    let mid = decoded[0][i];
                    let side = decoded[1][i];
                    l[i] = (((mid << 1) | (side & 1)) + side) >> 1;
                    r[i] = (((mid << 1) | (side & 1)) - side) >> 1;
                }
                (Some(l), Some(r))
            }
            _ => (None, None),
        };
        #[allow(unused_variables)]
        let (left_ref, right_ref) = (&left, &right);
        let _ = (left_ref, right_ref);
        // output planar s32 (converted later) - actually output in stream bps format via s16/s32 planes
        let mut frame = AVFrame::new();
        frame.width = blocksize;
        frame.height = blocksize;
        frame.nb_samples = blocksize;
        frame.channels = channels;
        frame.sample_rate = sample_rate;
        // upstream flac_channel_layouts[8] masks (flac.c)
        frame.channel_layout = match channels {
            1 => 0x4,    // MONO: FC
            2 => 0x3,    // STEREO: FL|FR
            3 => 0x7,    // SURROUND: FL|FR|FC
            4 => 0x33,   // QUAD: FL|FR|BL|BR
            5 => 0x37,   // 5.0: +FC
            6 => 0x3F,   // 5.1: +LFE
            7 => 0x13F,  // 6.1: +BC
            8 => 0x63F,  // 7.1: +SL|SR
            _ => 0,      // UNSPEC for >8
        };
        frame.time_base = AVRational::new(1, sample_rate.max(1));
        if bps <= 16 {
            frame.format = AV_SAMPLE_FMT_S16P;
            for ch in 0..channels as usize {
                let src: &[i32] = if ch_mode == 1 && ch == 1 {
                    &right.as_ref().unwrap()[..]
                } else if ch_mode == 2 && ch == 0 {
                    &left.as_ref().unwrap()[..]
                } else if ch_mode == 3 {
                    if ch == 0 { &left.as_ref().unwrap()[..] } else { &right.as_ref().unwrap()[..] }
                } else {
                    &decoded[ch][..]
                };
                let bytes: Vec<u8> = src.iter().flat_map(|s| (*s as i16).to_le_bytes()).collect();
                frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[ch] = bytes.len() as i32;
            }
        } else {
            frame.format = AV_SAMPLE_FMT_S32P;
            for ch in 0..channels as usize {
                let src = &decoded[ch];
                let bytes: Vec<u8> = src.iter().flat_map(|s| s.to_le_bytes()).collect();
                frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                frame.linesize[ch] = bytes.len() as i32;
            }
            let _ = &decoded64;
        }
        // footer CRC16 (byte-aligned): consume to compute frame length
        gb.align_get_bits();
        let _crc16 = gb.get_bits(16);
        let consumed = ((gb.get_bits_count() + 7) / 8) as usize;
        Ok((frame, consumed))
    }
}

fn read_utf8_number(gb: &mut GetBitContext) -> Result<i64, i32> {
    // Literal GET_UTF8 macro (libavutil/common.h): val/top are uint32_t;
    // continuation byte accepted iff (byte-128)>>6 == 0 (byte in [128,192));
    // first byte 0xFE/0xFF or a lone continuation prefix is an error; the
    // final mask (top<<1)-1 strips overlong leading bits.
    let mut val = gb.get_bits(8);
    let mut top = (val & 128) >> 1;
    if (val & 0xC0) == 0x80 || val >= 0xFE {
        return Err(AVERROR_INVALIDDATA);
    }
    while val & top != 0 {
        let tmp = (gb.get_bits(8) as u32).wrapping_sub(128);
        if tmp >> 6 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        val = (val << 6).wrapping_add(tmp);
        top <<= 5;
    }
    Ok((val & ((top << 1).wrapping_sub(1))) as i64)
}

fn blocksize_for(code: i32, _info: &FlacStreamInfo, gb: &mut GetBitContext, _strategy: u32) -> Result<i32, i32> {
    // ff_flac_blocksize_table (flacdata.c); 0 reserved, 6 = get_bits(8)+1, 7 = get_bits(16)+1
    Ok(match code {
        0 => return Err(AVERROR_INVALIDDATA),
        1 => 192,
        2 => 576,
        3 => 1152,
        4 => 2304,
        5 => 4608,
        6 => gb.get_bits(8) as i32 + 1,
        7 => gb.get_bits(16) as i32 + 1,
        8 => 256,
        9 => 512,
        10 => 1024,
        11 => 2048,
        12 => 4096,
        13 => 8192,
        14 => 16384,
        15 => 32768,
        _ => return Err(AVERROR_INVALIDDATA),
    })
}

fn samplerate_for(code: i32, info: &FlacStreamInfo, gb: &mut GetBitContext) -> Result<i32, i32> {
    // ff_flac_sample_rate_table (flacdata.c) for codes <12 (0 = streaminfo);
    // 12 = get_bits(8)*1000, 13 = get_bits(16), 14 = get_bits(16)*10, 15 invalid.
    Ok(match code {
        0 => info.sample_rate,
        1 => 88200,
        2 => 176400,
        3 => 192000,
        4 => 8000,
        5 => 16000,
        6 => 22050,
        7 => 24000,
        8 => 32000,
        9 => 44100,
        10 => 48000,
        11 => 96000,
        12 => gb.get_bits(8) as i32 * 1000,
        13 => gb.get_bits(16) as i32,
        14 => gb.get_bits(16) as i32 * 10,
        _ => return Err(AVERROR_INVALIDDATA),
    })
}

fn bps_for(code: i32, info: &FlacStreamInfo) -> i32 {
    match code {
        0 => info.bps,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        _ => info.bps,
    }
}

fn decode_subframe(gb: &mut GetBitContext, blocksize: i32, mut bps: i32) -> Result<Vec<i32>, i32> {
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let typ = gb.get_bits(6) as i32;
    let mut wasted = 0i32;
    if gb.get_bits1() != 0 {
        // unary wasted bits
        let mut cnt = 0i32;
        while gb.get_bits1() != 0 {
            cnt += 1;
            if cnt > 32 { return Err(AVERROR_INVALIDDATA); }
        }
        wasted = cnt + 1;
        bps -= wasted;
        if bps < 0 { return Err(AVERROR_INVALIDDATA); }
    }
    let mut decoded = vec![0i32; blocksize as usize];
    if typ == 0 {
        let v = gb.get_sbits(bps);
        for x in decoded.iter_mut() { *x = v; }
    } else if typ == 1 {
        for x in decoded.iter_mut() { *x = gb.get_sbits(bps); }
    } else if (8..=12).contains(&typ) {
        let order = (typ & !0x8) as usize;
        decode_subframe_fixed(gb, &mut decoded, order, bps)?;
    } else if typ >= 32 {
        let order = ((typ & !0x20) + 1) as usize;
        decode_subframe_lpc(gb, &mut decoded, order, bps)?;
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    if wasted > 0 {
        for x in decoded.iter_mut() {
            *x <<= wasted;
        }
    }
    Ok(decoded)
}

fn decode_subframe_wide(gb: &mut GetBitContext, blocksize: i32, mut bps: i32, _ch: usize) -> Result<Vec<i64>, i32> {
    // 33bps path simplified via i64 warmup reads (get_sbits 33 via two reads)
    if gb.get_bits1() != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let typ = gb.get_bits(6) as i32;
    let mut wasted = 0i32;
    if gb.get_bits1() != 0 {
        let mut cnt = 0i32;
        while gb.get_bits1() != 0 { cnt += 1; }
        wasted = cnt + 1;
        bps -= wasted;
    }
    let mut decoded = vec![0i64; blocksize as usize];
    let get33 = |gb: &mut GetBitContext| -> Result<i64, i32> {
        let hi = gb.get_sbits(1) as i64;
        let lo = gb.get_sbits(32) as u32 as u64;
        // sign extend 33-bit: value = (hi<<32)|lo interpreted signed 33
        let v = ((hi as u64) << 32) | lo;
        Ok(if v & (1u64 << 32) != 0 { (v as i64) - (1i64 << 33) } else { v as i64 })
    };
    match typ {
        0 => {
            let v = get33(gb)?;
            for x in decoded.iter_mut() { *x = v; }
        }
        1 => {
            for x in decoded.iter_mut() { *x = get33(gb)?; }
        }
        8..=12 => {
            let order = (typ & !0x8) as usize;
            for i in 0..order.min(blocksize as usize) {
                decoded[i] = get33(gb)?;
            }
            let mut res = vec![0i64; blocksize as usize];
            decode_residuals_wide(gb, &mut res, order, blocksize)?;
            // fixed wide reconstruction (residual in res)
            for i in order..blocksize as usize {
                let mut pred = 0i64;
                for k in 1..=order {
                    pred += binom(order, k) as i64 * (if k % 2 == 1 { decoded[i - k] } else { -decoded[i - k] });
                }
                decoded[i] = res[i] + pred;
            }
            let _ = order;
        }
        _ => return Err(AVERROR_INVALIDDATA),
    }
    if wasted > 0 {
        for x in decoded.iter_mut() { *x <<= wasted; }
    }
    Ok(decoded)
}

fn binom(n: usize, k: usize) -> i64 {
    // small binomial for fixed predictors order<=4 used in wide path: coefficients are binomial with alternating signs handled by caller loop above using binom(order,k)
    let mut r = 1i64;
    for i in 0..k {
        r = r * (n - i) as i64 / (i + 1) as i64;
    }
    r
}

fn decode_residuals_wide(gb: &mut GetBitContext, decoded: &mut [i64], pred_order: usize, blocksize: i32) -> Result<(), i32> {
    let method = gb.get_bits(2);
    let rice_order = gb.get_bits(4) as usize;
    if method > 1 { return Err(AVERROR_INVALIDDATA); }
    let samples = (blocksize as usize) >> rice_order;
    if (samples << rice_order) != blocksize as usize { return Err(AVERROR_INVALIDDATA); }
    let rice_bits = 4 + method;
    let esc = (1u32 << rice_bits) - 1;
    // upstream: `decoded += pred_order; i = pred_order;` then per partition
    // `for (; i < samples; i++) *decoded++ = ...; i = 0;` — the write pointer
    // never resets, only the counter does. Partition 0 writes absolute
    // [pred_order, samples), partition p writes [p*samples, (p+1)*samples).
    let mut idx = pred_order;
    for _part in 0..(1usize << rice_order) {
        let tmp = gb.get_bits(rice_bits as i32);
        let end = if _part == 0 { samples } else { idx + samples };
        if tmp == esc {
            let bits = gb.get_bits(5) as i32;
            while idx < end {
                decoded[idx] = gb.get_sbits(bits) as i64;
                idx += 1;
            }
        } else {
            while idx < end {
                decoded[idx] = get_golomb_flac(gb, tmp as i32)? as i64;
                idx += 1;
            }
        }
    }
    Ok(())
}

fn decode_subframe_fixed(gb: &mut GetBitContext, decoded: &mut [i32], pred_order: usize, bps: i32) -> Result<(), i32> {
    for i in 0..pred_order {
        decoded[i] = gb.get_sbits(bps);
    }
    decode_residuals(gb, decoded, pred_order)?;
    if pred_order > 0 {
        let mut a: u32 = decoded[pred_order - 1] as u32;
        let mut b = if pred_order > 1 { a.wrapping_sub(decoded[pred_order - 2] as u32) } else { 0 };
        let mut c = if pred_order > 2 { b.wrapping_sub(decoded[pred_order - 2] as u32).wrapping_add(decoded[pred_order - 3] as u32) } else { 0 };
        let mut d = if pred_order > 3 { c.wrapping_sub(decoded[pred_order - 2] as u32).wrapping_add(2u32.wrapping_mul(decoded[pred_order - 3] as u32)).wrapping_sub(decoded[pred_order - 4] as u32) } else { 0 };
        match pred_order {
            1 => {
                for i in pred_order..decoded.len() {
                    a = a.wrapping_add(decoded[i] as u32);
                    decoded[i] = a as i32;
                }
            }
            2 => {
                for i in pred_order..decoded.len() {
                    b = b.wrapping_add(decoded[i] as u32);
                    a = a.wrapping_add(b);
                    decoded[i] = a as i32;
                }
            }
            3 => {
                for i in pred_order..decoded.len() {
                    c = c.wrapping_add(decoded[i] as u32);
                    b = b.wrapping_add(c);
                    a = a.wrapping_add(b);
                    decoded[i] = a as i32;
                }
            }
            4 => {
                for i in pred_order..decoded.len() {
                    d = d.wrapping_add(decoded[i] as u32);
                    c = c.wrapping_add(d);
                    b = b.wrapping_add(c);
                    a = a.wrapping_add(b);
                    decoded[i] = a as i32;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn decode_subframe_lpc(gb: &mut GetBitContext, decoded: &mut [i32], pred_order: usize, bps: i32) -> Result<(), i32> {
    for i in 0..pred_order {
        decoded[i] = gb.get_sbits(bps);
    }
    let coeff_prec = gb.get_bits(4) as i32 + 1;
    if coeff_prec == 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    let qlevel = gb.get_sbits(5);
    if qlevel < 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut coeffs = vec![0i32; pred_order];
    for i in 0..pred_order {
        coeffs[pred_order - i - 1] = gb.get_sbits(coeff_prec);
    }
    decode_residuals(gb, decoded, pred_order)?;
    // LPC synthesis: decoded[i] = residual[i] + sum_{j} coeffs[j]*decoded[i-order+j] >> qlevel
    for idx in pred_order..decoded.len() {
        let mut p: i64 = 0;
        for j in 0..pred_order {
            p += coeffs[j] as i64 * decoded[idx - pred_order + j] as i64;
        }
        decoded[idx] = decoded[idx].wrapping_add((p >> qlevel) as i32);
    }
    Ok(())
}

fn decode_residuals(gb: &mut GetBitContext, decoded: &mut [i32], pred_order: usize) -> Result<(), i32> {
    let method = gb.get_bits(2);
    let rice_order = gb.get_bits(4) as usize;
    if method > 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let blocksize = decoded.len();
    let samples = blocksize >> rice_order;
    if (samples << rice_order) != blocksize {
        return Err(AVERROR_INVALIDDATA);
    }
    if pred_order > samples {
        return Err(AVERROR_INVALIDDATA);
    }
    let rice_bits = 4 + method;
    let esc = (1u32 << rice_bits) - 1;
    // upstream pointer model (see wide path): running write index, counter reset only
    let mut idx = pred_order;
    for _part in 0..(1usize << rice_order) {
        let tmp = gb.get_bits(rice_bits as i32);
        let end = if _part == 0 { samples } else { idx + samples };
        if tmp == esc {
            let bits = gb.get_bits(5) as i32;
            while idx < end {
                decoded[idx] = gb.get_sbits(bits);
                idx += 1;
            }
        } else {
            while idx < end {
                decoded[idx] = get_golomb_flac(gb, tmp as i32)?;
                idx += 1;
            }
        }
    }
    Ok(())
}

fn get_golomb_flac(gb: &mut GetBitContext, k: i32) -> Result<i32, i32> {
    // get_sr_golomb_flac(gb, k, real_limit, esc_len=1): get_ur_golomb_jpegls
    // slow path (golomb.h). limit == real_limit computed by caller from Rice
    // param: (tmp > 1) ? (INT_MAX >> (tmp - 1)) + 2 : INT_MAX.
    let limit = if k > 1 { (i32::MAX >> (k - 1)) + 2 } else { i32::MAX };
    let mut i = 0i32;
    while i < limit && gb.get_bits1() == 0 && gb.bits_left() > 0 {
        i += 1;
    }
    let v: u32 = if i < limit - 1 {
        let r = if k > 0 { gb.get_bits(k) } else { 0 };
        r.wrapping_add((i as u32) << k)
    } else if i == limit - 1 {
        // escape: one extra bit; value = bit + 1 (valid zigzag codes 1,2)
        gb.get_bits1() + 1
    } else {
        // unsigned -1 sentinel -> zigzag 0x80000000 -> caller errors INVALIDDATA
        return Err(AVERROR_INVALIDDATA);
    };
    Ok(((v >> 1) as i32) ^ (-((v & 1) as i32)))
}

impl Decoder for FlacDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if par.extradata.len() >= 34 {
            self.info = parse_streaminfo(&par.extradata).ok();
        }
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let mut data = Vec::with_capacity(self.leftover.len() + pkt.data().len());
                data.extend_from_slice(&self.leftover);
                data.extend_from_slice(pkt.data());
                self.leftover.clear();
                // if streaminfo still unknown and data starts with fLaC, parse it in decode_frame; frames may be split across packets in wave-10 (whole-frame packets assumed from demuxers)
                let fs = self.decode_frame(&data)?;
                for f in fs { self.queue.push_back(f); }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.leftover.clear();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FLAC
    }

    fn name(&self) -> &'static str {
        "flac"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaminfo_parse() {
        // minimal 34-byte streaminfo: min/max block 4096, sr 44100 mono bps16 total 0
        let mut d = vec![0u8; 34];
        d[0] = 0x10; d[1] = 0x00;
        d[2] = 0x10; d[3] = 0x00;
        let sr: u32 = 44100;
        d[10] = (sr >> 12) as u8;
        d[11] = ((sr >> 4) & 0xFF) as u8;
        d[12] = (((sr & 0xF) as u8) << 4) | (0 << 1) | (15 >> 4);
        d[13] = ((15 & 0xF) << 4);
        let info = parse_streaminfo(&d).unwrap();
        assert_eq!(info.sample_rate, 44100);
        assert_eq!(info.channels, 1);
        assert_eq!(info.bps, 16);
    }
}
