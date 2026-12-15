//! AC-3 decoder — port of `libavcodec/ac3dec.c` (float path, plain AC-3
//! syntax: bsid <= 10; E-AC-3 returns ENOSYS for now) with tables from
//! `ac3tab.c`/`ac3dec_data.c`/`ac3.c` (see `ac3_tables.rs`).
//!
//! IMDCT is a naive O(N^2) DCT-IV-style transform calibrated against the
//! oracle; overlap-add uses the literal `vector_fmul_window` loop and
//! KBD window (alpha=5.0, n=256) ported from `libavutil/float_dsp.c` /
//! `kbdwin.c`. Output is FLTP planar (1536 samples per frame).

use crate::ac3_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::error::AVERROR_INVALIDDATA;
use rustmpeg_util::*;
use std::collections::VecDeque;

pub const AC3_MAX_CHANNELS: usize = 7;
pub const CPL_CH: usize = 0;
pub const AC3_MAX_COEFS: usize = 256;
pub const AC3_BLOCK_SIZE: usize = 256;
pub const AC3_MAX_BLOCKS: usize = 6;
pub const AC3_CRITICAL_BANDS: usize = 50;
pub const AC3_MAX_CPL_BANDS: usize = 18;

// channel modes (acmod)
const CHMODE_DUALMONO: i32 = 0;
const CHMODE_MONO: i32 = 1;
const CHMODE_STEREO: i32 = 2;
const CHMODE_2F1R: i32 = 4;
const CHMODE_3F1R: i32 = 5;
const CHMODE_2F2R: i32 = 6;
const CHMODE_3F2R: i32 = 7;

// E-AC-3 frame types
const EAC3_FRAME_TYPE_INDEPENDENT: i32 = 0;
const _EAC3_FRAME_TYPE_DEPENDENT: i32 = 1;
const EAC3_FRAME_TYPE_AC3_CONVERT: i32 = 2;
const _EAC3_FRAME_TYPE_RESERVED: i32 = 3;
const EAC3_BLOCKS: [i32; 4] = [1, 2, 3, 6];

const EXP_REUSE: i32 = 0;
const EXP_D15: i32 = 1;
const EXP_D25: i32 = 2;
const _EXP_D45: i32 = 3;

const DBA_REUSE: i32 = 0;
const DBA_NEW: i32 = 1;
const DBA_NONE: i32 = 2;
const DBA_RESERVED: i32 = 3;

const LEVEL_MINUS_3DB: f32 = core::f32::consts::FRAC_1_SQRT_2;

#[derive(Debug, Clone, Copy)]
struct BitAllocParams {
    sr_code: i32,
    sr_shift: i32,
    slow_decay: i32,
    fast_decay: i32,
    slow_gain: i32,
    db_per_bit: i32,
    floor: i32,
    cpl_fast_leak: i32,
    cpl_slow_leak: i32,
}

impl Default for BitAllocParams {
    fn default() -> Self {
        Self {
            sr_code: 0,
            sr_shift: 0,
            slow_decay: 0,
            fast_decay: 0,
            slow_gain: 0,
            db_per_bit: 0,
            floor: 0,
            cpl_fast_leak: 0,
            cpl_slow_leak: 0,
        }
    }
}

/// Lagged Fibonacci generator (libavutil/lfg) for dither noise.
#[derive(Clone)]
struct Lfg {
    state: [u32; 64],
    index: u32,
}

impl Lfg {
    fn new(seed: u32) -> Self {
        let mut c = Self { state: [0; 64], index: 0 };
        let mut tmp = [0u8; 16];
        for i in (8..64).step_by(4) {
            tmp[0..4].copy_from_slice(&seed.to_le_bytes());
            tmp[4] = i as u8;
            let digest = av_md5_digest(&tmp);
            tmp[..16].copy_from_slice(&digest);
            for k in 0..4 {
                c.state[i + k] = u32::from_le_bytes(tmp[k * 4..k * 4 + 4].try_into().unwrap());
            }
        }
        c
    }
    fn get(&mut self) -> u32 {
        let idx = self.index;
        let a = self.state[(idx.wrapping_sub(24) & 63) as usize]
            .wrapping_add(self.state[(idx.wrapping_sub(55) & 63) as usize]);
        self.state[(idx & 63) as usize] = a;
        self.index = idx.wrapping_add(1);
        a
    }
}

fn kbd_window() -> [f32; 256] {
    // ff_kbd_window_init(window, 5.0, 256)
    let n = 256usize;
    let alpha2 = 4.0 * (5.0 * core::f64::consts::PI / n as f64).powi(2);
    let mut temp = [0f64; 129];
    let mut scale = 0.0f64;
    for i in 0..=n / 2 {
        let tmp = i as f64 * (n - i) as f64 * alpha2;
        temp[i] = av_bessel_i0(tmp.sqrt());
        scale += temp[i] * (1.0 + if i != 0 && i < n / 2 { 1.0 } else { 0.0 });
    }
    scale = 1.0 / (scale + 1.0);
    let mut win = [0f32; 256];
    let mut sum = 0.0f64;
    for i in 0..=n / 2 {
        sum += temp[i];
        win[i] = (sum * scale).sqrt() as f32;
    }
    for i in (n / 2 + 1)..n {
        sum += temp[n - i];
        win[i] = (sum * scale).sqrt() as f32;
    }
    win
}

#[derive(Clone)]
struct Ac3State {
    // header-derived
    bitstream_id: i32,
    bitstream_mode: i32,
    channel_mode: i32,
    lfe_on: bool,
    sample_rate: i32,
    bit_rate: i32,
    channels: i32,
    fbw_channels: i32,
    lfe_ch: i32, // 1-based C index (fbw_channels+1 when lfe)
    frame_size: i32,
    num_blocks: i32,
    center_mix_level: i32,
    surround_mix_level: i32,
    // params
    bit_alloc: BitAllocParams,
    // per-channel state (index 0 = CPL, 1..=6 channels)
    start_freq: [i32; AC3_MAX_CHANNELS],
    end_freq: [i32; AC3_MAX_CHANNELS],
    exp_strategy: [[i32; AC3_MAX_CHANNELS]; AC3_MAX_BLOCKS],
    num_exp_groups: [i32; AC3_MAX_CHANNELS],
    dexps: [[i8; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    psd: [[i16; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    band_psd: [[i16; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
    mask: [[i16; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
    bap: [[u8; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    snr_offset: [i32; AC3_MAX_CHANNELS],
    fast_gain: [i32; AC3_MAX_CHANNELS],
    block_switch: [i32; AC3_MAX_CHANNELS],
    dither_flag: [i32; AC3_MAX_CHANNELS],
    channel_in_cpl: [i32; AC3_MAX_CHANNELS],
    cpl_in_use: [i32; AC3_MAX_BLOCKS],
    num_cpl_bands: i32,
    cpl_band_sizes: [u8; AC3_MAX_CPL_BANDS],
    cpl_band_struct: [u8; AC3_MAX_CPL_BANDS],
    first_cpl_coords: [i32; AC3_MAX_CHANNELS],
    cpl_coords: [[i32; AC3_MAX_CPL_BANDS]; AC3_MAX_CHANNELS],
    phase_flags: [i32; AC3_MAX_CPL_BANDS],
    phase_flags_in_use: bool,
    first_cpl_leak: bool,
    num_rematrixing_bands: i32,
    rematrixing_flags: [i32; 5],
    dba_mode: [i32; AC3_MAX_CHANNELS],
    dba_nsegs: [i32; AC3_MAX_CHANNELS],
    dba_offsets: [[u8; 8]; AC3_MAX_CHANNELS],
    dba_lengths: [[u8; 8]; AC3_MAX_CHANNELS],
    dba_values: [[u8; 8]; AC3_MAX_CHANNELS],
    // dynamic range (float gains applied in decode_audio_block)
    dynamic_range: [f32; 2],
    // E-AC-3 state (syntax flags from ff_eac3_parse_header)
    eac3: bool,
    frame_type: i32,
    substreamid: i32,
    snr_offset_strategy: i32,
    block_switch_syntax: bool,
    dither_flag_syntax: bool,
    bit_allocation_syntax: bool,
    fast_gain_syntax: bool,
    dba_syntax: bool,
    skip_syntax: bool,
    cpl_strategy_exists: [bool; AC3_MAX_BLOCKS],
    channel_uses_aht: [bool; AC3_MAX_CHANNELS],
    pre_mantissa: [[[i32; 6]; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    spx_in_use: bool,
    channel_uses_spx: [bool; AC3_MAX_CHANNELS],
    first_spx_coords: [i32; AC3_MAX_CHANNELS],
    spx_atten_code: [i32; AC3_MAX_CHANNELS],
    spx_dst_start_freq: i32,
    spx_src_start_freq: i32,
    spx_dst_end_freq: i32,
    num_spx_bands: i32,
    spx_band_sizes: [u8; 17],
    spx_band_struct: [u8; 17],
    spx_noise_blend: [[f32; 17]; AC3_MAX_CHANNELS],
    spx_signal_blend: [[f32; 17]; AC3_MAX_CHANNELS],
    // work arrays
    coeffs: [[f32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    delay: [[f32; 256]; AC3_MAX_CHANNELS],
    lfg: Lfg,
    dyn_tab: [f32; 256],
}

impl Ac3State {
    fn new() -> Self {
        Self {
            bitstream_id: 0,
            bitstream_mode: 0,
            channel_mode: 0,
            lfe_on: false,
            sample_rate: 0,
            bit_rate: 0,
            channels: 0,
            fbw_channels: 0,
            lfe_ch: 0,
            frame_size: 0,
            num_blocks: 6,
            center_mix_level: 5,
            surround_mix_level: 6,
            bit_alloc: BitAllocParams::default(),
            start_freq: [0; AC3_MAX_CHANNELS],
            end_freq: [0; AC3_MAX_CHANNELS],
            exp_strategy: [[0; AC3_MAX_CHANNELS]; AC3_MAX_BLOCKS],
            num_exp_groups: [0; AC3_MAX_CHANNELS],
            dexps: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            psd: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            band_psd: [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
            mask: [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
            bap: [[0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            snr_offset: [0; AC3_MAX_CHANNELS],
            fast_gain: [0; AC3_MAX_CHANNELS],
            block_switch: [0; AC3_MAX_CHANNELS],
            dither_flag: [0; AC3_MAX_CHANNELS],
            channel_in_cpl: [0; AC3_MAX_CHANNELS],
            cpl_in_use: [0; AC3_MAX_BLOCKS],
            num_cpl_bands: 0,
            cpl_band_sizes: [0; AC3_MAX_CPL_BANDS],
            cpl_band_struct: [0; AC3_MAX_CPL_BANDS],
            first_cpl_coords: [0; AC3_MAX_CHANNELS],
            cpl_coords: [[0; AC3_MAX_CPL_BANDS]; AC3_MAX_CHANNELS],
            phase_flags: [0; AC3_MAX_CPL_BANDS],
            phase_flags_in_use: false,
            first_cpl_leak: false,
            num_rematrixing_bands: 0,
            rematrixing_flags: [0; 5],
            dba_mode: [0; AC3_MAX_CHANNELS],
            dba_nsegs: [0; AC3_MAX_CHANNELS],
            dba_offsets: [[0; 8]; AC3_MAX_CHANNELS],
            dba_lengths: [[0; 8]; AC3_MAX_CHANNELS],
            dba_values: [[0; 8]; AC3_MAX_CHANNELS],
            dynamic_range: [1.0, 1.0],
            eac3: false,
            frame_type: 0,
            substreamid: 0,
            snr_offset_strategy: 2,
            block_switch_syntax: true,
            dither_flag_syntax: true,
            bit_allocation_syntax: true,
            fast_gain_syntax: false,
            dba_syntax: true,
            skip_syntax: true,
            cpl_strategy_exists: [false; AC3_MAX_BLOCKS],
            channel_uses_aht: [false; AC3_MAX_CHANNELS],
            pre_mantissa: [[[0; 6]; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            spx_in_use: false,
            channel_uses_spx: [false; AC3_MAX_CHANNELS],
            first_spx_coords: [1; AC3_MAX_CHANNELS],
            spx_atten_code: [-1; AC3_MAX_CHANNELS],
            spx_dst_start_freq: 0,
            spx_src_start_freq: 0,
            spx_dst_end_freq: 0,
            num_spx_bands: 0,
            spx_band_sizes: [0; 17],
            spx_band_struct: [0; 17],
            spx_noise_blend: [[0.0; 17]; AC3_MAX_CHANNELS],
            spx_signal_blend: [[0.0; 17]; AC3_MAX_CHANNELS],
            coeffs: [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            delay: [[0.0; 256]; AC3_MAX_CHANNELS],
            lfg: Lfg::new(0),
            dyn_tab: dynamic_range_tab(),
        }
    }
}

struct Hdr {
    sr_code: i32,
    bitstream_id: i32,
    bitstream_mode: i32,
    channel_mode: i32,
    lfe_on: bool,
    sr_shift: i32,
    sample_rate: i32,
    bit_rate: i32,
    channels: i32,
    frame_size: i32,
    center_mix_level: i32,
    surround_mix_level: i32,
    crc1: u32,
    is_eac3: bool,
    frame_type: i32,
    substreamid: i32,
    num_blocks: i32,
}

fn parse_frame_header(gb: &mut GetBitContext) -> Result<Hdr, i32> {
    let sync = gb.get_bits(16);
    if sync != 0x0B77 {
        return Err(AVERROR_INVALIDDATA);
    }
    let bsid_peek = gb.show_bits_long(29) & 0x1F;
    if bsid_peek > 16 {
        return Err(AVERROR_INVALIDDATA);
    }
    if bsid_peek > 10 {
        return parse_eac3_frame_header(gb, bsid_peek as i32, sync);
    }
    let crc1 = gb.get_bits(16);
    let sr_code = gb.get_bits(2) as i32;
    if sr_code == 3 {
        return Err(AVERROR_INVALIDDATA);
    }
    let frame_size_code = gb.get_bits(6) as i32;
    if frame_size_code > 37 {
        return Err(AVERROR_INVALIDDATA);
    }
    gb.skip_bits(5); // bsid
    let bitstream_mode = gb.get_bits(3) as i32;
    let channel_mode = gb.get_bits(3) as i32;
    let mut center_mix_level = 5i32;
    let mut surround_mix_level = 6i32;
    if channel_mode == CHMODE_STEREO {
        gb.skip_bits(2); // dolby surround mode
    } else {
        if (channel_mode & 1) != 0 && channel_mode != CHMODE_MONO {
            center_mix_level = CENTER_LEVELS[gb.get_bits(2) as usize] as i32;
        }
        if (channel_mode & 4) != 0 {
            surround_mix_level = SURROUND_LEVELS[gb.get_bits(2) as usize] as i32;
        }
    }
    let lfe_on = gb.get_bits1() != 0;
    // ac3_parse_header (parser): per-service fields, timecodes, addinfo
    {
        let nserv = if channel_mode != 0 { 1 } else { 2 };
        for _ in 0..nserv {
            gb.skip_bits(5); // dialog normalization
            if gb.get_bits1() != 0 {
                gb.skip_bits(8); // compression (dynrng code)
            }
            if gb.get_bits1() != 0 {
                gb.skip_bits(8); // language code
            }
            if gb.get_bits1() != 0 {
                gb.skip_bits(7); // audio production information
            }
        }
        gb.skip_bits(2); // copyright + original bits
        if bsid_peek != 6 {
            if gb.get_bits1() != 0 {
                gb.skip_bits(14);
            }
            if gb.get_bits1() != 0 {
                gb.skip_bits(14);
            }
        } else {
            if gb.get_bits1() != 0 {
                gb.skip_bits(2 + 3 + 3 + 3 + 3);
            }
            if gb.get_bits1() != 0 {
                gb.skip_bits(2 + 2 + 10);
            }
        }
        if gb.get_bits1() != 0 {
            let mut i = gb.get_bits(6) as i32;
            loop {
                gb.skip_bits(8);
                let prev = i;
                i -= 1;
                if prev == 0 {
                    break;
                }
            }
        }
    }
    let sr_shift = (bsid_peek as i32).max(8) - 8;
    let sample_rate = SAMPLE_RATE_TAB[sr_code as usize] >> sr_shift;
    let bit_rate = (BITRATE_TAB[(frame_size_code >> 1) as usize] * 1000) >> sr_shift;
    let channels = CHANNELS_TAB[channel_mode as usize] as i32 + lfe_on as i32;
    let frame_size = FRAME_SIZE_TAB[frame_size_code as usize][sr_code as usize] as i32 * 2;
    Ok(Hdr {
        sr_code,
        bitstream_id: bsid_peek as i32,
        bitstream_mode,
        channel_mode,
        lfe_on,
        sr_shift,
        sample_rate,
        bit_rate,
        channels,
        frame_size,
        center_mix_level,
        surround_mix_level,
        crc1,
        is_eac3: false,
        frame_type: EAC3_FRAME_TYPE_AC3_CONVERT,
        substreamid: 0,
        num_blocks: 6,
    })
}

/// E-AC-3 syncframe header + eac3_parse_header bitstream-info syntax
/// (ac3_parser.c ff_ac3_parse_header E-AC-3 branch + eac3_parse_header).
/// The frame header is consumed from the current bit position (sync word
/// was already read); returns Hdr with is_eac3 set.
fn parse_eac3_frame_header(gb: &mut GetBitContext, bsid: i32, _sync: u32) -> Result<Hdr, i32> {
    let frame_type = gb.get_bits(2) as i32;
    if frame_type == _EAC3_FRAME_TYPE_RESERVED {
        return Err(AVERROR_INVALIDDATA);
    }
    let substreamid = gb.get_bits(3) as i32;
    if substreamid != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let frame_size = ((gb.get_bits(11) as i32) + 1) << 1;
    if frame_size < 7 {
        return Err(AVERROR_INVALIDDATA);
    }
    let sr_code = gb.get_bits(2) as i32;
    let mut num_blocks = 6i32;
    let (sample_rate, sr_shift) = if sr_code == 3 {
        // reduced sample rate: fscod2 follows
        let sr_code2 = gb.get_bits(2) as i32;
        if sr_code2 == 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        (SAMPLE_RATE_TAB[sr_code2 as usize] / 2, 1i32)
    } else {
        num_blocks = EAC3_BLOCKS[gb.get_bits(2) as usize];
        (SAMPLE_RATE_TAB[sr_code as usize], 0i32)
    };
    let channel_mode = gb.get_bits(3) as i32;
    let lfe_on = gb.get_bits1() != 0;
    let channels = CHANNELS_TAB[channel_mode as usize] as i32 + lfe_on as i32;
    let bit_rate = (8i64 * frame_size as i64 * sample_rate as i64
        / (num_blocks as i64 * 256)) as i32;

    // eac3_parse_header: skip bitstream id (5)
    gb.skip_bits(5);
    // volume control params
    let nserv = if channel_mode != 0 { 1 } else { 2 };
    for _ in 0..nserv {
        gb.skip_bits(5); // dialog normalization
        if gb.get_bits1() != 0 {
            gb.skip_bits(8); // heavy compression
        }
    }
    // dependent stream channel map
    if frame_type == _EAC3_FRAME_TYPE_DEPENDENT && gb.get_bits1() != 0 {
        gb.skip_bits(16);
    }
    // mixing metadata
    if gb.get_bits1() != 0 {
        if channel_mode > CHMODE_STEREO {
            gb.skip_bits(2); // preferred downmix
            if channel_mode & 1 != 0 {
                gb.skip_bits(6); // center mix levels
            }
            if channel_mode & 4 != 0 {
                gb.skip_bits(6); // surround mix levels
            }
        }
        if lfe_on && gb.get_bits1() != 0 {
            gb.skip_bits(5); // lfe mix level
        }
        if frame_type == EAC3_FRAME_TYPE_INDEPENDENT {
            for _ in 0..nserv {
                if gb.get_bits1() != 0 {
                    gb.skip_bits(6); // program scale factor
                }
            }
            if gb.get_bits1() != 0 {
                gb.skip_bits(6); // external program scale factor
            }
            match gb.get_bits(2) {
                1 => gb.skip_bits(5),
                2 => gb.skip_bits(12),
                3 => {
                    let mix_data_size = ((gb.get_bits(5) as i32) + 2) << 3;
                    gb.skip_bits_long(mix_data_size);
                }
                _ => {}
            }
            if channel_mode < CHMODE_STEREO {
                for _ in 0..nserv {
                    if gb.get_bits1() != 0 {
                        gb.skip_bits(8 + 6); // pan info
                    }
                }
            }
            if gb.get_bits1() != 0 {
                for blk in 0..num_blocks {
                    if num_blocks == 1 || gb.get_bits1() != 0 {
                        gb.skip_bits(5);
                    }
                }
            }
        }
    }
    // informational metadata
    if gb.get_bits1() != 0 {
        gb.skip_bits(3); // bitstream mode
        gb.skip_bits(2); // copyright + original
        if channel_mode == CHMODE_STEREO {
            gb.skip_bits(4); // dolby surround + headphone modes
        }
        if channel_mode >= CHMODE_2F2R {
            gb.skip_bits(2); // dolby surround ex mode
        }
        for _ in 0..nserv {
            if gb.get_bits1() != 0 {
                gb.skip_bits(8);
            }
        }
        if sr_code != 3 {
            gb.skip_bits1();
        }
    }
    // converter synchronization flag
    if frame_type == EAC3_FRAME_TYPE_INDEPENDENT && num_blocks != 6 {
        gb.skip_bits1();
    }
    // original frame size code if converted from AC-3
    if frame_type == EAC3_FRAME_TYPE_AC3_CONVERT
        && (num_blocks == 6 || gb.get_bits1() != 0) {
        gb.skip_bits(6);
    }
    // additional bitstream info
    if gb.get_bits1() != 0 {
        let addbsil = gb.get_bits(6) as i32;
        let mut i = 0i32;
        while i <= addbsil {
            if i == 0 {
                gb.skip_bits(7);
                if gb.get_bits1() != 0 {
                    gb.skip_bits(8); // complexity index type a
                    i += 1;
                }
            } else {
                gb.skip_bits(8);
            }
            i += 1;
        }
    }

    Ok(Hdr {
        sr_code,
        bitstream_id: bsid,
        bitstream_mode: 0,
        channel_mode,
        lfe_on,
        sr_shift,
        sample_rate,
        bit_rate,
        channels,
        frame_size,
        center_mix_level: 5,
        surround_mix_level: 6,
        crc1: 0,
        is_eac3: true,
        frame_type,
        substreamid,
        num_blocks,
    })
}

fn decode_exponents(
    gb: &mut GetBitContext,
    exp_strategy: i32,
    ngrps: i32,
    absexp: i32,
    dexps: &mut [i8],
    start: usize,
) -> Result<(), i32> {
    let mut dexp = [0i32; 256];
    let group_size = exp_strategy + if exp_strategy == 3 { 1 } else { 0 };
    let mut i = 0usize;
    for _grp in 0..ngrps {
        let expacc = gb.get_bits(7) as i32;
        if expacc >= 125 {
            return Err(AVERROR_INVALIDDATA);
        }
        let u = UNGROUP_3_IN_7_TAB[expacc as usize];
        dexp[i] = u[0] as i32;
        dexp[i + 1] = u[1] as i32;
        dexp[i + 2] = u[2] as i32;
        i += 3;
    }
    let mut prevexp = absexp;
    let mut j = start;
    for i in 0..(ngrps * 3) as usize {
        prevexp += dexp[i] - 2;
        if prevexp > 24 {
            return Err(AVERROR_INVALIDDATA);
        }
        match group_size {
            4 => {
                dexps[j] = prevexp as i8;
                j += 1;
                dexps[j] = prevexp as i8;
                j += 1;
                dexps[j] = prevexp as i8;
                j += 1;
                dexps[j] = prevexp as i8;
                j += 1;
            }
            2 => {
                dexps[j] = prevexp as i8;
                j += 1;
                dexps[j] = prevexp as i8;
                j += 1;
            }
            _ => {
                dexps[j] = prevexp as i8;
                j += 1;
            }
        }
    }
    Ok(())
}

fn calc_lowcomp1(a: i32, b0: i32, b1: i32, c: i32) -> i32 {
    if b0 + 256 == b1 {
        c
    } else if b0 > b1 {
        (a - 64).max(0)
    } else {
        a
    }
}

fn calc_lowcomp(a: i32, b0: i32, b1: i32, bin: i32) -> i32 {
    if bin < 7 {
        calc_lowcomp1(a, b0, b1, 384)
    } else if bin < 20 {
        calc_lowcomp1(a, b0, b1, 320)
    } else {
        (a - 128).max(0)
    }
}

fn bit_alloc_calc_psd(exp: &[i8; AC3_MAX_COEFS], start: i32, end: i32, psd: &mut [i16; AC3_MAX_COEFS], band_psd: &mut [i16; AC3_CRITICAL_BANDS]) {
    let mut bin = start;
    while bin < end {
        psd[bin as usize] = 3072 - ((exp[bin as usize] as i32) << 7) as i16;
        bin += 1;
    }
    let first_end = end.min(28);
    bin = start;
    while bin < first_end {
        band_psd[bin as usize] = psd[bin as usize];
        bin += 1;
    }
    if bin >= end {
        return;
    }
    let mut band = BIN_TO_BAND_TAB[bin as usize] as usize;
    loop {
        let mut v = psd[bin as usize] as i32;
        bin += 1;
        let band_end = (BAND_START_TAB[band + 1] as i32).min(end);
        while bin < band_end {
            let p = psd[bin as usize] as i32;
            let max = v.max(p);
            let adr = ((max - ((v + p + 1) >> 1)).min(255)) as usize;
            v = max + LOG_ADD_TAB[adr] as i32;
            bin += 1;
        }
        band_psd[band] = v as i16;
        band += 1;
        if !(end > BAND_START_TAB[band] as i32) {
            break;
        }
    }
}

fn bit_alloc_calc_mask(
    s: &BitAllocParams,
    band_psd: &[i16; AC3_CRITICAL_BANDS],
    start: i32,
    end: i32,
    fast_gain: i32,
    is_lfe: bool,
    dba_mode: i32,
    dba_nsegs: i32,
    dba_offsets: &[u8; 8],
    dba_lengths: &[u8; 8],
    dba_values: &[u8; 8],
    mask: &mut [i16; AC3_CRITICAL_BANDS],
) -> Result<(), i32> {
    let mut excite = [0i32; AC3_CRITICAL_BANDS];
    if end <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let band_start = BIN_TO_BAND_TAB[start as usize] as i32;
    let band_end = BIN_TO_BAND_TAB[(end - 1) as usize] as i32 + 1;
    let (mut fastleak, mut slowleak, mut begin);
    if band_start == 0 {
        let mut lowcomp = 0i32;
        lowcomp = calc_lowcomp1(lowcomp, band_psd[0] as i32, band_psd[1] as i32, 384);
        excite[0] = band_psd[0] as i32 - fast_gain - lowcomp;
        lowcomp = calc_lowcomp1(lowcomp, band_psd[1] as i32, band_psd[2] as i32, 384);
        excite[1] = band_psd[1] as i32 - fast_gain - lowcomp;
        begin = 7;
        fastleak = 0;
        slowleak = 0;
        for band in 2..7 {
            if !(is_lfe && band == 6) {
                lowcomp = calc_lowcomp1(lowcomp, band_psd[band as usize] as i32, band_psd[band as usize + 1] as i32, 384);
            }
            fastleak = band_psd[band as usize] as i32 - fast_gain;
            slowleak = band_psd[band as usize] as i32 - s.slow_gain;
            excite[band as usize] = fastleak - lowcomp;
            if !(is_lfe && band == 6) && band_psd[band as usize] <= band_psd[band as usize + 1] {
                begin = band + 1;
                break;
            }
        }
        let end1 = band_end.min(22);
        for band in begin..end1 {
            if !(is_lfe && band == 6) {
                lowcomp = calc_lowcomp(lowcomp, band_psd[band as usize] as i32, band_psd[band as usize + 1] as i32, band);
            }
            fastleak = (fastleak - s.fast_decay).max(band_psd[band as usize] as i32 - fast_gain);
            slowleak = (slowleak - s.slow_decay).max(band_psd[band as usize] as i32 - s.slow_gain);
            excite[band as usize] = (fastleak - lowcomp).max(slowleak);
        }
        begin = 22;
    } else {
        begin = band_start;
        fastleak = (s.cpl_fast_leak << 8) + 768;
        slowleak = (s.cpl_slow_leak << 8) + 768;
    }
    for band in begin..band_end {
        fastleak = (fastleak - s.fast_decay).max(band_psd[band as usize] as i32 - fast_gain);
        slowleak = (slowleak - s.slow_decay).max(band_psd[band as usize] as i32 - s.slow_gain);
        excite[band as usize] = fastleak.max(slowleak);
    }
    for band in band_start..band_end {
        let tmp = s.db_per_bit - band_psd[band as usize] as i32;
        if tmp > 0 {
            excite[band as usize] += tmp >> 2;
        }
        let thr = HEARING_THRESHOLD_TAB[(band >> s.sr_shift) as usize][s.sr_code as usize] as i32;
        mask[band as usize] = thr.max(excite[band as usize]) as i16;
    }
    if dba_mode == DBA_REUSE || dba_mode == DBA_NEW {
        if dba_nsegs > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut band = band_start;
        for seg in 0..dba_nsegs {
            band += dba_offsets[seg as usize] as i32;
            if band >= AC3_CRITICAL_BANDS as i32
                || dba_lengths[seg as usize] as i32 > AC3_CRITICAL_BANDS as i32 - band
            {
                return Err(AVERROR_INVALIDDATA);
            }
            let delta = if dba_values[seg as usize] >= 4 {
                (dba_values[seg as usize] as i32 - 3) * 128
            } else {
                (dba_values[seg as usize] as i32 - 4) * 128
            };
            for _ in 0..dba_lengths[seg as usize] {
                mask[band as usize] = mask[band as usize].wrapping_add(delta as i16);
                band += 1;
            }
        }
    }
    Ok(())
}

fn bit_alloc_calc_bap(
    mask: &[i16; AC3_CRITICAL_BANDS],
    psd: &[i16; AC3_MAX_COEFS],
    start: i32,
    end: i32,
    snr_offset: i32,
    floor: i32,
    bap_tab: &[u8; 64],
    bap: &mut [u8; AC3_MAX_COEFS],
) {
    if snr_offset == -960 {
        bap.iter_mut().for_each(|b| *b = 0);
        return;
    }
    let mut bin = start;
    let first_end = end.min(28);
    while bin < first_end {
        let m = ((mask[bin as usize] as i32 - snr_offset - floor).max(0) & 0x1FE0) + floor;
        let address = ((psd[bin as usize] as i32 - m) >> 5).clamp(0, 63);
        bap[bin as usize] = bap_tab[address as usize];
        bin += 1;
    }
    if bin >= end {
        return;
    }
    let mut band = BIN_TO_BAND_TAB[bin as usize] as usize;
    loop {
        let m = ((mask[band] as i32 - snr_offset - floor).max(0) & 0x1FE0) + floor;
        band += 1;
        let band_end = (BAND_START_TAB[band] as i32).min(end);
        while bin < band_end {
            let address = ((psd[bin as usize] as i32 - m) >> 5).clamp(0, 63);
            bap[bin as usize] = bap_tab[address as usize];
            bin += 1;
        }
        if !(end > band_end) {
            break;
        }
    }
}

/// decode_band_structure (plain AC-3: eac3=false, ecpl=false path).
fn decode_band_structure_eac3(
    gb: &mut GetBitContext,
    blk: i32,
    start_subband: i32,
    end_subband: i32,
    default_band_struct: &[u8],
    num_bands: &mut i32,
    band_sizes: &mut [u8],
    band_struct: &mut [u8],
    eac3: bool,
) {
    let n_subbands = end_subband - start_subband;
    if blk == 0 {
        band_struct[..default_band_struct.len()].copy_from_slice(default_band_struct);
    }
    // band_struct offset by start_subband+1 in upstream pointer terms:
    // effective index for subband s (relative) is struct[start_subband+1+s]
    let base = (start_subband + 1) as usize;
    if !eac3 || gb.get_bits1() != 0 {
        for subbnd in 0..n_subbands - 1 {
            band_struct[base + subbnd as usize] = gb.get_bits1() as u8;
        }
    }
    let mut n_bands = n_subbands;
    let mut bnd_sz = [0u8; 22];
    bnd_sz[0] = 12;
    let mut bnd = 0usize;
    for subbnd in 1..n_subbands {
        if band_struct[base + (subbnd - 1) as usize] != 0 {
            n_bands -= 1;
            bnd_sz[bnd] += 12;
        } else {
            bnd += 1;
            bnd_sz[bnd] = 12;
        }
    }
    *num_bands = n_bands;
    band_sizes[..n_bands as usize].copy_from_slice(&bnd_sz[..n_bands as usize]);
}

impl Ac3State {
    fn coupling_strategy(&mut self, gb: &mut GetBitContext, blk: i32, bit_alloc_stages: &mut [i32; AC3_MAX_CHANNELS]) -> Result<(), i32> {
        for v in bit_alloc_stages.iter_mut() {
            *v = 3;
        }
        if !self.eac3 {
            self.cpl_in_use[blk as usize] = gb.get_bits1() as i32;
        }
        if self.cpl_in_use[blk as usize] != 0 {
            if self.channel_mode < CHMODE_STEREO {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.eac3 && gb.get_bits1() != 0 {
                return Err(AVERROR_INVALIDDATA); // enhanced coupling unsupported
            }
            if self.eac3 && self.channel_mode == CHMODE_STEREO {
                self.channel_in_cpl[1] = 1;
                self.channel_in_cpl[2] = 1;
            } else {
                for ch in 1..=self.fbw_channels as usize {
                    self.channel_in_cpl[ch] = gb.get_bits1() as i32;
                }
            }
            if self.channel_mode == CHMODE_STEREO {
                self.phase_flags_in_use = gb.get_bits1() != 0;
            }
            let cpl_start_subband = gb.get_bits(4) as i32;
            let cpl_end_subband = if self.spx_in_use {
                (self.spx_src_start_freq - 37) / 12
            } else {
                gb.get_bits(4) as i32 + 3
            };
            if cpl_start_subband >= cpl_end_subband {
                return Err(AVERROR_INVALIDDATA);
            }
            self.start_freq[CPL_CH] = cpl_start_subband * 12 + 37;
            self.end_freq[CPL_CH] = cpl_end_subband * 12 + 37;
            let mut nb = 0;
            let mut sizes = [0u8; AC3_MAX_CPL_BANDS];
            let mut bstruct = self.cpl_band_struct;
            decode_band_structure_eac3(
                gb, blk, cpl_start_subband, cpl_end_subband,
                &DEFAULT_CPL_BAND_STRUCT, &mut nb, &mut sizes, &mut bstruct, self.eac3,
            );
            self.cpl_band_struct = bstruct;
            self.num_cpl_bands = nb;
            self.cpl_band_sizes = sizes;
        } else {
            for ch in 1..=self.fbw_channels as usize {
                self.channel_in_cpl[ch] = 0;
                self.first_cpl_coords[ch] = 1;
            }
            self.first_cpl_leak = self.eac3;
            self.phase_flags_in_use = false;
        }
        Ok(())
    }

    fn coupling_coordinates(&mut self, gb: &mut GetBitContext, blk: i32) -> Result<(), i32> {
        let mut cpl_coords_exist = false;
        for ch in 1..=self.fbw_channels as usize {
            if self.channel_in_cpl[ch] != 0 {
                if (self.eac3 && self.first_cpl_coords[ch] != 0) || gb.get_bits1() != 0 {
                    self.first_cpl_coords[ch] = 0;
                    cpl_coords_exist = true;
                    let master_cpl_coord = 3 * gb.get_bits(2) as i32;
                    for bnd in 0..self.num_cpl_bands as usize {
                        let cpl_coord_exp = gb.get_bits(4) as i32;
                        let cpl_coord_mant = gb.get_bits(4) as i32;
                        let mut v = if cpl_coord_exp == 15 {
                            cpl_coord_mant << 22
                        } else {
                            (cpl_coord_mant + 16) << 21
                        };
                        v >>= cpl_coord_exp + master_cpl_coord;
                        self.cpl_coords[ch][bnd] = v;
                    }
                } else if blk == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                self.first_cpl_coords[ch] = 1;
            }
        }
        if self.channel_mode == CHMODE_STEREO && cpl_coords_exist {
            for bnd in 0..self.num_cpl_bands as usize {
                self.phase_flags[bnd] = if self.phase_flags_in_use { gb.get_bits1() as i32 } else { 0 };
            }
        }
        Ok(())
    }

    fn ac3_dither_coeff(&mut self, exponent: i32) -> f32 {
        let m = (((self.lfg.get() >> 8).wrapping_mul(181)) >> 8) as i32 - 5931008;
        m as f32 * SCALE_FACTORS[exponent.clamp(0, 24) as usize]
    }

    fn calc_transform_coeffs_cpl(&mut self) {
        let mut bin = self.start_freq[CPL_CH];
        for band in 0..self.num_cpl_bands as usize {
            let band_start = bin;
            let band_end = bin + self.cpl_band_sizes[band] as i32;
            for ch in 1..=self.fbw_channels as usize {
                if self.channel_in_cpl[ch] != 0 {
                    let cpl_coord = self.cpl_coords[ch][band] as f32 * (1.0f32 / (1 << 23) as f32);
                    for b in band_start..band_end {
                        let bu = b as usize;
                        let mut coeff = self.coeffs[CPL_CH][bu];
                        if self.bap[CPL_CH][bu] == 0 {
                            if self.dither_flag[ch] == 0 {
                                coeff = 0.0;
                            } else {
                                coeff = self.ac3_dither_coeff(self.dexps[CPL_CH][bu] as i32);
                            }
                        }
                        self.coeffs[ch][bu] = coeff * cpl_coord;
                    }
                    if ch == 2 && self.phase_flags[band] != 0 {
                        for b in band_start..band_end {
                            let bu = b as usize;
                            if self.bap[CPL_CH][bu] != 0 || self.dither_flag[2] != 0 {
                                self.coeffs[2][bu] = -self.coeffs[2][bu];
                            }
                        }
                    }
                }
            }
            bin = band_end;
        }
    }

    fn decode_transform_coeffs_ch(&mut self, gb: &mut GetBitContext, ch_index: usize, m: &mut MantGroups) {
        let start_freq = self.start_freq[ch_index];
        let end_freq = self.end_freq[ch_index];
        let dither = ch_index != CPL_CH && self.dither_flag[ch_index] != 0;
        for freq in start_freq..end_freq {
            let fu = freq as usize;
            let bap = self.bap[ch_index][fu];
            let mantissa: i32 = match bap {
                0 => {
                    if dither {
                        self.coeffs[ch_index][fu] = self.ac3_dither_coeff(self.dexps[ch_index][fu] as i32);
                        continue;
                    }
                    0
                }
                1 => {
                    if m.b1 > 0 {
                        m.b1 -= 1;
                        m.b1_mant[m.b1 as usize]
                    } else {
                        let bits = gb.get_bits(5) as usize;
                        let mant = BAP1_MANTISSAS[bits];
                        m.b1_mant[1] = mant[1];
                        m.b1_mant[0] = mant[2];
                        m.b1 = 2;
                        mant[0]
                    }
                }
                2 => {
                    if m.b2 > 0 {
                        m.b2 -= 1;
                        m.b2_mant[m.b2 as usize]
                    } else {
                        let bits = gb.get_bits(7) as usize;
                        let mant = BAP2_MANTISSAS[bits];
                        m.b2_mant[1] = mant[1];
                        m.b2_mant[0] = mant[2];
                        m.b2 = 2;
                        mant[0]
                    }
                }
                3 => BAP3_MANTISSAS[gb.get_bits(3) as usize],
                4 => {
                    if m.b4 > 0 {
                        m.b4 = 0;
                        m.b4_mant
                    } else {
                        let bits = gb.get_bits(7) as usize;
                        let mant = BAP4_MANTISSAS[bits];
                        m.b4_mant = mant[1];
                        m.b4 = 1;
                        mant[0]
                    }
                }
                5 => BAP5_MANTISSAS[gb.get_bits(4) as usize],
                _ => {
                    let b = (bap as usize).min(15);
                    let qbits = QUANTIZATION_TAB[b] as i32;
                    ((gb.get_sbits(qbits) as i64) << (24 - qbits)) as i32
                }
            };
            self.coeffs[ch_index][fu] = mantissa as f32 * SCALE_FACTORS[(self.dexps[ch_index][fu] as usize).min(24)];
        }
    }

    fn decode_transform_coeffs_ch_blk(&mut self, gb: &mut GetBitContext, blk: i32, ch_index: usize, m: &mut MantGroups) {
        if !self.channel_uses_aht[ch_index] {
            self.decode_transform_coeffs_ch(gb, ch_index, m);
        } else {
            if blk == 0 {
                self.decode_transform_coeffs_aht_ch(gb, ch_index);
            }
            for bin in self.start_freq[ch_index]..self.end_freq[ch_index] {
                let bu = bin as usize;
                let exp = self.dexps[ch_index][bu].clamp(0, 24) as usize;
                self.coeffs[ch_index][bu] =
                    self.pre_mantissa[ch_index][bu][blk as usize] as f32 * SCALE_FACTORS[exp];
            }
        }
    }

    fn decode_transform_coeffs(&mut self, gb: &mut GetBitContext, blk: i32) {
        let mut m = MantGroups::default();
        let mut got_cplchan = false;
        for ch in 1..=self.channels as usize {
            self.decode_transform_coeffs_ch_blk(gb, blk, ch, &mut m);
            let end = if self.channel_in_cpl[ch] != 0 {
                if !got_cplchan {
                    self.decode_transform_coeffs_ch_blk(gb, blk, CPL_CH, &mut m);
                    self.calc_transform_coeffs_cpl();
                    got_cplchan = true;
                }
                self.end_freq[CPL_CH]
            } else {
                self.end_freq[ch]
            };
            let mut e = end;
            while e < AC3_MAX_COEFS as i32 {
                self.coeffs[ch][e as usize] = 0.0;
                e += 1;
            }
        }
        // remove_dithering
        for ch in 1..=self.fbw_channels as usize {
            if self.dither_flag[ch] == 0 && self.channel_in_cpl[ch] != 0 {
                for i in self.start_freq[CPL_CH]..self.end_freq[CPL_CH] {
                    if self.bap[CPL_CH][i as usize] == 0 {
                        self.coeffs[ch][i as usize] = 0.0;
                    }
                }
            }
        }
    }

    /// ff_eac3_decode_transform_coeffs_aht_ch: GAQ/VQ mantissas for all 6
    /// blocks of a channel, decoded in block 0 into pre_mantissa.
    fn decode_transform_coeffs_aht_ch(&mut self, gb: &mut GetBitContext, ch: usize) {
        let gaq_mode = gb.get_bits(2) as i32;
        let end_bap = if gaq_mode < 2 { 12 } else { 17 };
        let mut gaq_gain = [0i32; AC3_MAX_COEFS];
        let mut gs = 0usize;
        if gaq_mode == 1 || gaq_mode == 2 {
            for bin in self.start_freq[ch]..self.end_freq[ch] {
                let hebap = self.bap[ch][bin as usize] as i32;
                if hebap > 7 && hebap < end_bap {
                    gaq_gain[gs] = gb.get_bits1() as i32 * (1 << (gaq_mode - 1));
                    gs += 1;
                }
            }
        } else if gaq_mode == 3 {
            let mut gc = 2i32;
            for bin in self.start_freq[ch]..self.end_freq[ch] {
                let hebap = self.bap[ch][bin as usize] as i32;
                if hebap > 7 && hebap < 17 {
                    if gc == 2 {
                        let mut group_code = gb.get_bits(5) as usize;
                        if group_code > 26 {
                            group_code = 26;
                        }
                        for k in 0..3 {
                            gaq_gain[gs] = UNGROUP_3_IN_5_TAB[group_code][k] as i32;
                            gs += 1;
                        }
                        gc = 0;
                    }
                    gc += 1;
                }
            }
        }
        gs = 0;
        for bin in self.start_freq[ch]..self.end_freq[ch] {
            let bu = bin as usize;
            let hebap = self.bap[ch][bu] as i32;
            let bits = EAC3_BITS_VS_HEBAP[hebap as usize] as i32;
            if hebap == 0 {
                for blk in 0..6 {
                    self.pre_mantissa[ch][bu][blk] =
                        (self.lfg.get() & 0x7FFFFF) as i32 - 0x400000;
                }
            } else if hebap < 8 {
                let v = gb.get_bits(bits as i32) as usize;
                let row = &EAC3_MANTISSA_VQ[EAC3_VQ_OFFSETS[hebap as usize] + v];
                for blk in 0..6 {
                    self.pre_mantissa[ch][bu][blk] = row[blk] as i32 * 256;
                }
            } else {
                let log_gain = if gaq_mode != 0 && hebap < end_bap {
                    let g = gaq_gain[gs];
                    gs += 1;
                    g
                } else {
                    0
                };
                let gbits = bits - log_gain;
                for blk in 0..6 {
                    let mut mant = gb.get_sbits(gbits) as i32;
                    if log_gain != 0 && mant == -(1 << (gbits - 1)) {
                        let mbits = bits - (2 - log_gain);
                        mant = gb.get_sbits(mbits) as i32;
                        mant = ((mant as u32) << (23 - (mbits - 1))) as i32;
                        let b = if mant >= 0 {
                            1 << (23 - log_gain)
                        } else {
                            EAC3_GAQ_REMAP_2_4_B[(hebap - 8) as usize][(log_gain - 1) as usize] as i32 * 256
                        };
                        let a = EAC3_GAQ_REMAP_2_4_A[(hebap - 8) as usize][(log_gain - 1) as usize] as i64;
                        mant += ((a * mant as i64) >> 15) as i32 + b;
                    } else {
                        mant *= 1 << (24 - bits);
                        if log_gain == 0 {
                            let r = EAC3_GAQ_REMAP_1[(hebap - 8) as usize] as i64;
                            mant += ((r * mant as i64) >> 15) as i32;
                        }
                    }
                    self.pre_mantissa[ch][bu][blk] = mant;
                }
            }
            idct6(&mut self.pre_mantissa[ch][bu]);
        }
    }

    fn spx_strategy(&mut self, gb: &mut GetBitContext, blk: i32) -> Result<(), i32> {
        if self.channel_mode == CHMODE_MONO {
            self.channel_uses_spx[1] = true;
        } else {
            let mut uses = gb.get_bits(self.fbw_channels) as u32;
            for ch in (1..=self.fbw_channels as usize).rev() {
                self.channel_uses_spx[ch] = uses & 1 != 0;
                uses >>= 1;
            }
        }
        let dst_start_raw = gb.get_bits(2) as i32;
        let mut start_subband = gb.get_bits(3) as i32 + 2;
        if start_subband > 7 {
            start_subband += start_subband - 7;
        }
        let mut end_subband = gb.get_bits(3) as i32 + 5;
        if end_subband > 7 {
            end_subband += end_subband - 7;
        }
        let dst_start_freq = dst_start_raw * 12 + 25;
        let src_start_freq = start_subband * 12 + 25;
        let dst_end_freq = end_subband * 12 + 25;
        if start_subband >= end_subband || dst_start_freq >= src_start_freq {
            return Err(AVERROR_INVALIDDATA);
        }
        self.spx_dst_start_freq = dst_start_freq;
        self.spx_src_start_freq = src_start_freq;
        self.spx_dst_end_freq = dst_end_freq;
        let mut nb = 0;
        let mut sizes = [0u8; 17];
        let mut bstruct = self.spx_band_struct;
        decode_band_structure_eac3(
            gb, blk, start_subband, end_subband,
            &EAC3_DEFAULT_SPX_BAND_STRUCT, &mut nb, &mut sizes, &mut bstruct, true,
        );
        self.spx_band_struct = bstruct;
        self.num_spx_bands = nb;
        self.spx_band_sizes = sizes;
        Ok(())
    }

    fn spx_coordinates(&mut self, gb: &mut GetBitContext) {
        for ch in 1..=self.fbw_channels as usize {
            if self.channel_uses_spx[ch] {
                if self.first_spx_coords[ch] != 0 || gb.get_bits1() != 0 {
                    self.first_spx_coords[ch] = 0;
                    let spx_blend = gb.get_bits(5) as f32 * (1.0f32 / 32.0f32);
                    let master_spx_coord = gb.get_bits(2) as i32 * 3;
                    let mut bin = self.spx_src_start_freq;
                    for bnd in 0..self.num_spx_bands as usize {
                        let bandsize = self.spx_band_sizes[bnd] as i32;
                        let mut nratio = ((bin + (bandsize >> 1)) as f32
                            / self.spx_dst_end_freq.max(1) as f32)
                            - spx_blend;
                        nratio = nratio.clamp(0.0f32, 1.0f32);
                        let nblend = (3.0f32 * nratio).sqrt();
                        let sblend = (1.0f32 - nratio).sqrt();
                        bin += bandsize;
                        let spx_coord_exp = gb.get_bits(4) as i32;
                        let mut spx_coord_mant = gb.get_bits(2) as i32;
                        if spx_coord_exp == 15 {
                            spx_coord_mant <<= 1;
                        } else {
                            spx_coord_mant += 4;
                        }
                        spx_coord_mant <<= 25 - spx_coord_exp - master_spx_coord;
                        let spx_coord =
                            spx_coord_mant as f32 * (1.0f32 / (1 << 23) as f32);
                        self.spx_noise_blend[ch][bnd] = nblend * spx_coord;
                        self.spx_signal_blend[ch][bnd] = sblend * spx_coord;
                    }
                }
            } else {
                self.first_spx_coords[ch] = 1;
            }
        }
    }

    /// ff_eac3_apply_spectral_extension on self.coeffs.
    fn eac3_apply_spectral_extension(&mut self) {
        const SPX_MAX_BANDS: usize = 17;
        let mut copy_sizes = [0u8; SPX_MAX_BANDS + 1];
        let mut num_copy_sections = 0usize;
        let mut bin = self.spx_dst_start_freq;
        let mut wrap = [false; SPX_MAX_BANDS];
        wrap[0] = true;
        for bnd in 0..self.num_spx_bands as usize {
            let bandsize = self.spx_band_sizes[bnd] as i32;
            if bin + bandsize > self.spx_src_start_freq {
                copy_sizes[num_copy_sections] = (bin - self.spx_dst_start_freq) as u8;
                num_copy_sections += 1;
                bin = self.spx_dst_start_freq;
                wrap[bnd] = true;
            }
            let mut i = 0i32;
            while i < bandsize {
                if bin == self.spx_src_start_freq {
                    copy_sizes[num_copy_sections] = (bin - self.spx_dst_start_freq) as u8;
                    num_copy_sections += 1;
                    bin = self.spx_dst_start_freq;
                }
                let copysize = (bandsize - i).min(self.spx_src_start_freq - bin);
                bin += copysize;
                i += copysize;
                if copysize <= 0 { break; }
            }
        }
        copy_sizes[num_copy_sections] = (bin - self.spx_dst_start_freq) as u8;
        num_copy_sections += 1;

        for ch in 1..=self.fbw_channels as usize {
            if !self.channel_uses_spx[ch] {
                continue;
            }
            let mut bin = self.spx_src_start_freq;
            for i in 0..num_copy_sections {
                let n = copy_sizes[i] as usize;
                let src_start = self.spx_dst_start_freq as usize;
                self.coeffs[ch].copy_within(src_start..src_start + n, bin as usize);
                bin += n as i32;
            }
            let mut rms_energy = [0f32; SPX_MAX_BANDS];
            let mut bin = self.spx_src_start_freq;
            for bnd in 0..self.num_spx_bands as usize {
                let bandsize = self.spx_band_sizes[bnd] as i32;
                let mut accum = 0f32;
                for _ in 0..bandsize {
                    let c = self.coeffs[ch][bin as usize];
                    accum += c * c;
                    bin += 1;
                }
                rms_energy[bnd] = (accum / bandsize.max(1) as f32).sqrt();
            }
            if self.spx_atten_code[ch] >= 0 {
                let atten = EAC3_SPX_ATTEN_TAB[self.spx_atten_code[ch] as usize];
                let mut bin = self.spx_src_start_freq - 2;
                for bnd in 0..self.num_spx_bands as usize {
                    if wrap[bnd] {
                        let b = bin as usize;
                        self.coeffs[ch][b] *= atten[0];
                        self.coeffs[ch][b + 1] *= atten[1];
                        self.coeffs[ch][b + 2] *= atten[2];
                        self.coeffs[ch][b + 3] *= atten[1];
                        self.coeffs[ch][b + 4] *= atten[0];
                    }
                    bin += self.spx_band_sizes[bnd] as i32;
                }
            }
            let mut bin = self.spx_src_start_freq;
            for bnd in 0..self.num_spx_bands as usize {
                let nscale =
                    self.spx_noise_blend[ch][bnd] * rms_energy[bnd] * (1.0f32 / i32::MIN as f32);
                let sscale = self.spx_signal_blend[ch][bnd];
                for _ in 0..self.spx_band_sizes[bnd] {
                    let noise = nscale * self.lfg.get() as i32 as f32;
                    self.coeffs[ch][bin as usize] *= sscale;
                    self.coeffs[ch][bin as usize] += noise;
                    bin += 1;
                }
            }
        }
    }

    fn do_rematrixing(&mut self) {
        let end = self.end_freq[1].min(self.end_freq[2]);
        for bnd in 0..self.num_rematrixing_bands as usize {
            if self.rematrixing_flags[bnd] != 0 {
                let bndend = end.min(REMATRIX_BAND_TAB[bnd + 1] as i32);
                for i in REMATRIX_BAND_TAB[bnd] as i32..bndend {
                    let iu = i as usize;
                    let tmp0 = self.coeffs[1][iu];
                    self.coeffs[1][iu] += self.coeffs[2][iu];
                    self.coeffs[2][iu] = tmp0 - self.coeffs[2][iu];
                }
            }
        }
    }
}

#[derive(Default)]
struct MantGroups {
    b1_mant: [i32; 2],
    b2_mant: [i32; 2],
    b4_mant: i32,
    b1: i32,
    b2: i32,
    b4: i32,
}

fn idct6(p: &mut [i32; 6]) {
    const COEFF_0: i64 = 10273905;
    const COEFF_1: i64 = 11863283;
    const COEFF_2: i64 = 3070444;
    let odd1 = p[1] - p[3] - p[5];
    let even2 = ((p[2] as i64 * COEFF_0) >> 23) as i32;
    let tmp4 = ((p[4] as i64 * COEFF_1) >> 23) as i32;
    let odd0 = (((p[1] + p[5]) as i64 * COEFF_2) >> 23) as i32;
    let even0 = p[0] + (tmp4 >> 1);
    let even1 = p[0] - tmp4;
    let tmp = even0;
    let even0 = tmp + even2;
    let even2 = tmp - even2;
    let tmp = odd0;
    let odd0 = tmp + p[1] + p[3];
    let odd2 = tmp + p[5] - p[3];
    p[0] = even0 + odd0;
    p[1] = even1 + odd1;
    p[2] = even2 + odd2;
    p[3] = even2 - odd2;
    p[4] = even1 - odd1;
    p[5] = even0 - odd0;
}

pub const SCALE_FACTORS: [f32; 25] = [
    1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.001953125,
    0.0009765625, 0.00048828125, 0.000244140625, 0.0001220703125, 6.103515625e-5, 3.0517578125e-5,
    1.52587890625e-5, 7.62939453125e-6, 3.814697265625e-6, 1.9073486328125e-6, 9.5367431640625e-7,
    4.76837158203125e-7, 2.384185791015625e-7, 1.1920928955078125e-7, 5.960464477539063e-8,
];

/// Naive folded IMDCT (half-length, FFmpeg tx convention): 256 coeffs ->
/// 256 folded samples tmp[j] = -y[128+j], where y is the full IMDCT
/// y[t] = sum_k X[k] cos((2pi/512)(t+0.5+128)(k+0.5)).
/// Verified against oracle: literal vector_fmul_window + this folding
/// reproduces oracle decode to float precision (rel RMS 1e-4).
fn imdct_256(coeffs: &[f32; 256]) -> [f32; 256] {
    let mut out = [0f32; 256];
    for (j, o) in out.iter_mut().enumerate() {
        let t = (j + 128) as f64;
        let mut acc = 0f64;
        for (k, &x) in coeffs.iter().enumerate() {
            if x != 0.0 {
                let ang = (2.0 * core::f64::consts::PI / 512.0)
                    * (t + 0.5 + 128.0)
                    * (k as f64 + 0.5);
                acc -= x as f64 * ang.cos();
            }
        }
        *o = acc as f32;
    }
    out
}

/// Naive folded short IMDCT: 128 coeffs -> 256 folded samples
/// tmp[j] = -y[64+j], y[t] = sum_k X[k] cos((2pi/256)(t+0.5+64)(k+0.5)).
fn imdct_128(coeffs: &[f32; 128]) -> [f32; 256] {
    let mut out = [0f32; 256];
    for (j, o) in out.iter_mut().enumerate() {
        let t = (j + 64) as f64;
        let mut acc = 0f64;
        for (k, &x) in coeffs.iter().enumerate() {
            if x != 0.0 {
                let ang = (2.0 * core::f64::consts::PI / 256.0)
                    * (t + 0.5 + 64.0)
                    * (k as f64 + 0.5);
                acc -= x as f64 * ang.cos();
            }
        }
        *o = acc as f32;
    }
    out
}

/// Literal port of float_dsp vector_fmul_window with len=128:
/// dst[0..256] from src0=delay(128), src1=tmp(128 used), win(256).
fn vector_fmul_window_128(dst: &mut [f32; 256], src0: &[f32; 128], src1: &[f32], win: &[f32; 256]) {
    for k in 0..128usize {
        let j = 127 - k;
        let s0 = src0[k];
        let s1 = src1[j];
        let wi = win[k];
        let wj = win[255 - k];
        dst[k] = s0 * wj - s1 * wi;
        dst[255 - k] = s0 * wi + s1 * wj;
    }
}


impl Ac3State {
    fn do_imdct(&mut self, channels: usize, out: &mut [[f32; 256]; AC3_MAX_CHANNELS], window: &[f32; 256]) {
        for ch in 1..=channels {
            let ci = ch - 1;
            if self.block_switch[ch] != 0 {
                // short transform: even coeffs -> first half, odd -> delay
                let mut even = [0f32; 128];
                let mut odd = [0f32; 128];
                for i in 0..128 {
                    even[i] = self.coeffs[ch][2 * i];
                    odd[i] = self.coeffs[ch][2 * i + 1];
                }
                let tmp = imdct_128(&even);
                let mut dst = [0f32; 256];
                let delay128: [f32; 128] = self.delay[ci][..128].try_into().unwrap();
                vector_fmul_window_128(&mut dst, &delay128, &tmp, window);
                out[ci] = dst;
                self.delay[ci] = imdct_128(&odd);
            } else {
                let tmp = imdct_256(&self.coeffs[ch]);
                let mut dst = [0f32; 256];
                let delay128: [f32; 128] = self.delay[ci][..128].try_into().unwrap();
                vector_fmul_window_128(&mut dst, &delay128, &tmp, window);
                out[ci] = dst;
                self.delay[ci][..128].copy_from_slice(&tmp[128..256]);
            }
        }
    }

    fn bit_alloc_stages_dbg(&self) -> [i32; 0] { [0; 0] }
    fn decode_audio_block(&mut self, gb: &mut GetBitContext, blk: i32, out_block: &mut [[f32; 256]; AC3_MAX_CHANNELS], window: &[f32; 256]) -> Result<(), i32> {
        let fbw = self.fbw_channels as usize;
        let lfe_ch = self.lfe_ch as usize;
        let mut bit_alloc_stages = [0i32; AC3_MAX_CHANNELS];
        let mut different_transforms = false;
        if self.block_switch_syntax {
            for ch in 1..=fbw {
                self.block_switch[ch] = gb.get_bits1() as i32;
                if ch > 1 && self.block_switch[ch] != self.block_switch[1] {
                    different_transforms = true;
                }
            }
        }
        if self.dither_flag_syntax {
            for ch in 1..=fbw {
                self.dither_flag[ch] = gb.get_bits1() as i32;
            }
        }
        // dynamic range
        {
            let mut i = if self.channel_mode == 0 { 1 } else { 0 };
            loop {
                if gb.get_bits1() != 0 {
                    let range_bits = gb.get_bits(8) as usize;
                    let range = self.dyn_tab[range_bits & 0xFF];
                    if range_bits <= 127 {
                        self.dynamic_range[i as usize] = range;
                    } else {
                        self.dynamic_range[i as usize] = range;
                    }
                } else if blk == 0 {
                    self.dynamic_range[i as usize] = 1.0;
                }
                if i == 0 {
                    break;
                }
                i -= 1;
            }
        }
        // spectral extension strategy
        if self.eac3 && (blk == 0 || gb.get_bits1() != 0) {
            self.spx_in_use = gb.get_bits1() != 0;
            if self.spx_in_use {
                self.spx_strategy(gb, blk)?;
            }
        }
        if !self.eac3 || !self.spx_in_use {
            self.spx_in_use = false;
            for ch in 1..=fbw {
                self.channel_uses_spx[ch] = false;
                self.first_spx_coords[ch] = 1;
            }
        }
        if self.spx_in_use {
            self.spx_coordinates(gb);
        }
        // coupling strategy
        let do_coupling = if self.eac3 {
            self.cpl_strategy_exists[blk as usize]
        } else {
            gb.get_bits1() != 0
        };
        if do_coupling {
            self.coupling_strategy(gb, blk, &mut bit_alloc_stages)?;
        } else if !self.eac3 {
            if blk == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.cpl_in_use[blk as usize] = self.cpl_in_use[blk as usize - 1];
        }
        let cpl_in_use = self.cpl_in_use[blk as usize] != 0;
        if cpl_in_use {
            self.coupling_coordinates(gb, blk)?;
        }
        // stereo rematrixing
        if self.channel_mode == CHMODE_STEREO {
            if (self.eac3 && blk == 0) || gb.get_bits1() != 0 {
                self.num_rematrixing_bands = 4;
                if cpl_in_use && self.start_freq[CPL_CH] <= 61 {
                    self.num_rematrixing_bands -= 1 + (self.start_freq[CPL_CH] == 37) as i32;
                } else if self.spx_in_use && self.spx_src_start_freq <= 61 {
                    self.num_rematrixing_bands -= 1;
                }
                if self.num_rematrixing_bands < 0 {
                    self.num_rematrixing_bands = 0;
                }
                for bnd in 0..self.num_rematrixing_bands as usize {
                    self.rematrixing_flags[bnd] = gb.get_bits1() as i32;
                }
            } else if blk == 0 {
                self.num_rematrixing_bands = 0;
            }
        }
        // exponent strategies
        let ch_start = if cpl_in_use { 0 } else { 1 }; // upstream: !cpl_in_use
        for ch in ch_start..=self.channels as usize {
            if !self.eac3 {
                let nbits = if ch == lfe_ch { 1 } else { 2 };
                self.exp_strategy[blk as usize][ch] = gb.get_bits(nbits) as i32;
            }
            if self.exp_strategy[blk as usize][ch] != EXP_REUSE {
                bit_alloc_stages[ch] = 3;
            }
        }
        // channel bandwidths
        for ch in 1..=fbw {
            self.start_freq[ch] = 0;
            if self.exp_strategy[blk as usize][ch] != EXP_REUSE {
                let prev = self.end_freq[ch];
                if self.channel_in_cpl[ch] != 0 {
                    self.end_freq[ch] = self.start_freq[CPL_CH];
                } else if self.channel_uses_spx[ch] {
                    self.end_freq[ch] = self.spx_src_start_freq;
                } else {
                    let bandwidth_code = gb.get_bits(6) as i32;
                    if bandwidth_code > 60 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.end_freq[ch] = bandwidth_code * 3 + 73;
                }
                let group_size = 3 << (self.exp_strategy[blk as usize][ch] - 1);
                self.num_exp_groups[ch] = (self.end_freq[ch] + group_size - 4) / group_size;
                if blk > 0 && self.end_freq[ch] != prev {
                    bit_alloc_stages = [3; AC3_MAX_CHANNELS];
                }
            }
        }
        if cpl_in_use && self.exp_strategy[blk as usize][CPL_CH] != EXP_REUSE {
            self.num_exp_groups[CPL_CH] =
                (self.end_freq[CPL_CH] - self.start_freq[CPL_CH]) / (3 << (self.exp_strategy[blk as usize][CPL_CH] - 1));
        }
        // exponents
        for ch in ch_start..=self.channels as usize {
            if self.exp_strategy[blk as usize][ch] != EXP_REUSE {
                let shift = if ch == 0 { 1 } else { 0 };
                let a0 = (gb.get_bits(4) as i32) << shift;
                self.dexps[ch][0] = a0 as i8;
                let start = (self.start_freq[ch] + if ch == 0 { 0 } else { 1 }) as usize;
                let mut dexps = self.dexps[ch];
                decode_exponents(gb, self.exp_strategy[blk as usize][ch], self.num_exp_groups[ch], a0, &mut dexps, start)?;
                self.dexps[ch] = dexps;
                if ch != CPL_CH && ch != lfe_ch {
                    gb.skip_bits(2); // gainrng
                }
            }
        }
        // bit allocation params
        if self.bit_allocation_syntax && gb.get_bits1() != 0 {
            self.bit_alloc.slow_decay = (SLOW_DECAY_TAB[gb.get_bits(2) as usize] as i32) >> self.bit_alloc.sr_shift;
            self.bit_alloc.fast_decay = (FAST_DECAY_TAB[gb.get_bits(2) as usize] as i32) >> self.bit_alloc.sr_shift;
            self.bit_alloc.slow_gain = SLOW_GAIN_TAB[gb.get_bits(2) as usize] as i32;
            self.bit_alloc.db_per_bit = DB_PER_BIT_TAB[gb.get_bits(2) as usize] as i32;
            self.bit_alloc.floor = FLOOR_TAB[gb.get_bits(3) as usize] as i32;
            for ch in ch_start..=self.channels as usize {
                bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
            }
        } else if !self.eac3 && blk == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // snr offsets (+ fast gains for plain AC-3)
        if !self.eac3 || blk == 0 {
            let mut snr_present = false;
            if self.snr_offset_strategy != 0 && gb.get_bits1() != 0 {
                snr_present = true;
                let mut snr = 0i32;
                let csnr = ((gb.get_bits(6) as i32) - 15) << 4;
                for ch in ch_start..=self.channels as usize {
                    if ch == ch_start || self.snr_offset_strategy == 2 {
                        snr = (csnr + gb.get_bits(4) as i32) << 2;
                    }
                    if blk > 0 && self.snr_offset[ch] != snr {
                        bit_alloc_stages[ch] = bit_alloc_stages[ch].max(1);
                    }
                    self.snr_offset[ch] = snr;
                    if !self.eac3 {
                        let prev = self.fast_gain[ch];
                        self.fast_gain[ch] = FAST_GAIN_TAB[gb.get_bits(3) as usize] as i32;
                        if blk > 0 && prev != self.fast_gain[ch] {
                            bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
                        }
                    }
                }
            } else if !self.eac3 && blk == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let _ = snr_present;
        }
        // fast gain (E-AC-3 only)
        if self.fast_gain_syntax && gb.get_bits1() != 0 {
            for ch in ch_start..=self.channels as usize {
                let prev = self.fast_gain[ch];
                self.fast_gain[ch] = FAST_GAIN_TAB[gb.get_bits(3) as usize] as i32;
                if blk > 0 && prev != self.fast_gain[ch] {
                    bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
                }
            }
        } else if self.eac3 && blk == 0 {
            for ch in ch_start..=self.channels as usize {
                self.fast_gain[ch] = FAST_GAIN_TAB[4] as i32;
            }
        }
        // E-AC-3 to AC-3 converter SNR offset
        if self.frame_type == EAC3_FRAME_TYPE_INDEPENDENT && gb.get_bits1() != 0 {
            gb.skip_bits(10);
        }
        // coupling leak
        if cpl_in_use {
            if self.first_cpl_leak || gb.get_bits1() != 0 {
                let fl = gb.get_bits(3) as i32;
                let sl = gb.get_bits(3) as i32;
                if blk > 0 && (fl != self.bit_alloc.cpl_fast_leak || sl != self.bit_alloc.cpl_slow_leak) {
                    bit_alloc_stages[CPL_CH] = bit_alloc_stages[CPL_CH].max(2);
                }
                self.bit_alloc.cpl_fast_leak = fl;
                self.bit_alloc.cpl_slow_leak = sl;
            } else if !self.eac3 && blk == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.first_cpl_leak = false;
        }
        // delta bit allocation
        if self.dba_syntax && gb.get_bits1() != 0 {
            for ch in ch_start..=fbw {
                self.dba_mode[ch] = gb.get_bits(2) as i32;
                if self.dba_mode[ch] == DBA_RESERVED {
                    return Err(AVERROR_INVALIDDATA);
                }
                bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
            }
            for ch in ch_start..=fbw {
                if self.dba_mode[ch] == DBA_NEW {
                    self.dba_nsegs[ch] = gb.get_bits(3) as i32 + 1;
                    for seg in 0..self.dba_nsegs[ch] as usize {
                        self.dba_offsets[ch][seg] = gb.get_bits(5) as u8;
                        self.dba_lengths[ch][seg] = gb.get_bits(4) as u8;
                        self.dba_values[ch][seg] = gb.get_bits(3) as u8;
                    }
                    bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
                }
            }
        } else if blk == 0 {
            for ch in 0..=self.channels as usize {
                self.dba_mode[ch] = DBA_NONE;
            }
        }
        // bit allocation compute
        for ch in ch_start..=self.channels as usize {
            if bit_alloc_stages[ch] > 2 {
                let mut psd = self.psd[ch];
                let mut bpsd = self.band_psd[ch];
                bit_alloc_calc_psd(&self.dexps[ch], self.start_freq[ch], self.end_freq[ch], &mut psd, &mut bpsd);
                self.psd[ch] = psd;
                self.band_psd[ch] = bpsd;
            }
            if bit_alloc_stages[ch] > 1 {
                let mut mask = self.mask[ch];
                bit_alloc_calc_mask(
                    &self.bit_alloc, &self.band_psd[ch], self.start_freq[ch], self.end_freq[ch],
                    self.fast_gain[ch], ch == lfe_ch && self.lfe_on,
                    self.dba_mode[ch], self.dba_nsegs[ch],
                    &self.dba_offsets[ch], &self.dba_lengths[ch], &self.dba_values[ch], &mut mask,
                )?;
                self.mask[ch] = mask;
            }
            if bit_alloc_stages[ch] > 0 {
                let mut bap = self.bap[ch];
                let bap_tab: &[u8; 64] = if self.channel_uses_aht[ch] {
                    &EAC3_HEBAP_TAB
                } else {
                    &BAP_TAB
                };
                bit_alloc_calc_bap(
                    &self.mask[ch], &self.psd[ch], self.start_freq[ch], self.end_freq[ch],
                    self.snr_offset[ch], self.bit_alloc.floor, bap_tab, &mut bap,
                );
                self.bap[ch] = bap;
            }
        }
        // skip dummy data
        if self.skip_syntax && gb.get_bits1() != 0 {
            let skipl = gb.get_bits(9) as i32;
            gb.skip_bits_long(8 * skipl);
        }
        self.decode_transform_coeffs(gb, blk);
        if self.channel_mode == CHMODE_STEREO {
            self.do_rematrixing();
        }
        if self.spx_in_use {
            self.eac3_apply_spectral_extension();
        }
        // dynamic-range scaling (gain applied into coeffs in place of transform_coeffs copy)
        for ch in 1..=self.channels as usize {
            let audio_channel = if self.channel_mode == CHMODE_DUALMONO && ch <= 2 { 2 - ch } else { 0 };
            let gain = self.dynamic_range[audio_channel.min(1)] * (1.0f32 / 4194304.0f32);
            for c in self.coeffs[ch].iter_mut() {
                *c *= gain;
            }
        }
        let _ = different_transforms;
        self.do_imdct(self.channels as usize, out_block, window);
        Ok(())
    }

    /// ff_eac3_parse_header (eac3dec.c): syntax flags, strategy data and
    /// per-frame data read after the syncframe header (dependent frames
    /// with substreamid!=0 were already rejected in
    /// parse_eac3_frame_header, matching s->substreamid check).
    fn eac3_parse_frame_syntax(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let fbw = self.fbw_channels as usize;
        let (ac3_exponent_strategy, parse_aht_info) = if self.num_blocks == 6 {
            (gb.get_bits1() != 0, gb.get_bits1() != 0)
        } else {
            (true, false)
        };
        self.snr_offset_strategy = gb.get_bits(2) as i32;
        let parse_transient_proc_info = gb.get_bits1() != 0;
        self.block_switch_syntax = gb.get_bits1() != 0;
        if !self.block_switch_syntax {
            self.block_switch = [0; AC3_MAX_CHANNELS];
        }
        self.dither_flag_syntax = gb.get_bits1() != 0;
        if !self.dither_flag_syntax {
            for ch in 1..=fbw {
                self.dither_flag[ch] = 1;
            }
        }
        self.dither_flag[CPL_CH] = 0;
        self.dither_flag[self.lfe_ch as usize] = 0;
        self.bit_allocation_syntax = gb.get_bits1() != 0;
        if !self.bit_allocation_syntax {
            self.bit_alloc.slow_decay = SLOW_DECAY_TAB[2] as i32;
            self.bit_alloc.fast_decay = FAST_DECAY_TAB[1] as i32;
            self.bit_alloc.slow_gain = SLOW_GAIN_TAB[1] as i32;
            self.bit_alloc.db_per_bit = DB_PER_BIT_TAB[2] as i32;
            self.bit_alloc.floor = FLOOR_TAB[7] as i32;
        }
        self.fast_gain_syntax = gb.get_bits1() != 0;
        self.dba_syntax = gb.get_bits1() != 0;
        self.skip_syntax = gb.get_bits1() != 0;
        let parse_spx_atten_data = gb.get_bits1() != 0;

        // coupling strategy occurrence and use per block
        let mut num_cpl_blocks = 0i32;
        if self.channel_mode > 1 {
            for blk in 0..self.num_blocks as usize {
                self.cpl_strategy_exists[blk] = blk == 0 || gb.get_bits1() != 0;
                if self.cpl_strategy_exists[blk] {
                    self.cpl_in_use[blk] = gb.get_bits1() as i32;
                } else {
                    self.cpl_in_use[blk] = self.cpl_in_use[blk - 1];
                }
                num_cpl_blocks += self.cpl_in_use[blk];
            }
        } else {
            self.cpl_in_use = [0; AC3_MAX_BLOCKS];
        }

        // exponent strategy data
        if ac3_exponent_strategy {
            for blk in 0..self.num_blocks as usize {
                let ch_start = if self.cpl_in_use[blk] != 0 { 0 } else { 1 };
                for ch in ch_start..=fbw {
                    self.exp_strategy[blk][ch] = gb.get_bits(2) as i32;
                }
            }
        } else {
            let ch_start = if self.channel_mode > 1 && num_cpl_blocks > 0 { 0 } else { 1 };
            for ch in ch_start..=fbw {
                let frmchexpstr = gb.get_bits(5) as usize;
                for blk in 0..6usize {
                    self.exp_strategy[blk][ch] = EAC3_FRM_EXPSTR[frmchexpstr][blk] as i32;
                }
            }
        }
        if self.lfe_on {
            for blk in 0..self.num_blocks as usize {
                self.exp_strategy[blk][self.lfe_ch as usize] = gb.get_bits1() as i32;
            }
        }
        if self.frame_type == EAC3_FRAME_TYPE_INDEPENDENT
            && (self.num_blocks == 6 || gb.get_bits1() != 0) {
            gb.skip_bits(5 * self.fbw_channels); // converter channel exp strategy
        }

        // which channels use AHT
        if parse_aht_info {
            self.channel_uses_aht[CPL_CH] = false;
            let ch_start = if num_cpl_blocks != 6 { 0 } else { 1 };
            for ch in ch_start..=self.channels as usize {
                let mut use_aht = true;
                for blk in 1..6usize {
                    if self.exp_strategy[blk][ch] != EXP_REUSE
                        || (ch == CPL_CH && self.cpl_strategy_exists[blk]) {
                        use_aht = false;
                        break;
                    }
                }
                self.channel_uses_aht[ch] = use_aht && gb.get_bits1() != 0;
            }
        } else {
            self.channel_uses_aht = [false; AC3_MAX_CHANNELS];
        }

        // per-frame SNR offset
        if self.snr_offset_strategy == 0 {
            let csnr = ((gb.get_bits(6) as i32) - 15) << 4;
            let snr = (csnr + gb.get_bits(4) as i32) << 2;
            for ch in 0..=self.channels as usize {
                self.snr_offset[ch] = snr;
            }
        }

        // transient pre-noise processing data (ignored, skipped)
        if parse_transient_proc_info {
            for _ch in 1..=fbw {
                if gb.get_bits1() != 0 {
                    gb.skip_bits(10 + 8);
                }
            }
        }

        // spectral extension attenuation data
        for ch in 1..=fbw {
            if parse_spx_atten_data && gb.get_bits1() != 0 {
                self.spx_atten_code[ch] = gb.get_bits(5) as i32;
            } else {
                self.spx_atten_code[ch] = -1;
            }
        }

        // block start information (skipped)
        if self.num_blocks > 1 && gb.get_bits1() != 0 {
            let block_start_bits = (self.num_blocks - 1)
                * (4 + av_log2((self.frame_size - 2).max(0) as u32));
            gb.skip_bits_long(block_start_bits);
        }

        for ch in 1..=fbw {
            self.first_spx_coords[ch] = 1;
            self.first_cpl_coords[ch] = 1;
        }
        self.first_cpl_leak = true;
        Ok(())
    }

    fn apply_header(&mut self, h: &Hdr, gb: &mut GetBitContext) -> Result<(), i32> {
        self.bit_alloc.sr_code = h.sr_code;
        self.bit_alloc.sr_shift = h.sr_shift;
        self.bitstream_id = h.bitstream_id;
        self.bitstream_mode = h.bitstream_mode;
        self.channel_mode = h.channel_mode;
        self.lfe_on = h.lfe_on;
        self.sample_rate = h.sample_rate;
        self.bit_rate = h.bit_rate;
        self.channels = h.channels;
        self.fbw_channels = h.channels - h.lfe_on as i32;
        self.lfe_ch = self.fbw_channels + 1;
        self.frame_size = h.frame_size;
        self.num_blocks = if h.is_eac3 { h.num_blocks } else { 6 };
        self.eac3 = h.is_eac3;
        self.frame_type = if h.is_eac3 { h.frame_type } else { EAC3_FRAME_TYPE_AC3_CONVERT };
        self.substreamid = h.substreamid;
        if h.is_eac3 {
            // parse_frame_header leaves strategy fields to ff_eac3_parse_header
        } else {
            self.snr_offset_strategy = 2;
            self.block_switch_syntax = true;
            self.dither_flag_syntax = true;
            self.bit_allocation_syntax = true;
            self.fast_gain_syntax = false;
            self.dba_syntax = true;
            self.skip_syntax = true;
            self.channel_uses_aht = [false; AC3_MAX_CHANNELS];
        }
        self.center_mix_level = h.center_mix_level;
        self.surround_mix_level = h.surround_mix_level;
        if self.lfe_on {
            let lc = self.lfe_ch as usize;
            self.start_freq[lc] = 0;
            self.end_freq[lc] = 7;
            self.num_exp_groups[lc] = 2;
            self.channel_in_cpl[lc] = 0;
        }
        self.first_cpl_leak = false;
        if h.is_eac3 {
            self.eac3_parse_frame_syntax(gb)?;
        }
        Ok(())
    }
}

pub struct Ac3Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    state: Ac3State,
    window: [f32; 256],
    leftover: Vec<u8>,
    is_eac3: bool,
}

impl Default for Ac3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac3Decoder {
    #[must_use]
    pub fn new_eac3() -> Self {
        let mut d = Self::new();
        d.is_eac3 = true;
        d
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            state: Ac3State::new(),
            window: kbd_window(),
            leftover: Vec::new(),
            is_eac3: false,
        }
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<AVFrame>, i32> {
        let mut buf: Vec<u8> = Vec::with_capacity(self.leftover.len() + data.len());
        buf.extend_from_slice(&self.leftover);
        buf.extend_from_slice(data);
        self.leftover.clear();
        let mut frames = Vec::new();
        loop {
            let sync = match find_syncword(&buf) {
                Some(s) => s,
                None => {
                    self.leftover = buf;
                    return Ok(frames);
                }
            };
            if sync > 0 {
                buf.drain(..sync);
            }
            if buf.len() >= 2 && buf[0] == 0x77 && buf[1] == 0x0B {
                for pair in buf.chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
            }
            if buf.len() < 7 {
                self.leftover = buf;
                return Ok(frames);
            }
            let mut gb = GetBitContext::init_get_bits(&buf);
            let hdr = parse_frame_header(&mut gb)?;
            if hdr.frame_size as usize > buf.len() {
                self.leftover = buf;
                return Ok(frames);
            }
            self.state.apply_header(&hdr, &mut gb)?;
            let s = &mut self.state;
            let channels = s.channels as usize;
            let nsamples = (s.num_blocks * 256) as usize;
            let mut out_all: Vec<Vec<f32>> = vec![vec![0f32; nsamples]; channels];
            for blk in 0..s.num_blocks {
                let mut block_out = [[0f32; 256]; AC3_MAX_CHANNELS];
                s.decode_audio_block(&mut gb, blk, &mut block_out, &self.window)?;
                for ch in 0..channels {
                    out_all[ch][blk as usize * 256..blk as usize * 256 + 256]
                        .copy_from_slice(&block_out[ch]);
                }
            }
            let map = DEC_CHANNEL_MAP[s.channel_mode as usize][s.lfe_on as usize];
            let mut frame = AVFrame::new();
            frame.format = AV_SAMPLE_FMT_FLTP;
            frame.channels = s.channels;
            frame.sample_rate = s.sample_rate;
            frame.nb_samples = nsamples as i32;
            frame.width = nsamples as i32;
            frame.height = nsamples as i32;
            frame.time_base = AVRational::new(1, s.sample_rate.max(1));
            let mut mask = CHANNEL_LAYOUT_TAB[s.channel_mode as usize];
            if s.lfe_on {
                mask |= 0x8;
            }
            frame.channel_layout = mask;
            for ch in 0..channels {
                let plane_idx = map[ch];
                let plane_idx = if plane_idx < 0 { ch } else { plane_idx as usize };
                let bytes: Vec<u8> = out_all[ch].iter().flat_map(|v| v.to_le_bytes()).collect();
                frame.linesize[plane_idx] = bytes.len() as i32;
                frame.buf[plane_idx] = Some(AVBuffer::from_bytes(&bytes));
            }
            frames.push(frame);
            let consumed = hdr.frame_size as usize;
            if consumed >= buf.len() {
                self.leftover.clear();
                return Ok(frames);
            }
            buf.drain(..consumed);
        }
    }
}

fn find_syncword(buf: &[u8]) -> Option<usize> {
    // ff_ac3_find_syncword (also accepts swapped 0x770B)
    let mut i = 1usize;
    while i + 1 < buf.len() {
        if buf[i] == 0x77 || buf[i] == 0x0B {
            if (buf[i] ^ buf[i - 1]) == (0x77 ^ 0x0B) {
                return Some(i - 1);
            } else if (buf[i] ^ buf[i + 1]) == (0x77 ^ 0x0B) {
                return Some(i);
            }
        }
        i += 2;
    }
    None
}

impl Decoder for Ac3Decoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let frames = self.decode_packet(pkt.data())?;
                for f in frames {
                    self.queue.push_back(f);
                }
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
        self.state = Ac3State::new();
    }

    fn codec_id(&self) -> i32 {
        if self.is_eac3 {
            AV_CODEC_ID_EAC3
        } else {
            AV_CODEC_ID_AC3
        }
    }

    fn name(&self) -> &'static str {
        if self.is_eac3 { "eac3" } else { "ac3" }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfg_deterministic() {
        let mut a = Lfg::new(0);
        let mut b = Lfg::new(0);
        for _ in 0..10 {
            assert_eq!(a.get(), b.get());
        }
    }

    #[test]
    fn header_reject_garbage() {
        let mut gb = GetBitContext::init_get_bits(&[0u8; 32]);
        assert!(parse_frame_header(&mut gb).is_err());
    }
}
