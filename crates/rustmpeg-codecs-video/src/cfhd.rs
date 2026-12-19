//! CineForm HD decoder - literal port of `libavcodec/cfhd.c`,
//! `libavcodec/cfhddata.c` and `libavcodec/cfhddsp.c` (release/9.1).
//!
//! The tag-driven bitstream parser, the RL-VLC coefficient decoder and the
//! 2D inverse wavelet output stage are reproduced. Only the scalar C DSP
//! paths are implemented (the test oracle runs with `-cpuflags 0`).
//!
//! Documented limits:
//! - `transform_type == 2` (3D wavelet, used by some CineForm 3D streams)
//!   parses its coefficients but the output stage returns
//!   `AVERROR_PATCHWELCOME`; the 2D (`transform_type == 0`) path used by the
//!   FATE samples is complete.
//! - `process_bayer` keeps the C arithmetic but uses a tight plane stride;
//!   no Bayer sample was available to verify it.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_CFHD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

// Pixel formats used by the codec (AVPixelFormat enum values).
const AV_PIX_FMT_NONE: i32 = -1;
const AV_PIX_FMT_YUV422P10LE: i32 = 64;
const AV_PIX_FMT_GBRP12LE: i32 = 135;
const AV_PIX_FMT_BAYER_RGGB16LE: i32 = 145;
const AV_PIX_FMT_GBRAP12LE: i32 = 161;

const ALPHA_COMPAND_DC_OFFSET: i32 = 256;
const ALPHA_COMPAND_GAIN: i32 = 9400;

const VLC_BITS: i32 = 9;
const SUBBAND_COUNT: usize = 10;
const SUBBAND_COUNT_3D: usize = 17;
const DWT_LEVELS: usize = 3;
const DWT_LEVELS_3D: usize = 6;

// ------------------------------------------------------------------- tables

const TABLE_9_VLC: [(u16, u8, u8); 74] = [
    (1, 0, 1), (1, 1, 2), (1, 2, 4), (1, 3, 5), (1, 6, 7), (1, 15, 11), (1, 26, 14),
    (1, 27, 14), (1, 23, 13), (1, 36, 16), (1, 40, 17), (1, 41, 17), (1, 32, 15), (1, 48, 19),
    (1, 49, 19), (1, 51, 20), (1, 52, 20), (1, 50, 19), (1, 42, 17), (1, 37, 16), (1, 33, 15),
    (1, 24, 13), (1, 13, 10), (1, 10, 9), (1, 8, 8), (1, 5, 6), (80, 0, 8), (1, 16, 11),
    (1, 19, 12), (1, 20, 12), (1, 14, 10), (120, 0, 9), (320, 0, 8), (1, 11, 9), (1, 28, 14),
    (1, 29, 14), (1, 25, 13), (1, 21, 12), (1, 17, 11), (1, 34, 15), (1, 45, 18), (1, 46, 18),
    (1, 47, 18), (1, 57, 23), (1, 58, 23), (1, 59, 23), (1, 62, 24), (1, 63, 24), (1, 56, 22),
    (1, 60, 23), (1, 61, 24), (1, 64, 25), (0, 64, 26), (1, 64, 26), (1, 53, 20), (1, 54, 20),
    (1, 55, 20), (1, 38, 16), (1, 30, 14), (1, 31, 14), (1, 43, 17), (1, 44, 17), (1, 39, 16),
    (1, 35, 15), (1, 22, 12), (1, 18, 11), (32, 0, 6), (12, 0, 5), (1, 4, 5), (160, 0, 6),
    (1, 7, 7), (1, 9, 8), (100, 0, 9), (1, 12, 9),
];

const TABLE_18_VLC: [(u16, u8, u8); 264] = [
    (1, 0, 1), (1, 1, 2), (1, 4, 6), (1, 14, 10), (1, 23, 12), (1, 41, 15), (1, 54, 17),
    (1, 69, 19), (1, 77, 20), (1, 85, 21), (1, 108, 24), (1, 237, 25), (1, 238, 25),
    (1, 101, 23), (1, 172, 25), (1, 173, 25), (1, 170, 25), (1, 171, 25), (1, 227, 25),
    (1, 162, 25), (1, 156, 25), (1, 157, 25), (1, 243, 25), (1, 134, 25), (1, 135, 25),
    (1, 136, 25), (1, 128, 25), (1, 129, 25), (1, 247, 25), (1, 127, 25), (1, 178, 25),
    (1, 179, 25), (1, 214, 25), (1, 118, 25), (1, 204, 25), (1, 205, 25), (1, 198, 25),
    (1, 199, 25), (1, 245, 25), (1, 246, 25), (1, 242, 25), (1, 244, 25), (1, 230, 25),
    (1, 119, 25), (1, 193, 25), (1, 194, 25), (1, 186, 25), (1, 187, 25), (1, 211, 25),
    (1, 190, 25), (1, 163, 25), (1, 164, 25), (1, 220, 25), (1, 221, 25), (1, 216, 25),
    (1, 217, 25), (1, 212, 25), (1, 213, 25), (1, 206, 25), (1, 208, 25), (1, 209, 25),
    (1, 210, 25), (1, 122, 25), (1, 248, 25), (1, 235, 25), (1, 148, 25), (1, 253, 25),
    (1, 254, 25), (1, 123, 25), (1, 124, 25), (1, 215, 25), (1, 117, 25), (1, 234, 25),
    (1, 236, 25), (1, 142, 25), (1, 143, 25), (1, 153, 25), (1, 154, 25), (1, 176, 25),
    (1, 177, 25), (1, 174, 25), (1, 175, 25), (1, 184, 25), (1, 185, 25), (1, 240, 25),
    (1, 241, 25), (1, 239, 25), (1, 141, 25), (1, 139, 25), (1, 140, 25), (1, 125, 25),
    (1, 126, 25), (1, 130, 25), (1, 131, 25), (1, 228, 25), (1, 229, 25), (1, 232, 25),
    (1, 233, 25), (1, 132, 25), (1, 133, 25), (1, 137, 25), (1, 138, 25), (1, 255, 25),
    (1, 116, 26), (0, 255, 26), (1, 249, 25), (1, 250, 25), (1, 251, 25), (1, 252, 25),
    (1, 120, 25), (1, 121, 25), (1, 222, 25), (1, 224, 25), (1, 218, 25), (1, 219, 25),
    (1, 200, 25), (1, 201, 25), (1, 191, 25), (1, 192, 25), (1, 149, 25), (1, 150, 25),
    (1, 151, 25), (1, 152, 25), (1, 146, 25), (1, 147, 25), (1, 144, 25), (1, 145, 25),
    (1, 165, 25), (1, 166, 25), (1, 167, 25), (1, 168, 25), (1, 158, 25), (1, 159, 25),
    (1, 223, 25), (1, 169, 25), (1, 207, 25), (1, 197, 25), (1, 202, 25), (1, 203, 25),
    (1, 188, 25), (1, 189, 25), (1, 225, 25), (1, 226, 25), (1, 195, 25), (1, 196, 25),
    (1, 182, 25), (1, 183, 25), (1, 231, 25), (1, 155, 25), (1, 160, 25), (1, 161, 25),
    (1, 48, 16), (1, 36, 14), (1, 30, 13), (1, 19, 11), (1, 11, 9), (32, 0, 9), (1, 15, 10),
    (1, 24, 12), (1, 42, 15), (1, 62, 18), (1, 70, 19), (1, 94, 22), (1, 180, 25),
    (1, 181, 25), (1, 109, 24), (1, 102, 23), (1, 86, 21), (1, 78, 20), (1, 55, 17),
    (1, 49, 16), (1, 37, 14), (1, 31, 13), (1, 25, 12), (1, 43, 15), (1, 63, 18), (1, 71, 19),
    (1, 79, 20), (1, 87, 21), (1, 88, 21), (1, 56, 17), (1, 50, 16), (1, 38, 14), (180, 0, 13),
    (1, 6, 7), (1, 3, 5), (1, 12, 9), (1, 20, 11), (100, 0, 11), (60, 0, 10), (20, 0, 8),
    (12, 0, 7), (1, 9, 8), (1, 16, 10), (1, 32, 13), (1, 44, 15), (1, 64, 18), (1, 72, 19),
    (1, 80, 20), (1, 95, 22), (1, 96, 22), (1, 110, 24), (1, 111, 24), (1, 103, 23),
    (1, 104, 23), (1, 105, 23), (1, 57, 17), (1, 65, 18), (1, 73, 19), (1, 81, 20),
    (1, 89, 21), (1, 97, 22), (1, 98, 22), (1, 58, 17), (1, 39, 14), (1, 26, 12), (1, 21, 11),
    (1, 13, 9), (1, 7, 7), (1, 5, 6), (1, 10, 8), (1, 33, 13), (1, 51, 16), (1, 66, 18),
    (1, 74, 19), (1, 82, 20), (1, 90, 21), (1, 91, 21), (1, 59, 17), (1, 45, 15), (1, 52, 16),
    (1, 67, 18), (1, 75, 19), (1, 83, 20), (1, 112, 24), (1, 113, 24), (1, 106, 23),
    (1, 99, 22), (1, 92, 21), (1, 68, 18), (1, 76, 19), (1, 84, 20), (1, 107, 23),
    (1, 114, 24), (1, 115, 24), (1, 100, 22), (1, 93, 21), (1, 46, 15), (1, 27, 12),
    (1, 34, 13), (320, 0, 13), (1, 28, 12), (1, 17, 10), (1, 22, 11), (1, 40, 14), (1, 53, 16),
    (1, 60, 17), (1, 61, 17), (1, 47, 15), (1, 35, 13), (1, 29, 12), (1, 18, 10), (1, 8, 7),
    (1, 2, 3),
];


#[derive(Clone, Copy, Default)]
struct RlTmp {
    level: i16,
    run: u16,
    len8: i8,
}

struct RlTables {
    vlc9: VlcTable,
    tmp9: Vec<RlTmp>,
    vlc18: VlcTable,
    tmp18: Vec<RlTmp>,
}

fn cfhd_init_vlc(table_vlc: &[(u16, u8, u8)], out_size: usize) -> Result<(VlcTable, Vec<RlTmp>), i32> {
    // Similar to dv.c, generate signed VLC tables.
    let mut tmp: Vec<RlTmp> = Vec::with_capacity(table_vlc.len() * 2);
    for &(run, level, len) in table_vlc {
        tmp.push(RlTmp { len8: len as i8, run, level: level as i16 });
        if level != 0 && run != 0 {
            let last = tmp.len() - 1;
            tmp[last].len8 += 1;
            tmp.push(RlTmp { len8: (len + 1) as i8, run, level: -(level as i16) });
        }
    }
    let lens: Vec<i8> = tmp.iter().map(|e| e.len8).collect();
    let vlc = rustmpeg_bitstream::vlc::ff_vlc_init_from_lengths_flags(
        VLC_BITS,
        lens.len(),
        &lens,
        1,
        None,
        0,
        0,
        0,
    )?;
    if vlc.table_size() as usize != out_size {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok((vlc, tmp))
}

impl RlTables {
    fn new() -> Result<Self, i32> {
        let (vlc18, tmp18) = cfhd_init_vlc(&TABLE_18_VLC, 4572)?;
        let (vlc9, tmp9) = cfhd_init_vlc(&TABLE_9_VLC, 2088)?;
        Ok(Self { vlc9, tmp9, vlc18, tmp18 })
    }
}

// --------------------------------------------------------------------- DSP

#[allow(clippy::too_many_arguments)]
fn cfhd_filter(
    output: &mut [i16],
    out_off: usize,
    out_stride: usize,
    low: &[i16],
    low_stride: usize,
    high: &[i16],
    high_stride: usize,
    len: usize,
    clip: i32,
) {
    if len < 2 {
        return;
    }
    let get = |buf: &[i16], idx: usize| -> i32 { buf.get(idx).copied().unwrap_or(0) as i32 };
    let put = |out: &mut [i16], idx: usize, v: i32| {
        if idx < out.len() {
            out[idx] = v as i16;
        }
    };
    let clipv = |v: i32| -> i32 {
        if clip > 0 {
            v.clamp(0, (1 << clip) - 1)
        } else {
            v
        }
    };

    let mut tmp = (11 * get(low, 0) - 4 * get(low, low_stride) + get(low, 2 * low_stride) + 4) >> 3;
    let v = (tmp + get(high, 0)) >> 1;
    put(output, out_off, clipv(v));

    tmp = (5 * get(low, 0) + 4 * get(low, low_stride) - get(low, 2 * low_stride) + 4) >> 3;
    let v = (tmp - get(high, 0)) >> 1;
    put(output, out_off + out_stride, clipv(v));

    let mut i = 1usize;
    while i < len - 1 {
        tmp = (get(low, (i - 1) * low_stride) - get(low, (i + 1) * low_stride) + 4) >> 3;
        let v = (tmp + get(low, i * low_stride) + get(high, i * high_stride)) >> 1;
        put(output, out_off + (2 * i) * out_stride, clipv(v));

        tmp = (get(low, (i + 1) * low_stride) - get(low, (i - 1) * low_stride) + 4) >> 3;
        let v = (tmp + get(low, i * low_stride) - get(high, i * high_stride)) >> 1;
        put(output, out_off + (2 * i + 1) * out_stride, clipv(v));
        i += 1;
    }

    tmp = (5 * get(low, i * low_stride) + 4 * get(low, (i - 1) * low_stride) - get(low, (i - 2) * low_stride) + 4) >> 3;
    let v = (tmp + get(high, i * high_stride)) >> 1;
    put(output, out_off + (2 * i) * out_stride, clipv(v));

    tmp = (11 * get(low, i * low_stride) - 4 * get(low, (i - 1) * low_stride) + get(low, (i - 2) * low_stride) + 4) >> 3;
    let v = (tmp - get(high, i * high_stride)) >> 1;
    put(output, out_off + (2 * i + 1) * out_stride, clipv(v));
}

#[allow(clippy::too_many_arguments)]
fn vert_filter(
    output: &mut [i16],
    out_off: usize,
    out_stride: usize,
    low: &[i16],
    low_stride: usize,
    high: &[i16],
    high_stride: usize,
    width: usize,
    height: usize,
) {
    for i in 0..width {
        cfhd_filter(output, out_off + i, out_stride, &low[i..], low_stride, &high[i..], high_stride, height, 0);
    }
}

#[allow(clippy::too_many_arguments)]
fn horiz_filter(
    output: &mut [i16],
    out_off: usize,
    out_stride: usize,
    low: &[i16],
    low_stride: usize,
    high: &[i16],
    high_stride: usize,
    width: usize,
    height: usize,
) {
    for i in 0..height {
        cfhd_filter(
            output,
            out_off + i * out_stride * 2,
            1,
            &low[i * low_stride..],
            1,
            &high[i * high_stride..],
            1,
            width,
            0,
        );
    }
}

// Only used by the 3D (transform type 2) output stage, which this port
// does not implement (see the module documentation).
#[allow(dead_code)]
fn horiz_filter_clip(output: &mut [i16], low: &[i16], high: &[i16], width: usize, clip: i32) {
    cfhd_filter(output, 0, 1, low, 1, high, 1, width, clip);
}

#[allow(dead_code)]
fn horiz_filter_clip_bayer(output: &mut [i16], low: &[i16], high: &[i16], width: usize, clip: i32) {
    cfhd_filter(output, 0, 2, low, 1, high, 1, width, clip);
}

// ------------------------------------------------------------------ structs

#[derive(Clone, Copy, Default)]
struct SubBand {
    stride: usize,
    a_width: usize,
    width: usize,
    a_height: usize,
    height: usize,
    read_ok: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufSel {
    Idwt,
    Tmp,
}

struct Plane {
    width: usize,
    height: usize,
    stride: usize,
    idwt_buf: Vec<i16>,
    idwt_tmp: Vec<i16>,
    idwt_size: usize,
    subband: [usize; SUBBAND_COUNT_3D],
    l_h: [usize; 10],
    band: [[SubBand; 4]; DWT_LEVELS_3D],
}

impl Default for Plane {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            stride: 0,
            idwt_buf: Vec::new(),
            idwt_tmp: Vec::new(),
            idwt_size: 0,
            subband: [0; SUBBAND_COUNT_3D],
            l_h: [0; 10],
            band: [[SubBand::default(); 4]; DWT_LEVELS_3D],
        }
    }
}

impl Plane {
    fn read_span(&self, sel: BufSel, off: usize, need: usize) -> Vec<i16> {
        let src = match sel {
            BufSel::Idwt => &self.idwt_buf,
            BufSel::Tmp => &self.idwt_tmp,
        };
        if off >= src.len() {
            return Vec::new();
        }
        let end = off.saturating_add(need).min(src.len());
        src[off..end].to_vec()
    }

    fn write_span(&mut self, sel: BufSel) -> &mut [i16] {
        match sel {
            BufSel::Idwt => &mut self.idwt_buf,
            BufSel::Tmp => &mut self.idwt_tmp,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dsp_vert(
        &mut self,
        dst: BufSel,
        dst_off: usize,
        dst_stride: usize,
        low: BufSel,
        low_off: usize,
        low_stride: usize,
        high: BufSel,
        high_off: usize,
        high_stride: usize,
        width: usize,
        height: usize,
    ) {
        let low_v = self.read_span(low, low_off, (height.saturating_sub(1)) * low_stride + width);
        let high_v = self.read_span(high, high_off, (height.saturating_sub(1)) * high_stride + width);
        let out = self.write_span(dst);
        vert_filter(out, dst_off, dst_stride, &low_v, low_stride, &high_v, high_stride, width, height);
    }

    #[allow(clippy::too_many_arguments)]
    fn dsp_horiz(
        &mut self,
        dst: BufSel,
        dst_off: usize,
        dst_stride: usize,
        low: BufSel,
        low_off: usize,
        low_stride: usize,
        high: BufSel,
        high_off: usize,
        high_stride: usize,
        width: usize,
        height: usize,
    ) {
        let low_v = self.read_span(low, low_off, (height.saturating_sub(1)) * low_stride + width);
        let high_v = self.read_span(high, high_off, (height.saturating_sub(1)) * high_stride + width);
        let out = self.write_span(dst);
        horiz_filter(out, dst_off, dst_stride, &low_v, low_stride, &high_v, high_stride, width, height);
    }
}

#[derive(Clone, Copy, Default)]
struct Peak {
    level: i32,
    offset: i32,
    base_pos: usize,
    base_valid: bool,
}

struct OutFrame {
    pix_fmt: i32,
    width: usize,
    height: usize,
    planes: Vec<Vec<i16>>,
    strides: Vec<usize>,
    heights: Vec<usize>,
}

struct CfhdState {
    rl: RlTables,
    lut: [[i32; 256]; 2],
    planes: usize,
    frame_type: i32,
    frame_index: i32,
    sample_type: i32,
    transform_type: i32,
    coded_width: i32,
    coded_height: i32,
    cropped_height: i32,
    coded_format: i32,
    progressive: bool,
    a_width: i32,
    a_height: i32,
    a_format: i32,
    a_transform_type: i32,
    bpc: i32,
    channel_cnt: i32,
    subband_cnt: i32,
    band_encoding: i32,
    channel_num: i32,
    lowpass_precision: u8,
    quantisation: i32,
    codebook: i32,
    difference_coding: i32,
    subband_num: i32,
    level: i32,
    subband_num_actual: i32,
    prescale_table: [u8; 8],
    plane: [Plane; 4],
    peak: Peak,
    out: Option<OutFrame>,
    got_buffer: bool,
    av_width: i32,
    av_height: i32,
}

impl CfhdState {
    fn new() -> Result<Self, i32> {
        let mut lut = [[0i32; 256]; 2];
        for i in 0..64 {
            let mut val = i as i32;
            if val >= 40 {
                if val >= 54 {
                    val -= 54;
                    val <<= 2;
                    val += 54;
                }
                val -= 40;
                val <<= 2;
                val += 40;
            }
            lut[0][i] = val;
        }
        for i in 0..256 {
            let ii = i as i64;
            lut[1][i] = i as i32 + ((768 * ii * ii * ii) / (256 * 256 * 256)) as i32;
        }
        Ok(Self {
            rl: RlTables::new()?,
            lut,
            planes: 3,
            frame_type: 0,
            frame_index: 0,
            sample_type: 0,
            transform_type: -1,
            coded_width: 0,
            coded_height: 0,
            cropped_height: 0,
            coded_format: AV_PIX_FMT_YUV422P10LE,
            progressive: false,
            a_width: 0,
            a_height: 0,
            a_format: 0,
            a_transform_type: i32::MIN,
            bpc: 10,
            channel_cnt: 3,
            subband_cnt: SUBBAND_COUNT as i32,
            band_encoding: 0,
            channel_num: 0,
            lowpass_precision: 16,
            quantisation: 1,
            codebook: 0,
            difference_coding: 0,
            subband_num: 0,
            level: 0,
            subband_num_actual: 0,
            prescale_table: [0; 8],
            plane: Default::default(),
            peak: Peak::default(),
            out: None,
            got_buffer: false,
            av_width: 0,
            av_height: 0,
        })
    }

    fn init_plane_defaults(&mut self) {
        self.subband_num = 0;
        self.level = 0;
        self.subband_num_actual = 0;
    }

    fn init_peak_table_defaults(&mut self) {
        self.peak.level = 0;
        self.peak.offset = 0;
        self.peak.base_valid = false;
    }

    fn init_frame_defaults(&mut self) {
        self.coded_width = 0;
        self.coded_height = 0;
        self.coded_format = AV_PIX_FMT_YUV422P10LE;
        self.cropped_height = 0;
        self.bpc = 10;
        self.channel_cnt = 3;
        self.subband_cnt = SUBBAND_COUNT as i32;
        self.channel_num = 0;
        self.lowpass_precision = 16;
        self.quantisation = 1;
        self.codebook = 0;
        self.difference_coding = 0;
        self.frame_type = 0;
        self.sample_type = 0;
        if self.transform_type != 2 {
            self.transform_type = -1;
        }
        self.init_plane_defaults();
        self.init_peak_table_defaults();
        self.out = None;
        self.got_buffer = false;
    }

    fn dequant_and_decompand(&self, level: i32, quantisation: i32, codebook: i32) -> i32 {
        if codebook == 0 || codebook == 1 {
            let l = self.lut[codebook as usize][(level.unsigned_abs() as usize).min(255)] as i64;
            let sign = if level > 0 { 1 } else { -1 };
            (l * sign * quantisation as i64) as i32
        } else {
            level.wrapping_mul(quantisation)
        }
    }
}

fn difference_coding(band: &mut [i16], width: usize, height: usize) {
    for i in 0..height {
        let row = i * width;
        for j in 1..width {
            if row + j < band.len() && row + j - 1 < band.len() {
                band[row + j] = band[row + j].wrapping_add(band[row + j - 1]);
            }
        }
    }
}

fn peak_table(band: &mut [i16], peak: &mut Peak, data: &[u8], length: usize) {
    for i in 0..length.min(band.len()) {
        if (band[i] as i32).unsigned_abs() as i32 > peak.level {
            if peak.base_valid && peak.base_pos + 1 < data.len() {
                band[i] = i16::from_le_bytes([data[peak.base_pos], data[peak.base_pos + 1]]);
                peak.base_pos += 2;
            }
        }
    }
}

fn process_alpha(alpha: &mut [i16], width: usize) {
    for v in alpha.iter_mut().take(width) {
        let mut channel = *v as i32;
        channel -= ALPHA_COMPAND_DC_OFFSET;
        channel <<= 3;
        channel = channel.wrapping_mul(ALPHA_COMPAND_GAIN);
        channel >>= 16;
        channel = channel.clamp(0, 4095);
        *v = channel as i16;
    }
}

fn process_bayer(plane: &mut [i16], width: usize, height: usize, bpc: i32) {
    let mid = 1i32 << (bpc - 1);
    let factor = 1i32 << (16 - bpc);
    let mut y = 0usize;
    while y < height / 2 {
        let mut x = 0usize;
        while x < width {
            let r = plane.get(y * 2 * width + x).copied().unwrap_or(0) as i32;
            let g1 = plane.get(y * 2 * width + x + 1).copied().unwrap_or(0) as i32;
            let g2 = plane.get((y * 2 + 1) * width + x).copied().unwrap_or(0) as i32;
            let b = plane.get((y * 2 + 1) * width + x + 1).copied().unwrap_or(0) as i32;
            let gd = b - mid;
            let rr = ((g1 - mid) * 2 + r).clamp(0, 65535).wrapping_mul(factor).clamp(0, 65535);
            let gg1 = (r + gd).clamp(0, 65535).wrapping_mul(factor).clamp(0, 65535);
            let gg2 = (r - gd).clamp(0, 65535).wrapping_mul(factor).clamp(0, 65535);
            let bb = ((g2 - mid) * 2 + r).clamp(0, 65535).wrapping_mul(factor).clamp(0, 65535);
            if y * 2 * width + x < plane.len() {
                plane[y * 2 * width + x] = rr as i16;
            }
            if y * 2 * width + x + 1 < plane.len() {
                plane[y * 2 * width + x + 1] = gg1 as i16;
            }
            if (y * 2 + 1) * width + x < plane.len() {
                plane[(y * 2 + 1) * width + x] = gg2 as i16;
            }
            if (y * 2 + 1) * width + x + 1 < plane.len() {
                plane[(y * 2 + 1) * width + x + 1] = bb as i16;
            }
            x += 2;
        }
        y += 1;
    }
}

fn interlaced_vertical_filter(output: &mut [i16], out_off: usize, out_stride: usize, low: &[i16], high: &[i16], width: usize) {
    for i in 0..width {
        let l = low.get(i).copied().unwrap_or(0) as i32;
        let h = high.get(i).copied().unwrap_or(0) as i32;
        let even = (l - h) / 2;
        let odd = (l + h) / 2;
        if out_off + i < output.len() {
            output[out_off + i] = even.clamp(0, 1023) as i16;
        }
        if out_off + i + out_stride < output.len() {
            output[out_off + i + out_stride] = odd.clamp(0, 1023) as i16;
        }
    }
}

#[allow(dead_code)]
fn inverse_temporal_filter(low: &mut [i16], high: &mut [i16], width: usize) {
    for i in 0..width {
        let l = low.get(i).copied().unwrap_or(0) as i32;
        let h = high.get(i).copied().unwrap_or(0) as i32;
        let even = (l - h) / 2;
        let odd = (l + h) / 2;
        if i < low.len() {
            low[i] = even as i16;
        }
        if i < high.len() {
            high[i] = odd as i16;
        }
    }
}

// -------------------------------------------------------------- byte reader

#[derive(Clone)]
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn tell(&self) -> usize {
        self.pos
    }
    fn get_u8(&mut self) -> u32 {
        if self.pos < self.data.len() {
            let v = self.data[self.pos] as u32;
            self.pos += 1;
            v
        } else {
            0
        }
    }
    fn get_be16(&mut self) -> u32 {
        (self.get_u8() << 8) | self.get_u8()
    }
    #[allow(dead_code)]
    fn get_le16(&mut self) -> u32 {
        let a = self.get_u8();
        let b = self.get_u8();
        a | (b << 8)
    }
    fn get_be32(&mut self) -> u32 {
        (self.get_be16() << 16) | self.get_be16()
    }
    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.data.len());
    }
    fn seek_cur(&mut self, n: i64) {
        let np = self.pos as i64 + n;
        self.pos = np.clamp(0, self.data.len() as i64) as usize;
    }
}

// ---------------------------------------------------------------- constants

const SAMPLE_FLAGS: i32 = 68;
const FRAME_TYPE: i32 = 19;
const IMAGE_WIDTH: i32 = 20;
const IMAGE_HEIGHT: i32 = 21;
const CHANNEL_COUNT: i32 = 12;
const SUBBAND_COUNT_TAG: i32 = 14;
const CHANNEL_NUMBER: i32 = 62;
const SUBBAND_NUMBER: i32 = 48;
const SUBBAND_BAND: i32 = 51;
const LOWPASS_PRECISION: i32 = 35;
const QUANTIZATION: i32 = 53;
const PRESCALE_TABLE: i32 = 83;
const BAND_ENCODING: i32 = 52;
const LOWPASS_WIDTH: i32 = 27;
const LOWPASS_HEIGHT: i32 = 28;
const SAMPLE_TYPE: i32 = 1;
const TRANSFORM_TYPE: i32 = 10;
const FRAME_INDEX: i32 = 23;
const SAMPLE_INDEX_TABLE: i32 = 2;
const HIGHPASS_WIDTH: i32 = 41;
const HIGHPASS_HEIGHT: i32 = 42;
const BAND_WIDTH: i32 = 49;
const BAND_HEIGHT: i32 = 50;
const INPUT_FORMAT: i32 = 71;
const BAND_CODING_FLAGS: i32 = 72;
const PRECISION: i32 = 70;
const ENCODED_FORMAT: i32 = 84;
const DISPLAY_HEIGHT: i32 = 85;
const PEAK_OFFSET_LOW: i32 = 75;
const PEAK_OFFSET_HIGH: i32 = 76;
const PEAK_LEVEL: i32 = 74;
const BITSTREAM_MARKER: i32 = 4;
const BAND_HEADER: i32 = 55;
const BAND_SECOND_PASS: i32 = 82;
const VERSION_MAJOR: i32 = 5;
const VERSION_MINOR: i32 = 6;
const VERSION_REVISION: i32 = 7;
const VERSION_EDIT: i32 = 8;
const VERSION: i32 = 79;

const COEFFICIENT_SEGMENT: u32 = 0x0f0f;

// ---------------------------------------------------------------- decoder

/// CineForm HD decoder.
#[derive(Debug)]
pub struct CfhdDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    st: CfhdState,
}

impl std::fmt::Debug for CfhdState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CfhdState").field("coded", &(self.a_width, self.a_height)).finish()
    }
}

impl Default for CfhdDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CfhdDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            st: CfhdState::new().expect("cfhd static VLC tables"),
        }
    }
}

impl CfhdState {
    fn alloc_buffers(&mut self) -> Result<(), i32> {
        let st = self;
        st.av_width = st.coded_width;
        st.av_height = st.coded_height;
        let format = st.coded_format;
        let (cx, cy) = match format {
            AV_PIX_FMT_YUV422P10LE => (1usize, 0usize),
            _ => (0, 0),
        };
        let bayer = format == AV_PIX_FMT_BAYER_RGGB16LE;
        let mut planes = match format {
            AV_PIX_FMT_YUV422P10LE => 3usize,
            AV_PIX_FMT_GBRP12LE => 3,
            AV_PIX_FMT_GBRAP12LE => 4,
            AV_PIX_FMT_BAYER_RGGB16LE => 4,
            _ => 3,
        };
        if bayer {
            planes = 4;
        }
        let _ = planes;
        let nplanes = st.plane.len();
        for i in 0..nplanes {
            let w = if i != 0 || bayer { (st.coded_width as usize) >> cx } else { st.coded_width as usize };
            let mut h = if i != 0 || bayer { (st.coded_height as usize) >> cy } else { st.coded_height as usize };
            let stride = (align_up(w / 8, 8) + 64) * 8;
            if cy != 0 && !bayer {
                h = ((h / 8 + 1) & !1) * 8;
            }
            st.plane[i].width = w;
            st.plane[i].height = h;
            st.plane[i].stride = stride;

            let w8 = align_up(w / 8, 8) + 64;
            let h8 = align_up(h, 8) / 8;
            let w4 = w8 * 2;
            let h4 = h8 * 2;
            let w2 = w4 * 2;
            let h2 = h4 * 2;
            let idwt_size = if st.transform_type == 0 {
                align_up(h, 8) * stride
            } else {
                align_up(h, 8) * stride * 2
            };
            st.plane[i].idwt_size = idwt_size;
            st.plane[i].idwt_buf = vec![0i16; idwt_size];
            st.plane[i].idwt_tmp = vec![0i16; idwt_size];

            st.plane[i].subband[0] = 0;
            st.plane[i].subband[1] = 2 * w8 * h8;
            st.plane[i].subband[2] = w8 * h8;
            st.plane[i].subband[3] = 3 * w8 * h8;
            st.plane[i].subband[4] = 2 * w4 * h4;
            st.plane[i].subband[5] = w4 * h4;
            st.plane[i].subband[6] = 3 * w4 * h4;
            if st.transform_type == 0 {
                st.plane[i].subband[7] = 2 * w2 * h2;
                st.plane[i].subband[8] = w2 * h2;
                st.plane[i].subband[9] = 3 * w2 * h2;
            } else {
                let frame2 = 4 * w2 * h2;
                st.plane[i].subband[7] = frame2;
                st.plane[i].subband[8] = frame2 + 2 * w4 * h4;
                st.plane[i].subband[9] = frame2 + w4 * h4;
                st.plane[i].subband[10] = frame2 + 3 * w4 * h4;
                st.plane[i].subband[11] = frame2 + 2 * w2 * h2;
                st.plane[i].subband[12] = frame2 + w2 * h2;
                st.plane[i].subband[13] = frame2 + 3 * w2 * h2;
                st.plane[i].subband[14] = 2 * w2 * h2;
                st.plane[i].subband[15] = w2 * h2;
                st.plane[i].subband[16] = 3 * w2 * h2;
            }

            if st.transform_type == 0 {
                for j in 0..DWT_LEVELS {
                    for k in 0..4 {
                        st.plane[i].band[j][k].a_width = w8 << j;
                        st.plane[i].band[j][k].a_height = h8 << j;
                    }
                }
            } else {
                for j in 0..DWT_LEVELS_3D {
                    let t = if j < 1 { 0 } else if j < 3 { 1 } else { 2 };
                    for k in 0..4 {
                        st.plane[i].band[j][k].a_width = w8 << t;
                        st.plane[i].band[j][k].a_height = h8 << t;
                    }
                }
            }

            st.plane[i].l_h[0] = 0;
            st.plane[i].l_h[1] = 2 * w8 * h8;
            st.plane[i].l_h[3] = 0;
            st.plane[i].l_h[4] = 2 * w4 * h4;
            st.plane[i].l_h[6] = 0;
            st.plane[i].l_h[7] = 2 * w2 * h2;
            if st.transform_type != 0 {
                let frame2 = 4 * w2 * h2;
                st.plane[i].l_h[8] = frame2;
                st.plane[i].l_h[9] = frame2 + 2 * w2 * h2;
            }
        }

        st.a_transform_type = st.transform_type;
        st.a_height = st.coded_height;
        st.a_width = st.coded_width;
        st.a_format = st.coded_format;
        Ok(())
    }

    fn get_buffer(&mut self) -> Result<(), i32> {
        let st = &mut *self;
        let pix_fmt = st.coded_format;
        let mut w = st.coded_width as usize;
        let mut h = st.coded_height as usize;
        if st.cropped_height != 0 {
            let ch = (st.cropped_height as usize) << (if pix_fmt == AV_PIX_FMT_BAYER_RGGB16LE { 1 } else { 0 });
            if h < ch {
                return Err(AVERROR_INVALIDDATA);
            }
            h = ch;
        }
        let (cx, cy) = match pix_fmt {
            AV_PIX_FMT_YUV422P10LE => (1usize, 0usize),
            _ => (0, 0),
        };
        let bayer = pix_fmt == AV_PIX_FMT_BAYER_RGGB16LE;
        let nplanes = match pix_fmt {
            AV_PIX_FMT_YUV422P10LE => 3,
            AV_PIX_FMT_GBRP12LE => 3,
            AV_PIX_FMT_GBRAP12LE => 4,
            AV_PIX_FMT_BAYER_RGGB16LE => 1,
            _ => 3,
        };
        let mut out = OutFrame { pix_fmt, width: w, height: h, planes: Vec::new(), strides: Vec::new(), heights: Vec::new() };
        for i in 0..nplanes {
            let pw = if i != 0 && !bayer { w >> cx } else if bayer { w } else { w };
            let ph = if i != 0 && !bayer { h >> cy } else if bayer { h } else { h };
            out.planes.push(vec![0i16; pw * ph]);
            out.strides.push(pw);
            out.heights.push(ph);
        }
        let _ = &mut w;
        let _ = &mut h;
        st.out = Some(out);
        st.coded_width = 0;
        st.coded_height = 0;
        st.coded_format = AV_PIX_FMT_NONE;
        self.got_buffer = true;
        Ok(())
    }

    fn finish_frame(&mut self) -> Result<AVFrame, i32> {
        let out = self.out.take().ok_or(AVERROR_INVALIDDATA)?;
        let mut frame = AVFrame::new();
        frame.format = out.pix_fmt;
        frame.width = out.width as i32;
        frame.height = out.height as i32;
        for (i, plane) in out.planes.iter().enumerate() {
            if i >= 8 {
                break;
            }
            let stride = out.strides[i];
            let height = out.heights[i];
            let mut bytes = Vec::with_capacity(stride * height * 2);
            for y in 0..height {
                for x in 0..stride {
                    let v = plane.get(y * stride + x).copied().unwrap_or(0);
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            frame.linesize[i] = (stride * 2) as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        Ok(frame)
    }
}

#[inline]
fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

impl CfhdState {
    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let st = self;
        st.init_frame_defaults();
        st.planes = 3; // av_pix_fmt_count_planes(AV_PIX_FMT_YUV422P10)

        let mut gb = ByteReader::new(data);

        while gb.left() >= 4 {
            let tagu = gb.get_be16() as u16;
            let tag = tagu as i16 as i32;
            let tag8 = (tagu >> 8) as u8 as i8 as i32;
            let abstag = (tag as i64).unsigned_abs() as u32;
            let abs_tag8 = (tag8 as i64).unsigned_abs() as u32;
            let val = gb.get_be16() as i32;

            if (0x60..=0x6f).contains(&abs_tag8) {
                // large length tag
            } else if tag == SAMPLE_FLAGS {
                st.progressive = (val & 1) != 0;
            } else if tag == FRAME_TYPE {
                st.frame_type = val;
            } else if abstag == VERSION_MAJOR as u32
                || abstag == VERSION_MINOR as u32
                || abstag == VERSION_REVISION as u32
                || abstag == VERSION_EDIT as u32
                || abstag == VERSION as u32
            {
                // version tags
            } else if tag == IMAGE_WIDTH {
                st.coded_width = val;
            } else if tag == IMAGE_HEIGHT {
                st.coded_height = val;
            } else if tag == CHANNEL_COUNT {
                st.channel_cnt = val;
                if val > 4 {
                    return Err(AVERROR_PATCHWELCOME);
                }
            } else if tag == SUBBAND_COUNT_TAG {
                if val != SUBBAND_COUNT as i32 && val != SUBBAND_COUNT_3D as i32 {
                    return Err(AVERROR_PATCHWELCOME);
                }
            } else if tag == CHANNEL_NUMBER {
                st.channel_num = val;
                st.init_plane_defaults();
            } else if tag == SUBBAND_NUMBER {
                if st.subband_num != 0 && val == 1 && (st.transform_type == 0 || st.transform_type == 2) {
                    st.level += 1;
                }
                st.subband_num = val;
                let lv = st.level as usize;
                if (st.transform_type == 0 && lv >= DWT_LEVELS)
                    || (st.transform_type == 2 && lv >= DWT_LEVELS_3D)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                if st.subband_num > 3 {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else if tag == SUBBAND_BAND {
                if (st.transform_type == 0 && val as usize >= SUBBAND_COUNT)
                    || (st.transform_type == 2 && val as usize >= SUBBAND_COUNT_3D && val != 255)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                if st.transform_type == 0 || st.transform_type == 2 {
                    st.subband_num_actual = val;
                }
            } else if tag == LOWPASS_PRECISION {
                // logged only
            } else if tag == QUANTIZATION {
                st.quantisation = val;
            } else if tag == PRESCALE_TABLE {
                let v = val as u32;
                for i in 0..8 {
                    st.prescale_table[i] = ((v >> (14 - i * 2)) & 0x3) as u8;
                }
            } else if tag == BAND_ENCODING {
                if val == 0 || val > 5 {
                    return Err(AVERROR_INVALIDDATA);
                }
                st.band_encoding = val;
            } else if tag == LOWPASS_WIDTH {
                let cn = st.channel_num as usize;
                if cn < 4 {
                    st.plane[cn].band[0][0].width = val as usize;
                    st.plane[cn].band[0][0].stride = val as usize;
                }
            } else if tag == LOWPASS_HEIGHT {
                let cn = st.channel_num as usize;
                if cn < 4 {
                    st.plane[cn].band[0][0].height = val as usize;
                }
            } else if tag == SAMPLE_TYPE {
                st.sample_type = val;
            } else if tag == TRANSFORM_TYPE {
                if val > 2 {
                    return Err(AVERROR_INVALIDDATA);
                } else if val == 1 {
                    return Err(AVERROR_PATCHWELCOME);
                }
                if st.transform_type == -1 {
                    st.transform_type = val;
                }
            } else if (0x4000..=0x40ff).contains(&abstag) {
                if abstag == 0x4001 {
                    st.peak.level = 0;
                }
                gb.skip((val as u32 as usize).saturating_mul(4));
            } else if tag == FRAME_INDEX {
                st.frame_index = val;
            } else if tag == SAMPLE_INDEX_TABLE {
                if val as u32 > gb.left() as u32 / 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for _ in 0..val {
                    let _ = gb.get_be32();
                }
            } else if tag == HIGHPASS_WIDTH {
                if val < 3 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let (cn, lv, sn) = (st.channel_num as usize, st.level as usize, st.subband_num as usize);
                if cn < 4 && lv < DWT_LEVELS_3D && sn < 4 {
                    st.plane[cn].band[lv][sn].width = val as usize;
                    st.plane[cn].band[lv][sn].stride = align_up(val as usize, 8);
                }
            } else if tag == HIGHPASS_HEIGHT {
                if val < 3 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let (cn, lv, sn) = (st.channel_num as usize, st.level as usize, st.subband_num as usize);
                if cn < 4 && lv < DWT_LEVELS_3D && sn < 4 {
                    st.plane[cn].band[lv][sn].height = val as usize;
                }
            } else if tag == BAND_WIDTH {
                if val < 3 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let (cn, lv, sn) = (st.channel_num as usize, st.level as usize, st.subband_num as usize);
                if cn < 4 && lv < DWT_LEVELS_3D && sn < 4 {
                    st.plane[cn].band[lv][sn].width = val as usize;
                    st.plane[cn].band[lv][sn].stride = align_up(val as usize, 8);
                }
            } else if tag == BAND_HEIGHT {
                if val < 3 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let (cn, lv, sn) = (st.channel_num as usize, st.level as usize, st.subband_num as usize);
                if cn < 4 && lv < DWT_LEVELS_3D && sn < 4 {
                    st.plane[cn].band[lv][sn].height = val as usize;
                }
            } else if tag == INPUT_FORMAT {
                if st.coded_format == AV_PIX_FMT_NONE || st.coded_format == AV_PIX_FMT_YUV422P10LE {
                    if (100..=105).contains(&val) {
                        st.coded_format = AV_PIX_FMT_BAYER_RGGB16LE;
                    } else if (122..=128).contains(&val) {
                        st.coded_format = AV_PIX_FMT_GBRP12LE;
                    } else if val == 30 {
                        st.coded_format = AV_PIX_FMT_GBRAP12LE;
                    } else {
                        st.coded_format = AV_PIX_FMT_YUV422P10LE;
                    }
                    st.planes = if st.coded_format == AV_PIX_FMT_BAYER_RGGB16LE { 4 } else { planes_of(st.coded_format) };
                }
            } else if tag == BAND_CODING_FLAGS {
                st.codebook = val & 0xf;
                st.difference_coding = (val >> 4) & 1;
            } else if tag == PRECISION {
                if val != 10 && val != 12 {
                    return Err(AVERROR_INVALIDDATA);
                }
                st.bpc = val;
            } else if tag == ENCODED_FORMAT {
                st.coded_format = match val {
                    1 => AV_PIX_FMT_YUV422P10LE,
                    2 => AV_PIX_FMT_BAYER_RGGB16LE,
                    3 => AV_PIX_FMT_GBRP12LE,
                    4 => AV_PIX_FMT_GBRAP12LE,
                    _ => return Err(AVERROR_PATCHWELCOME),
                };
                st.planes = if val == 2 { 4 } else { planes_of(st.coded_format) };
            } else if tag == -DISPLAY_HEIGHT {
                st.cropped_height = val;
            } else if tag == -PEAK_OFFSET_LOW {
                st.peak.offset &= !0xffff;
                st.peak.offset |= val & 0xffff;
                st.peak.base_pos = gb.tell();
                st.peak.base_valid = true;
                st.peak.level = 0;
            } else if tag == -PEAK_OFFSET_HIGH {
                st.peak.offset &= 0xffff;
                st.peak.offset |= (((val as u32) & 0xffff) as i32) << 16;
                st.peak.base_pos = gb.tell();
                st.peak.base_valid = true;
                st.peak.level = 0;
            } else if tag == -PEAK_LEVEL && st.peak.offset != 0 {
                st.peak.level = val;
                let tell = st.peak.base_pos as i64;
                let left = data.len().saturating_sub(st.peak.base_pos) as i64;
                if (st.peak.offset as i64) < 4 - tell || (st.peak.offset as i64) > 4 + left {
                    return Err(AVERROR_INVALIDDATA);
                }
                let np = st.peak.base_pos as i64 + (st.peak.offset as i64 - 4);
                st.peak.base_pos = np.clamp(0, data.len() as i64) as usize;
            }

            if st.channel_num as usize >= st.planes {
                return Err(AVERROR_INVALIDDATA);
            }
            if st.got_buffer
                && (st.coded_width != 0 || st.coded_height != 0 || st.coded_format != AV_PIX_FMT_NONE)
            {
                return Err(AVERROR_INVALIDDATA);
            }

            if tag == BITSTREAM_MARKER
                && val as u32 == COEFFICIENT_SEGMENT
                && st.coded_format != AV_PIX_FMT_NONE
            {
                let cn = st.channel_num as usize;
                let lowpass_height = if cn < 4 { st.plane[cn].band[0][0].height } else { 0 };
                let lowpass_width = if cn < 4 { st.plane[cn].band[0][0].width } else { 0 };
                let factor = if st.coded_format == AV_PIX_FMT_BAYER_RGGB16LE { 2 } else { 1 };
                if st.coded_width != 0 {
                    st.coded_width *= factor;
                }
                if st.coded_height != 0 {
                    st.coded_height *= factor;
                }
                if st.a_width == 0 && st.coded_width == 0 {
                    st.coded_width = lowpass_width as i32 * factor * 8;
                }
                if st.a_height == 0 && st.coded_height == 0 {
                    st.coded_height = lowpass_height as i32 * factor * 8;
                }
                if st.a_width != 0 && st.coded_width == 0 {
                    st.coded_width = st.a_width;
                }
                if st.a_height != 0 && st.coded_height == 0 {
                    st.coded_height = st.a_height;
                }
                if st.a_width != st.coded_width
                    || st.a_height != st.coded_height
                    || st.a_format != st.coded_format
                    || st.transform_type != st.a_transform_type
                {
                    st.free_buffers();
                    if let Err(e) = st.alloc_buffers() {
                        st.free_buffers();
                        return Err(e);
                    }
                }
                st.av_width = st.coded_width;
                st.av_height = st.coded_height;
                st.get_buffer()?;
            } else if tag == FRAME_INDEX && val == 1 && st.sample_type == 1 && st.frame_type == 2 {
                if st.av_width != st.a_width || st.av_height != st.a_height || st.a_format != st.width_height_format() {
                    return Err(AVERROR_INVALIDDATA);
                }
                st.get_buffer()?;
            }

            if st.subband_num_actual == 255 {
                continue;
            }

            if (tag == BITSTREAM_MARKER && val as u32 == COEFFICIENT_SEGMENT)
                || tag == BAND_HEADER
                || tag == BAND_SECOND_PASS
                || st.peak.level != 0
            {
                if st.transform_type != st.a_transform_type {
                    return Err(AVERROR_PATCHWELCOME);
                }
            }

            let cn = st.channel_num as usize;
            if cn >= 4 {
                return Err(AVERROR_INVALIDDATA);
            }
            let sb_off = st.plane[cn].subband[st.subband_num_actual.clamp(0, 16) as usize];

            if tag == BITSTREAM_MARKER && val as u32 == COEFFICIENT_SEGMENT {
                if st.a_width == 0 || st.a_height == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let lowpass_height = st.plane[cn].band[0][0].height;
                let lowpass_width = st.plane[cn].band[0][0].width;
                let lowpass_a_height = st.plane[cn].band[0][0].a_height;
                let lowpass_a_width = st.plane[cn].band[0][0].a_width;
                if lowpass_width < 3 || lowpass_width > lowpass_a_width {
                    return Err(AVERROR_INVALIDDATA);
                }
                if lowpass_height < 3 || lowpass_height > lowpass_a_height {
                    return Err(AVERROR_INVALIDDATA);
                }
                if !st.got_buffer {
                    return Err(AVERROR_INVALIDDATA);
                }
                if lowpass_width * lowpass_height * 2 > gb.left() {
                    return Err(AVERROR_INVALIDDATA);
                }
                for i in 0..lowpass_height {
                    for j in 0..lowpass_width {
                        let v = gb.get_be16() as i16;
                        let idx = sb_off + i * lowpass_width + j;
                        if idx < st.plane[cn].idwt_buf.len() {
                            st.plane[cn].idwt_buf[idx] = v;
                        }
                    }
                }
                let tell = gb.tell();
                gb.seek_cur((tell & 3) as i64);
                if lowpass_height & 1 != 0 {
                    let dst = sb_off + lowpass_height * lowpass_width;
                    let src = sb_off + (lowpass_height - 1) * lowpass_width;
                    for j in 0..lowpass_width {
                        let v = st.plane[cn].idwt_buf.get(src + j).copied().unwrap_or(0);
                        if dst + j < st.plane[cn].idwt_buf.len() {
                            st.plane[cn].idwt_buf[dst + j] = v;
                        }
                    }
                }
                st.plane[cn].band[0][0].read_ok = true;
            }

            if (tag == BAND_HEADER || tag == BAND_SECOND_PASS) && st.subband_num_actual != 255 {
                let (lv, sn) = (st.level as usize, st.subband_num as usize);
                if lv >= DWT_LEVELS_3D || sn >= 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let highpass_height = st.plane[cn].band[lv][sn].height;
                let highpass_width = st.plane[cn].band[lv][sn].width;
                let highpass_a_width = st.plane[cn].band[lv][sn].a_width;
                let highpass_a_height = st.plane[cn].band[lv][sn].a_height;
                let highpass_stride = st.plane[cn].band[lv][sn].stride;
                let a_expected = highpass_a_height * highpass_a_width;
                if !st.got_buffer {
                    return Err(AVERROR_INVALIDDATA);
                }
                if highpass_height > highpass_a_height
                    || highpass_width > highpass_a_width
                    || (a_expected as u64) < highpass_height as u64 * highpass_stride as u64
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                let expected = highpass_height * highpass_stride;

                let mut gbit = GetBitContext::init_get_bits(gb.data.get(gb.tell()..).unwrap_or(&[]));
                let mut count: usize = 0;
                let lossless = st.band_encoding == 5;
                if st.codebook == 0 && st.transform_type == 2 && st.subband_num_actual == 7 {
                    st.codebook = 1;
                }
                let codebook = st.codebook;
                let use18 = codebook != 0;
                let mut progress = 0usize;
                let mut guard = 0usize;
                loop {
                    guard += 1;
                    if guard > 1_000_000 {
                        break;
                    }
                    let (level, run) = {
                        let sym = if use18 {
                            st.rl.vlc18.get_vlc2(&mut gbit, 3)
                        } else {
                            st.rl.vlc9.get_vlc2(&mut gbit, 3)
                        };
                        if sym < 0 {
                            (0, 0)
                        } else {
                            let e = if use18 { st.rl.tmp18.get(sym as usize) } else { st.rl.tmp9.get(sym as usize) };
                            match e {
                                Some(e) => (e.level as i32, e.run as usize),
                                None => (0, 0),
                            }
                        }
                    };
                    if run == 0 {
                        break;
                    }
                    count += run;
                    if count > expected {
                        break;
                    }
                    let coeff = if !lossless {
                        st.dequant_and_decompand(level, st.quantisation, if use18 { codebook } else { 0 })
                    } else {
                        level
                    };
                    for _ in 0..run {
                        let idx = sb_off + progress;
                        if tag == BAND_SECOND_PASS {
                            let q = st.quantisation;
                            let old = st.plane[cn].idwt_buf.get(idx).copied().unwrap_or(0) as u16 as u32;
                            let nv = (old | ((coeff as u32).wrapping_mul(256))) as i16;
                            if idx < st.plane[cn].idwt_buf.len() {
                                st.plane[cn].idwt_buf[idx] = (nv as i32).wrapping_mul(q) as i16;
                            }
                        } else if idx < st.plane[cn].idwt_buf.len() {
                            st.plane[cn].idwt_buf[idx] = coeff as i16;
                        }
                        progress += 1;
                    }
                }
                if count > expected {
                    return Err(AVERROR_INVALIDDATA);
                }
                if st.peak.level != 0 {
                    let len = count.min(progress);
                    peak_table(&mut st.plane[cn].idwt_buf[sb_off..], &mut st.peak, gb.data, len);
                }
                if st.difference_coding != 0 {
                    let base = sb_off;
                    if base < st.plane[cn].idwt_buf.len() {
                        difference_coding(&mut st.plane[cn].idwt_buf[base..], highpass_width, highpass_height);
                    }
                }
                let bits = gbit.get_bits_count() as usize;
                let bytes = align_up((bits + 7) >> 3, 4);
                if bytes > gb.left() {
                    return Err(AVERROR_INVALIDDATA);
                }
                gb.skip(bytes);
                st.plane[cn].band[lv][sn].read_ok = true;
            }

            if tag == BAND_HEADER || tag == BAND_SECOND_PASS {
                st.codebook = 0;
            }
        }

        let pix_fmt = st.width_height_format();
        st.planes = planes_of(pix_fmt);
        if pix_fmt == AV_PIX_FMT_BAYER_RGGB16LE {
            st.progressive = true;
            st.planes = 4;
        }

        if st.a_width == 0 || st.a_height == 0 || st.a_format == AV_PIX_FMT_NONE || st.a_transform_type == i32::MIN {
            return Err(AVERROR_INVALIDDATA);
        }
        if !st.got_buffer {
            return Err(AVERROR_INVALIDDATA);
        }

        for plane in 0..st.planes.min(4) {
            let levels = if st.transform_type == 0 { DWT_LEVELS } else { DWT_LEVELS_3D };
            for level in 0..levels {
                if st.transform_type == 2 && (level == 2 || level == 5) {
                    continue;
                }
                let start = usize::from(level != 0);
                for o in start..4 {
                    if !st.plane[plane].band[level][o].read_ok {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        }

        st.reconstruct()?;

        if st.width_height_format() == AV_PIX_FMT_BAYER_RGGB16LE {
            if let Some(out) = &mut st.out {
                let w = out.width;
                let h = out.height;
                let bpc = st.bpc;
                if let Some(p) = out.planes.first_mut() {
                    process_bayer(p, w, h, bpc);
                }
            }
        }

        st.finish_frame()
    }

    fn width_height_format(&self) -> i32 {
        self.out.as_ref().map(|o| o.pix_fmt).unwrap_or(self.coded_format)
    }

    fn free_buffers(&mut self) {
        let st = self;
        for p in st.plane.iter_mut() {
            p.idwt_buf.clear();
            p.idwt_tmp.clear();
            p.idwt_size = 0;
            p.subband = [0; SUBBAND_COUNT_3D];
            p.l_h = [0; 10];
            for j in 0..DWT_LEVELS_3D {
                for k in 0..4 {
                    p.band[j][k].a_width = 0;
                    p.band[j][k].a_height = 0;
                    p.band[j][k].read_ok = false;
                }
            }
        }
        st.a_height = 0;
        st.a_width = 0;
        st.a_transform_type = i32::MIN;
    }
}

fn planes_of(fmt: i32) -> usize {
    match fmt {
        AV_PIX_FMT_YUV422P10LE => 3,
        AV_PIX_FMT_GBRP12LE => 3,
        AV_PIX_FMT_GBRAP12LE => 4,
        AV_PIX_FMT_BAYER_RGGB16LE => 1,
        _ => 3,
    }
}

impl CfhdState {
    fn reconstruct(&mut self) -> Result<(), i32> {
        let st = self;
        if st.transform_type != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if st.sample_type == 1 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let pix_fmt = st.out.as_ref().map(|o| o.pix_fmt).unwrap_or(st.coded_format);
        let bayer = pix_fmt == AV_PIX_FMT_BAYER_RGGB16LE;

        for plane in 0..st.planes.min(4) {
            let act_plane = match plane {
                1 => 2,
                2 => 1,
                p => p,
            };
            let act_plane = if bayer { 0 } else { act_plane };
            if st.out.as_ref().map(|o| o.planes.len()).unwrap_or(0) <= act_plane {
                continue;
            }
            let dst_linesize = if bayer {
                st.out.as_ref().unwrap().strides[act_plane] * 2
            } else {
                st.out.as_ref().unwrap().strides[act_plane]
            };
            let mut dst_off = 0usize;
            if bayer {
                if plane & 1 != 0 {
                    dst_off += 1;
                }
                if plane > 1 {
                    dst_off += dst_linesize;
                }
            }

            // ---- level 1
            let mut lowpass_height = st.plane[plane].band[0][0].height;
            let mut output_stride = st.plane[plane].band[0][0].a_width;
            let mut lowpass_width = st.plane[plane].band[0][0].width;
            let mut highpass_stride = st.plane[plane].band[0][1].stride;
            if lowpass_height > st.plane[plane].band[0][0].a_height
                || lowpass_width > st.plane[plane].band[0][0].a_width
                || highpass_stride == 0
                || st.plane[plane].band[0][1].width > st.plane[plane].band[0][1].a_width
                || lowpass_width < 3
                || lowpass_height < 3
            {
                return Err(AVERROR_INVALIDDATA);
            }
            {
                let lb = st.plane[plane].subband[0];
                let hb = st.plane[plane].subband[2];
                let o = st.plane[plane].l_h[0];
                st.plane[plane].dsp_vert(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, lowpass_width, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                let lb = st.plane[plane].subband[1];
                let hb = st.plane[plane].subband[3];
                let o = st.plane[plane].l_h[1];
                st.plane[plane].dsp_vert(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, highpass_stride, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                let l = st.plane[plane].l_h[0];
                let h = st.plane[plane].l_h[1];
                let o = st.plane[plane].subband[0];
                st.plane[plane].dsp_horiz(BufSel::Idwt, o, output_stride, BufSel::Tmp, l, output_stride, BufSel::Tmp, h, output_stride, lowpass_width, lowpass_height * 2);
            }
            if st.bpc == 12 {
                let sb0 = st.plane[plane].subband[0];
                scale_plane(&mut st.plane[plane], BufSel::Idwt, sb0, output_stride, lowpass_height * 2, lowpass_width * 2, 4);
            }

            // ---- level 2
            lowpass_height = st.plane[plane].band[1][1].height;
            output_stride = st.plane[plane].band[1][1].a_width;
            lowpass_width = st.plane[plane].band[1][1].width;
            highpass_stride = st.plane[plane].band[1][1].stride;
            if lowpass_height > st.plane[plane].band[1][1].a_height
                || lowpass_width > st.plane[plane].band[1][1].a_width
                || highpass_stride == 0
                || st.plane[plane].band[1][1].width > st.plane[plane].band[1][1].a_width
                || lowpass_width < 3
                || lowpass_height < 3
            {
                return Err(AVERROR_INVALIDDATA);
            }
            {
                let lb = st.plane[plane].subband[0];
                let hb = st.plane[plane].subband[5];
                let o = st.plane[plane].l_h[3];
                st.plane[plane].dsp_vert(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, output_stride, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                let lb = st.plane[plane].subband[4];
                let hb = st.plane[plane].subband[6];
                let o = st.plane[plane].l_h[4];
                st.plane[plane].dsp_vert(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, highpass_stride, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                let l = st.plane[plane].l_h[3];
                let h = st.plane[plane].l_h[4];
                let o = st.plane[plane].subband[0];
                st.plane[plane].dsp_horiz(BufSel::Idwt, o, output_stride, BufSel::Tmp, l, output_stride, BufSel::Tmp, h, output_stride, lowpass_width, lowpass_height * 2);
            }
            let sb0 = st.plane[plane].subband[0];
            scale_plane(&mut st.plane[plane], BufSel::Idwt, sb0, output_stride, lowpass_height * 2, lowpass_width * 2, 4);

            // ---- level 3
            lowpass_height = st.plane[plane].band[2][1].height;
            output_stride = st.plane[plane].band[2][1].a_width;
            lowpass_width = st.plane[plane].band[2][1].width;
            highpass_stride = st.plane[plane].band[2][1].stride;
            if lowpass_height > st.plane[plane].band[2][1].a_height
                || lowpass_width > st.plane[plane].band[2][1].a_width
                || highpass_stride == 0
                || st.plane[plane].band[2][1].width > st.plane[plane].band[2][1].a_width
                || lowpass_height < 3
                || lowpass_width < 3
                || lowpass_width * 2 > st.plane[plane].width
            {
                return Err(AVERROR_INVALIDDATA);
            }
            if st.progressive {
                {
                    let lb = st.plane[plane].subband[0];
                    let hb = st.plane[plane].subband[8];
                    let o = st.plane[plane].l_h[6];
                    st.plane[plane].dsp_vert(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, output_stride, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                    let lb = st.plane[plane].subband[7];
                    let hb = st.plane[plane].subband[9];
                    let o = st.plane[plane].l_h[7];
                    st.plane[plane].dsp_vert(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, highpass_stride, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                }
                if bayer && (lowpass_height * 2 > st.a_height as usize / 2 || lowpass_width * 2 > st.a_width as usize / 2) {
                    return Err(AVERROR_INVALIDDATA);
                }
                let rows = st.plane[act_plane].height;
                for i in 0..rows {
                    let low_row = st.plane[plane].read_span(BufSel::Tmp, st.plane[plane].l_h[6] + i * output_stride, lowpass_width);
                    let high_row = st.plane[plane].read_span(BufSel::Tmp, st.plane[plane].l_h[7] + i * output_stride, lowpass_width);
                    let alpha = act_plane == 3 && pix_fmt == AV_PIX_FMT_GBRAP12LE;
                    let off = dst_off + i * dst_linesize;
                    let out = st.out.as_mut().unwrap();
                    if off < out.planes[act_plane].len() {
                        let os = if bayer { 2 } else { 1 };
                        cfhd_filter(&mut out.planes[act_plane], off, os, &low_row, 1, &high_row, 1, lowpass_width, st.bpc);
                        if alpha {
                            process_alpha(&mut out.planes[act_plane][off..], lowpass_width * 2);
                        }
                    }
                }
            } else {
                {
                    let lb = st.plane[plane].subband[0];
                    let hb = st.plane[plane].subband[7];
                    let o = st.plane[plane].l_h[6];
                    st.plane[plane].dsp_horiz(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, output_stride, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                    let lb = st.plane[plane].subband[8];
                    let hb = st.plane[plane].subband[9];
                    let o = st.plane[plane].l_h[7];
                    st.plane[plane].dsp_horiz(BufSel::Tmp, o, output_stride, BufSel::Idwt, lb, highpass_stride, BufSel::Idwt, hb, highpass_stride, lowpass_width, lowpass_height);
                }
                let rows = st.plane[act_plane].height / 2;
                for i in 0..rows {
                    let low_row = st.plane[plane].read_span(BufSel::Tmp, st.plane[plane].l_h[6] + i * 2 * output_stride, lowpass_width * 2);
                    let high_row = st.plane[plane].read_span(BufSel::Tmp, st.plane[plane].l_h[7] + i * 2 * output_stride, lowpass_width * 2);
                    let off = dst_off + i * dst_linesize;
                    let out = st.out.as_mut().unwrap();
                    if off < out.planes[act_plane].len() {
                        interlaced_vertical_filter(&mut out.planes[act_plane], off, dst_linesize, &low_row, &high_row, lowpass_width * 2);
                    }
                }
            }
        }
        Ok(())
    }
}

fn scale_plane(plane: &mut Plane, sel: BufSel, off: usize, stride: usize, rows: usize, cols: usize, factor: i16) {
    let buf = plane.write_span(sel);
    for i in 0..rows {
        let base = off + i * stride * 2;
        for j in 0..cols {
            if base + j < buf.len() {
                buf[base + j] = buf[base + j].wrapping_mul(factor);
            }
        }
    }
}

impl Decoder for CfhdDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.st.av_width = par.width;
        self.st.av_height = par.height;
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.st.decode(pkt.data())?;
                self.queue.push_back(frame);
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
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_CFHD
    }

    fn name(&self) -> &'static str {
        "cfhd"
    }
}
