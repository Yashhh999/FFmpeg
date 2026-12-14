//! FFV1 lossless video decoder - port of libavcodec/ffv1dec.c +
//! ffv1_parse.c + ffv1dec_template.c + rangecoder (release/9.1).
//! Sequential slice decode (upstream threads slices; identical output).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FFV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

// ---------------- range coder ----------------
#[derive(Clone)]
pub struct RangeCoder {
    pub low: i32,
    pub range: i32,
    pub zero_state: [u8; 256],
    pub one_state: [u8; 256],
    pub start: usize, // offset into buf
    pub pos: usize,
    pub end: usize,
    pub overread: i32,
}

impl RangeCoder {
    pub fn new(buf_len: usize) -> Self {
        Self { low: 0, range: 0xFF00, zero_state: [0; 256], one_state: [0; 256], start: 0, pos: 0, end: buf_len, overread: 0 }
    }
    pub fn init_decoder(&mut self, buf: &[u8]) {
        self.start = 0;
        self.pos = 0;
        self.end = buf.len();
        self.low = 0;
        self.range = 0xFF00;
        self.overread = 0;
        let v = if buf.len() >= 2 {
            ((buf[0] as i32) << 8) | buf[1] as i32
        } else if buf.len() == 1 {
            (buf[0] as i32) << 8
        } else { 0 };
        self.low = v;
        self.pos = 2;
        if self.low >= 0xFF00 {
            self.low = 0xFF00;
            self.end = self.pos;
        }
    }
    pub fn build_states(&mut self, factor: i32, max_p: i32) {
        build_rac_states(&mut self.one_state, &mut self.zero_state, factor, max_p);
    }
    fn refill(&mut self, buf: &[u8]) {
        self.range <<= 8;
        self.low <<= 8;
        if self.pos < self.end && self.pos < buf.len() {
            self.low += buf[self.pos] as i32;
            self.pos += 1;
        } else {
            self.overread += 1;
        }
    }
    pub fn get_rac(&mut self, state: &mut u8, buf: &[u8]) -> i32 {
        let range1 = (self.range * (*state as i32)) >> 8;
        self.range -= range1;
        if self.low < self.range {
            *state = self.zero_state[*state as usize];
            if self.range < 0x100 {
                self.refill(buf);
            }
            0
        } else {
            self.low -= self.range;
            *state = self.one_state[*state as usize];
            self.range = range1;
            if self.range < 0x100 {
                self.refill(buf);
            }
            1
        }
    }
}

pub fn build_rac_states(one_state: &mut [u8; 256], zero_state: &mut [u8; 256], factor: i32, max_p: i32) {
    one_state.fill(0);
    zero_state.fill(0);
    let one: i64 = 1 << 32;
    let mut last_p8: i64 = 0;
    let mut p: i64 = one / 2;
    for _ in 0..128 {
        let mut p8 = (256 * p + one / 2) >> 32;
        if p8 <= last_p8 {
            p8 = last_p8 + 1;
        }
        if last_p8 != 0 && last_p8 < 256 && p8 <= max_p as i64 {
            one_state[last_p8 as usize] = p8 as u8;
        }
        p += ((one - p) * factor as i64 + one / 2) >> 32;
        last_p8 = p8;
    }
    for i in 256 - max_p..=max_p {
        if one_state[i as usize] != 0 {
            continue;
        }
        let mut p = (i as i64 * one + 128) >> 8;
        p += ((one - p) * factor as i64 + one / 2) >> 32;
        let mut p8 = (256 * p + one / 2) >> 32;
        if p8 <= i as i64 {
            p8 = i as i64 + 1;
        }
        if p8 > max_p as i64 {
            p8 = max_p as i64;
        }
        one_state[i as usize] = p8 as u8;
    }
    for i in 1..255 {
        zero_state[i] = (256i32 - one_state[256 - i] as i32) as u8;
    }
}

pub fn get_symbol_inline(c: &mut RangeCoder, buf: &[u8], state: &mut [u8; 32], is_signed: bool) -> i32 {
    if c.get_rac(&mut state[0], buf) != 0 {
        return 0;
    }
    let mut e: i32 = 0;
    loop {
        if c.get_rac(&mut state[1 + (e.min(9) as usize)], buf) == 0 {
            break;
        }
        e += 1;
        if e > 31 {
            return -1;
        }
    }
    let mut a: i32 = 1;
    let mut i = e - 1;
    while i >= 0 {
        a = a + a + c.get_rac(&mut state[22 + (i.min(9) as usize)], buf);
        i -= 1;
    }
    let s = if is_signed {
        -(c.get_rac(&mut state[11 + (e.min(10) as usize)], buf))
    } else {
        0
    };
    (a ^ s).wrapping_sub(s)
}

fn sign_extend(v: i32, bits: i32) -> i32 {
    let shift = 32 - bits;
    (v << shift) >> shift
}
fn fold(diff: i32, bits: i32) -> i32 {
    if bits == 8 {
        diff as i8 as i32
    } else {
        sign_extend(diff, bits)
    }
}

#[derive(Clone, Copy)]
struct VlcState {
    error_sum: u32,
    drift: i32,
    bias: i32,
    count: u8,
}

fn update_vlc_state(st: &mut VlcState, v: i32) {
    let mut drift = st.drift;
    let mut count = st.count as i32;
    st.error_sum = st.error_sum.wrapping_add(v.unsigned_abs());
    drift = drift.wrapping_add(v);
    if count == 128 {
        count >>= 1;
        drift >>= 1;
        st.error_sum >>= 1;
    }
    count += 1;
    if drift <= -count {
        st.bias = (st.bias - 1).max(-128);
        drift = (drift + count).max(-count + 1);
    } else if drift > 0 {
        st.bias = (st.bias + 1).min(127);
        drift = (drift - count).min(0);
    }
    st.drift = drift;
    st.count = count as u8;
}

fn get_ur_golomb(gb: &mut GetBitContext, k: i32, limit: i32, esc_len: i32) -> u32 {
    let buf = gb.show_bits(32);
    let log = 31i32 - buf.leading_zeros() as i32; // av_log2
    if log > 31 - limit {
        let shift = (log - k).max(0) as u32;
        let mut b = buf >> shift;
        b = b.wrapping_add((((30 - log) << k) as u32));
        gb.skip_bits_long(32 + k - log);
        b
    } else {
        gb.skip_bits_long(limit);
        gb.get_bits_long(esc_len) + (limit - 1) as u32
    }
}

fn get_sr_golomb(gb: &mut GetBitContext, k: i32, bits_for_esc: i32) -> i32 {
    let v = get_ur_golomb(gb, k, 12, bits_for_esc) as i32;
    (v >> 1) ^ -(v & 1)
}

fn get_vlc_symbol(gb: &mut GetBitContext, state: &mut VlcState, bits: i32) -> i32 {
    let mut i = state.error_sum as i32;
    let mut k: i32 = 0;
    while i < state.error_sum as i32 {
        break;
    }
    let mut ii = state.count as i32;
    while ii < state.error_sum as i32 {
        k += 1;
        ii += ii;
    }
    let _ = i;
    if k > bits {
        k = bits;
    }
    let mut v = get_sr_golomb(gb, k, bits);
    v ^= (2 * state.drift + state.count as i32) >> 31;
    let ret = fold(v.wrapping_add(state.bias), bits);
    update_vlc_state(state, v);
    ret
}

const MAX_QUANT_TABLE_SIZE: usize = 256;
const MAX_QUANT_TABLE_MASK: i32 = 255;
const MAX_CONTEXT_INPUTS: usize = 5;
const MAX_QUANT_TABLES: usize = 8;
const CONTEXT_SIZE: usize = 32;
const MAX_PLANES: usize = 4;
const AC_GOLOMB_RICE: i32 = 0;
const AC_RANGE_DEFAULT_TAB: i32 = 1;
const AC_RANGE_CUSTOM_TAB: i32 = 2;

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let t = a.min(b).max(c.min(a.max(b)));
    t
}

fn av_log2_u32(v: u32) -> i32 {
    31 - v.leading_zeros() as i32
}

fn get_symbol(c: &mut RangeCoder, buf: &[u8], state: &mut [u8; 32], is_signed: bool) -> i32 {
    get_symbol_inline(c, buf, state, is_signed)
}

fn read_quant_table(c: &mut RangeCoder, buf: &[u8], quant_table: &mut [i16; 256], scale: i32) -> Result<i32, i32> {
    let mut state = [128u8; 32];
    let mut i = 0usize;
    let mut v: i32 = 0;
    while i < 128 {
        let len = get_symbol(c, buf, &mut state, false) as u32 + 1;
        if len > (128 - i) as u32 || len == 0 {
        }
        let mut l = len;
        while l > 0 {
            quant_table[i] = (scale * v) as i16;
            i += 1;
            l -= 1;
        }
        v += 1;
    }
    for i in 1..128 {
        quant_table[256 - i] = -quant_table[i];
    }
    quant_table[128] = -quant_table[127];
    Ok(2 * v - 1)
}

fn read_quant_tables(c: &mut RangeCoder, buf: &[u8], quant_table: &mut [[i16; 256]; 5]) -> Result<i32, i32> {
    let mut context_count: i32 = 1;
    for i in 0..5 {
        let ret = read_quant_table(c, buf, &mut quant_table[i], context_count)?;
        context_count *= ret;
        if context_count > 32768 {
        }
    }
    Ok((context_count + 1) / 2)
}

#[derive(Clone)]
struct PlaneCtx {
    quant_table_index: i32,
    context_count: i32,
    state: Vec<u8>,
    vlc_state: Vec<VlcState>,
}

impl Default for PlaneCtx {
    fn default() -> Self {
        Self { quant_table_index: 0, context_count: 0, state: Vec::new(), vlc_state: Vec::new() }
    }
}

#[derive(Clone)]
struct SliceCtx {
    slice_width: i32,
    slice_height: i32,
    slice_x: i32,
    slice_y: i32,
    sx: i32,
    sy: i32,
    run_index: i32,
    slice_coding_mode: i32,
    slice_rct_by_coef: i32,
    slice_rct_ry_coef: i32,
    remap: i32,
    planes: Vec<PlaneCtx>,
    remap_count: [i32; 4],
    fltmap: [Vec<i16>; 4],
    slice_reset_contexts: bool,
    slice_damaged: bool,
    sample_buffer: Vec<i16>,
    cur_y: i32,
}

impl Default for SliceCtx {
    fn default() -> Self {
        Self {
            slice_width: 0, slice_height: 0, slice_x: 0, slice_y: 0, sx: 0, sy: 0,
            run_index: 0, slice_coding_mode: 0, slice_rct_by_coef: 1, slice_rct_ry_coef: 1,
            remap: 0, planes: vec![PlaneCtx::default(); MAX_PLANES],
            remap_count: [0; 4], fltmap: Default::default(),
            slice_reset_contexts: false, slice_damaged: false,
            sample_buffer: Vec::new(), cur_y: 0,
        }
    }
}

pub struct Ffv1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    version: i32,
    micro_version: i32,
    combined_version: i32,
    ac: i32,
    colorspace: i32,
    bits_per_raw: i32,
    chroma_planes: i32,
    chroma_h_shift: i32,
    chroma_v_shift: i32,
    transparency: i32,
    bayer: bool,
    plane_count: usize,
    num_h_slices: i32,
    num_v_slices: i32,
    quant_tables: [[[i16; 256]; 5]; MAX_QUANT_TABLES],
    context_count: [i32; MAX_QUANT_TABLES],
    quant_table_count: i32,
    initial_states: Vec<Vec<u8>>,
    state_transition: [u8; 256],
    ec: i32,
    crcref: u32,
    intra: i32,
    flt: i32,
    pix_fmt: i32,
    packed_at_lsb: bool,
    use32bit: bool,
    slices: Vec<SliceCtx>,
    slice_count: i32,
    max_slice_count: i32,
    key_frame_ok: bool,
    last_frame_planes: Vec<Vec<u8>>,
    extradata: Vec<u8>,
}

impl Default for Ffv1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0,
            version: 0, micro_version: 0, combined_version: 0,
            ac: 0, colorspace: 0, bits_per_raw: 8,
            chroma_planes: 0, chroma_h_shift: 0, chroma_v_shift: 0,
            transparency: 0, bayer: false, plane_count: 0,
            num_h_slices: 1, num_v_slices: 1,
            quant_tables: [[[0; 256]; 5]; MAX_QUANT_TABLES],
            context_count: [0; MAX_QUANT_TABLES],
            quant_table_count: 0,
            initial_states: Vec::new(),
            state_transition: [0; 256],
            ec: 0, crcref: 0, intra: 0, flt: 0,
            pix_fmt: -1, packed_at_lsb: false, use32bit: false,
            slices: Vec::new(), slice_count: 0, max_slice_count: 0,
            key_frame_ok: false,
            last_frame_planes: Vec::new(),
            extradata: Vec::new(),
        }
    }
}

fn crc32_ieee(data: &[u8], crc: u32) -> u32 {
    match rustmpeg_util::crc::av_crc_get_table(rustmpeg_util::crc::AvCrcId::Crc32Ieee) {
        Some(t) => rustmpeg_util::crc::av_crc(t, crc, data),
        None => crc,
    }
}

fn slice_coord(width: i32, sx: i32, num_h: i32, chroma_shift: i32, bayer: bool, combined_version: i32) -> i32 {
    let mut mpw = 1i64 << chroma_shift;
    if bayer {
        mpw = mpw.max(2);
    }
    let awidth = ((width as i64 + mpw - 1) / mpw) * mpw;
    if combined_version <= 0x40002 {
        return (width as i64 * sx as i64 / num_h as i64) as i32;
    }
    let mut s = (2 * awidth * sx as i64 + num_h as i64 * mpw) / (2 * num_h as i64 * mpw) * mpw;
    if s == awidth {
        s = width as i64;
    }
    s as i32
}

impl Ffv1Decoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn init_slice_contexts(&mut self) {
        let max_count = (self.num_h_slices * self.num_v_slices) as usize;
        self.max_slice_count = max_count as i32;
        self.slices = (0..max_count).map(|i| {
            let sx = (i as i32) % self.num_h_slices;
            let sy = (i as i32) / self.num_h_slices;
            let sxs = slice_coord(self.width, sx, self.num_h_slices, self.chroma_h_shift, self.bayer, self.combined_version);
            let sxe = slice_coord(self.width, sx + 1, self.num_h_slices, self.chroma_h_shift, self.bayer, self.combined_version);
            let sys = slice_coord(self.height, sy, self.num_v_slices, self.chroma_v_shift, self.bayer, self.combined_version);
            let sye = slice_coord(self.height, sy + 1, self.num_v_slices, self.chroma_v_shift, self.bayer, self.combined_version);
            SliceCtx {
                slice_width: sxe - sxs,
                slice_height: sye - sys,
                slice_x: sxs,
                slice_y: sys,
                sx, sy,
                planes: vec![PlaneCtx::default(); MAX_PLANES],
                sample_buffer: vec![0i16; (self.width as usize + 6) * 8],
                ..Default::default()
            }
        }).collect();
    }

    fn read_extra_header(&mut self, extra: &[u8]) -> Result<(), i32> {
        let mut c = RangeCoder::new(extra.len());
        c.init_decoder(extra);
        c.build_states((0.05 * (1i64 << 32) as f64) as i32, 256 - 8);
        let mut state = [128u8; 32];
        self.version = get_symbol(&mut c, extra, &mut state, false);
        if self.version < 2 {
        }
        if self.version > 4 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        self.combined_version = self.version << 16;
        if self.version > 2 {
            c.end -= 4;
            self.micro_version = get_symbol(&mut c, extra, &mut state, false);
            if self.micro_version < 0 || self.micro_version > 65535 {
            }
            self.combined_version += self.micro_version;
        }
        self.ac = get_symbol(&mut c, extra, &mut state, false);
        if self.ac == AC_RANGE_CUSTOM_TAB {
            for i in 1..256 {
                self.state_transition[i] = (get_symbol(&mut c, extra, &mut state, true) + c.one_state[i] as i32) as u8;
            }
        } else {
            let mut one = [0u8; 256];
            let mut zero = [0u8; 256];
            build_rac_states(&mut one, &mut zero, (0.05 * (1i64 << 32) as f64) as i32, 256 - 8);
            for i in 1..256 {
                self.state_transition[i] = one[i];
            }
        }
        self.colorspace = get_symbol(&mut c, extra, &mut state, false);
        self.bits_per_raw = get_symbol(&mut c, extra, &mut state, false);
        self.chroma_planes = c.get_rac(&mut state[0], extra);
        self.chroma_h_shift = get_symbol(&mut c, extra, &mut state, false);
        self.chroma_v_shift = get_symbol(&mut c, extra, &mut state, false);
        self.transparency = c.get_rac(&mut state[0], extra);
        self.bayer = self.colorspace == 2;
        if self.bayer {
            let bo = get_symbol(&mut c, extra, &mut state, false);
            if bo != 0 {
                return Err(-mktag(b'P', b'A', b'W', b'E'));
            }
        }
        self.plane_count = 1 + ((self.chroma_planes != 0 || self.version < 4) as usize) + self.transparency as usize + self.bayer as usize;
        self.num_h_slices = 1 + get_symbol(&mut c, extra, &mut state, false);
        self.num_v_slices = 1 + get_symbol(&mut c, extra, &mut state, false);
        if self.chroma_h_shift > 4 || self.chroma_v_shift > 4 {
        }
        if self.num_h_slices > self.width || self.num_h_slices <= 0 || self.num_v_slices > self.height || self.num_v_slices <= 0 {
        }
        if self.num_h_slices > 1024 / self.num_v_slices.max(1) {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        self.quant_table_count = get_symbol(&mut c, extra, &mut state, false);
        if self.quant_table_count > MAX_QUANT_TABLES as i32 || self.quant_table_count <= 0 {
            self.quant_table_count = 0;
        }
        for i in 0..self.quant_table_count as usize {
            let cc = read_quant_tables(&mut c, extra, &mut self.quant_tables[i])?;
            self.context_count[i] = cc;
        }
        self.initial_states = vec![vec![128u8; 0]; self.quant_table_count as usize];
        for i in 0..self.quant_table_count as usize {
            self.initial_states[i] = vec![128u8; self.context_count[i] as usize * CONTEXT_SIZE];
        }
        let mut state2 = [[128u8; 32]; 32];
        for i in 0..self.quant_table_count as usize {
            if c.get_rac(&mut state[0], extra) != 0 {
                for j in 0..self.context_count[i] as usize {
                    for k in 0..CONTEXT_SIZE {
                        let pred = if j > 0 { self.initial_states[i][(j - 1) * CONTEXT_SIZE + k] as i32 } else { 128 };
                        let v = get_symbol(&mut c, extra, &mut state2[k], true);
                        self.initial_states[i][j * CONTEXT_SIZE + k] = (pred + v) as u8;
                    }
                }
            }
        }
        if self.version > 2 {
            self.ec = get_symbol(&mut c, extra, &mut state, false);
            if self.ec >= 2 {
                self.crcref = 0x7a8c4079;
            }
            if self.combined_version >= 0x30003 {
                self.intra = get_symbol(&mut c, extra, &mut state, false);
            }
            if self.combined_version >= 0x40004 {
                self.flt = get_symbol(&mut c, extra, &mut state, false);
            }
        }
        if self.version > 2 {
            let v = crc32_ieee(extra, self.crcref);
            if v != self.crcref || extra.len() < 4 {
            }
        }
        Ok(())
    }
}

impl Ffv1Decoder {
    fn parse_header(&mut self, c: &mut RangeCoder, buf: &[u8], state: &mut [u8; 32]) -> Result<(), i32> {
        if self.version < 2 {
            let v = get_symbol(c, buf, state, false);
            if v >= 2 {
            }
            self.version = v;
            self.ac = get_symbol(c, buf, state, false);
            if self.ac == AC_RANGE_CUSTOM_TAB {
                for i in 1..256 {
                    let st = get_symbol(c, buf, state, true) + c.one_state[i] as i32;
                    if st < 1 || st > 255 {
                    }
                    self.state_transition[i] = st as u8;
                }
            } else {
                let mut one = [0u8; 256];
                let mut zero = [0u8; 256];
                build_rac_states(&mut one, &mut zero, (0.05 * (1i64 << 32) as f64) as i32, 256 - 8);
                for i in 1..256 {
                    self.state_transition[i] = one[i];
                }
            }
            let colorspace = get_symbol(c, buf, state, false);
            let bits_raw = if self.version > 0 {
                get_symbol(c, buf, state, false)
            } else {
                self.bits_per_raw
            };
            let chroma_planes = c.get_rac(&mut state[0], buf);
            let chroma_h = get_symbol(c, buf, state, false);
            let chroma_v = get_symbol(c, buf, state, false);
            let transparency = c.get_rac(&mut state[0], buf);
            if self.plane_count != 0 {
                if colorspace != self.colorspace
                    || bits_raw != self.bits_per_raw
                    || chroma_planes != self.chroma_planes
                    || chroma_h != self.chroma_h_shift
                    || chroma_v != self.chroma_v_shift
                    || transparency != self.transparency
                {
                }
            }
            if chroma_h > 4 || chroma_v > 4 {
            }
            self.colorspace = colorspace;
            self.bits_per_raw = bits_raw;
            self.chroma_planes = chroma_planes;
            self.chroma_h_shift = chroma_h;
            self.chroma_v_shift = chroma_v;
            self.transparency = transparency;
            self.plane_count = 2 + self.transparency as usize;
        }
        // pix_fmt selection (subset; unsupported combos error)
        let b = self.bits_per_raw;
        let cs_key = 16 * self.chroma_h_shift + self.chroma_v_shift;
        self.pix_fmt = if self.colorspace == 0 {
            if self.transparency == 0 && self.chroma_planes == 0 {
                if b <= 8 { 8 } else if b == 9 { 166 } else if b == 10 { 168 } else if b == 12 { 170 } else if b == 14 { 172 } else if b == 16 { 77 } else { return Err(AVERROR_INVALIDDATA); }
            } else if self.transparency != 0 && self.chroma_planes == 0 {
                if b <= 8 && self.flt == 0 { 76 } else { return Err(AVERROR_INVALIDDATA); }
            } else if b <= 8 && self.transparency == 0 {
                match cs_key { 0x00 => 5, 0x01 => 6, 0x10 => 4, 0x11 => 0, 0x20 => 7, 0x22 => 6, _ => -1 }
            } else if b <= 8 && self.transparency != 0 {
                match cs_key { 0x00 => 79, 0x10 => 78, 0x11 => 77, _ => -1 }
            } else if b == 9 && self.transparency == 0 {
                self.packed_at_lsb = true;
                match cs_key { 0x00 => 63, 0x10 => 61, 0x11 => 59, _ => -1 }
            } else if b == 10 && self.transparency == 0 {
                self.packed_at_lsb = true;
                match cs_key { 0x00 => 68, 0x01 => 69, 0x10 => 64, 0x11 => 62, _ => -1 }
            } else if b == 10 && self.transparency != 0 {
                self.packed_at_lsb = true;
                match cs_key { 0x00 => 91, 0x10 => 89, 0x11 => 87, _ => -1 }
            } else if b == 12 && self.transparency == 0 {
                self.packed_at_lsb = true;
                match cs_key { 0x00 => 131, 0x01 => 132, 0x10 => 127, 0x11 => 123, _ => -1 }
            } else if b == 12 && self.transparency != 0 {
                self.packed_at_lsb = true;
                match cs_key { 0x00 => 187, 0x10 => 185, _ => -1 }
            } else { -1 }
        } else if self.colorspace == 1 {
            if self.chroma_h_shift != 0 || self.chroma_v_shift != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if b <= 8 && self.transparency == 0 { 118 }
            else if b <= 8 { 119 }
            else if b == 9 && self.transparency == 0 { 73 }
            else if b == 10 && self.transparency == 0 { 75 }
            else if b == 10 { 163 }
            else if b == 12 && self.transparency == 0 { 135 }
            else if b == 12 { 161 }
            else if b == 14 && self.transparency == 0 { 137 }
            else if b == 14 { 226 }
            else if b == 16 { self.use32bit = true; if self.transparency == 0 { 161 } else { 163 } }
            else { -1 }
        } else if self.colorspace == 2 {
            if b == 16 { self.use32bit = true; 187 } else { -1 }
        } else {
            return Err(AVERROR_INVALIDDATA);
        };
        if self.pix_fmt < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn read_header(&mut self, c: &mut RangeCoder, buf: &[u8]) -> Result<bool, i32> {
        let mut state = [128u8; 32];
        self.parse_header(c, buf, &mut state)?;
        if self.bayer && self.combined_version <= 0x40002 {
        }
        let mut context_count: i32 = -1;
        if self.version < 2 {
            context_count = read_quant_tables(c, buf, &mut self.quant_tables[0])?;
            self.slice_count = self.max_slice_count;
        } else if self.version < 3 {
            self.slice_count = get_symbol(c, buf, &mut state, false);
        } else {
            // count slices by walking trailers from the end
            let mut count = 0i32;
            let mut p_end = buf.len();
            let trailer = 3 + 5 * (self.ec != 0) as usize;
            while count < 1024 && trailer < p_end {
                let size = (((buf[p_end - trailer] as usize) << 16) | ((buf[p_end - trailer + 1] as usize) << 8) | buf[p_end - trailer + 2] as usize);
                if size + trailer > p_end {
                    break;
                }
                p_end -= size + trailer;
                count += 1;
            }
            self.slice_count = count;
        }
        if self.slice_count > 1024 || self.slice_count <= 0 || self.slice_count > self.max_slice_count {
        }
        if self.slices.len() < self.slice_count as usize {
            self.init_slice_contexts();
        }
        for j in 0..self.slice_count as usize {
            let sc = &mut self.slices[j];
            if self.version == 2 {
                let sx = get_symbol(c, buf, &mut state, false);
                let sy = get_symbol(c, buf, &mut state, false);
                let sw = get_symbol(c, buf, &mut state, false) + 1;
                let sh = get_symbol(c, buf, &mut state, false) + 1;
                if sx < 0 || sy < 0 || sw <= 0 || sh <= 0 {
                }
                if sx > self.num_h_slices - sw || sy > self.num_v_slices - sh {
                }
                sc.slice_x = (sx as i64 * self.width as i64 / self.num_h_slices as i64) as i32;
                sc.slice_y = (sy as i64 * self.height as i64 / self.num_v_slices as i64) as i32;
                sc.slice_width = ((sx + sw) as i64 * self.width as i64 / self.num_h_slices as i64) as i32 - sc.slice_x;
                sc.slice_height = ((sy + sh) as i64 * self.height as i64 / self.num_v_slices as i64) as i32 - sc.slice_y;
            }
            for i in 0..self.plane_count {
                if self.version == 2 {
                    let idx = get_symbol(c, buf, &mut state, false);
                    if idx >= self.quant_table_count {
                    }
                    self.slices[j].planes[i].quant_table_index = idx;
                    context_count = self.context_count[idx as usize];
                }
                if self.version <= 2 {
                    self.slices[j].planes[i].context_count = context_count;
                }
            }
        }
        Ok(true)
    }

    fn init_slice_state(&mut self, si: usize) {
        let ac = self.ac;
        let plane_count = self.plane_count;
        for j in 0..plane_count {
            let p = &mut self.slices[si].planes[j];
            if ac != AC_GOLOMB_RICE {
                if p.state.is_empty() {
                    p.state = vec![128u8; p.context_count.max(0) as usize * CONTEXT_SIZE];
                }
            } else if p.vlc_state.is_empty() {
                let n = p.context_count.max(0) as usize;
                p.vlc_state = (0..n).map(|_| VlcState { error_sum: 4, drift: 0, bias: 0, count: 1 }).collect();
            }
        }
    }

    fn clear_slice_state(&mut self, si: usize) {
        let ac = self.ac;
        let plane_count = self.plane_count;
        for j in 0..plane_count {
            let p = &mut self.slices[si].planes[j];
            if ac != AC_GOLOMB_RICE {
                let init = self.initial_states.get(p.quant_table_index as usize).cloned();
                match init {
                    Some(v) if !v.is_empty() => {
                        let n = v.len().min(p.state.len());
                        p.state[..n].copy_from_slice(&v[..n]);
                    }
                    _ => {
                        for s in p.state.iter_mut() { *s = 128; }
                    }
                }
            } else {
                for st in p.vlc_state.iter_mut() {
                    st.drift = 0;
                    st.error_sum = 4;
                    st.bias = 0;
                    st.count = 1;
                }
            }
        }
    }

    fn decode_slice_header(&mut self, si: usize, c: &mut RangeCoder, buf: &[u8], frame_flags: &mut i32) -> Result<(), i32> {
        let mut state = [128u8; 32];
        let sx = get_symbol(c, buf, &mut state, false);
        let sy = get_symbol(c, buf, &mut state, false);
        let sw = get_symbol(c, buf, &mut state, false) + 1;
        let sh = get_symbol(c, buf, &mut state, false) + 1;
        if sx < 0 || sy < 0 || sw <= 0 || sh <= 0 {
        }
        if sx > self.num_h_slices - sw || sy > self.num_v_slices - sh {
        }
        let slice_x = slice_coord(self.width, sx, self.num_h_slices, self.chroma_h_shift, self.bayer, self.combined_version);
        let slice_y = slice_coord(self.height, sy, self.num_v_slices, self.chroma_v_shift, self.bayer, self.combined_version);
        let slice_w = slice_coord(self.width, sx + sw, self.num_h_slices, self.chroma_h_shift, self.bayer, self.combined_version) - slice_x;
        let slice_h = slice_coord(self.height, sy + sh, self.num_v_slices, self.chroma_v_shift, self.bayer, self.combined_version) - slice_y;
        let plane_count = self.plane_count;
        {
            let sc = &mut self.slices[si];
            sc.slice_x = slice_x;
            sc.slice_y = slice_y;
            sc.slice_width = slice_w;
            sc.slice_height = slice_h;
        }
        if self.ac == AC_GOLOMB_RICE && slice_w >= (1 << 23) {
        }
        for i in 0..plane_count {
            let idx = get_symbol(c, buf, &mut state, false);
            if idx < 0 || idx >= self.quant_table_count {
            }
            let cc = self.context_count[idx as usize];
            let p = &mut self.slices[si].planes[i];
            p.quant_table_index = idx;
            p.context_count = cc;
        }
        let ps = get_symbol(c, buf, &mut state, false);
        match ps {
            1 => { *frame_flags |= 1 | 2; }
            2 => { *frame_flags |= 1; *frame_flags &= !2; }
            3 => { *frame_flags &= !1; }
            _ => {}
        }
        let _sar_num = get_symbol(c, buf, &mut state, false);
        let _sar_den = get_symbol(c, buf, &mut state, false);
        if self.version > 3 {
            let reset = c.get_rac(&mut state[0], buf) != 0;
            let coding_mode = get_symbol(c, buf, &mut state, false);
            self.slices[si].slice_reset_contexts = reset;
            self.slices[si].slice_coding_mode = coding_mode;
            if coding_mode != 1 && self.colorspace != 0 {
                let by = get_symbol(c, buf, &mut state, false);
                let ry = get_symbol(c, buf, &mut state, false);
                if by as u64 + ry as u64 > 4 {
                }
                self.slices[si].slice_rct_by_coef = by;
                self.slices[si].slice_rct_ry_coef = ry;
            }
            if self.combined_version >= 0x40004 {
                let remap = get_symbol(c, buf, &mut state, false);
                if remap > 2 || (remap != 0 && self.flt == 0) {
                }
                self.slices[si].remap = remap;
            }
        }
        if self.bits_per_raw == 32 && self.slices[si].remap == 0 {
        }
        Ok(())
    }
}

const FF_LOG2_RUN: [i32; 41] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24];

impl Ffv1Decoder {
    fn predict(sample: &[i16], idx: usize, prev_row: &[i16], pidx: usize) -> i32 {
        // sample = current row buffer (offset by 3 in caller via slice), prev_row similarly
        let lt = prev_row[pidx - 1] as i32;
        let t = prev_row[pidx] as i32;
        let l = sample[idx - 1] as i32;
        mid_pred(l, l + t - lt, t)
    }

    fn get_context(&self, quant_table: &[[i16; 256]; 5], src: &[i16], sidx: usize, last: &[i16], lidx: usize, last2: &[i16], l2idx: usize) -> i32 {
        let lt = last[lidx - 1] as i32;
        let t = last[lidx] as i32;
        let rt = last[lidx + 1] as i32;
        let l = src[sidx - 1] as i32;
        if quant_table[3][127] != 0 || quant_table[4][127] != 0 {
            let tt = last2[l2idx] as i32;
            let ll = src[sidx - 2] as i32;
            quant_table[0][((l - lt)) as usize & 255] as i32
                + quant_table[1][((lt - t)) as usize & 255] as i32
                + quant_table[2][((t - rt)) as usize & 255] as i32
                + quant_table[3][((ll - l)) as usize & 255] as i32
                + quant_table[4][((tt - t)) as usize & 255] as i32
        } else {
            quant_table[0][((l - lt)) as usize & 255] as i32
                + quant_table[1][((lt - t)) as usize & 255] as i32
                + quant_table[2][((t - rt)) as usize & 255] as i32
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_line(
        &mut self,
        si: usize,
        c: &mut RangeCoder,
        buf: &[u8],
        gb: &mut GetBitContext,
        w: usize,
        sample: &mut [Vec<i16>],
        plane_index: usize,
        bits: i32,
        ac: i32,
    ) -> Result<(), i32> {
        if bits == 0 {
            for x in 0..w {
                sample[1][x] = 0;
            }
            return Ok(());
        }
        if ac != AC_GOLOMB_RICE {
            if c.overread > 2 {
            }
        } else if gb.bits_left() < 1 {
        }
        let coding_mode = self.slices[si].slice_coding_mode;
        if coding_mode == 1 {
            for x in 0..w {
                let mut v: i32 = 0;
                for _ in 0..bits {
                    let mut st: u8 = 128;
                    v = v + v + c.get_rac(&mut st, buf);
                }
                sample[1][x] = v as i16;
            }
            return Ok(());
        }
        let mut run_count: i32 = 0;
        let mut run_mode: i32 = 0;
        let mut run_index = self.slices[si].run_index;
        let quant_table_index = self.slices[si].planes[plane_index].quant_table_index;
        let mut x: i32 = 0;
        let wi = w as i32;
        while x < wi {
            if x & 1023 == 0 {
                if ac != AC_GOLOMB_RICE {
                    if c.overread > 2 {
                        self.slices[si].run_index = run_index;
                    }
                } else if gb.bits_left() < 1 {
                    self.slices[si].run_index = run_index;
                }
            }
            let context_raw = {
                let qt = &self.quant_tables[quant_table_index as usize];
                // sample[0] = previous row buffer, sample[1] = current row buffer; both offset by +3 via caller slices
                self.get_context(qt, &sample[1].clone(), (x + 3) as usize, &sample[0].clone(), (x + 3) as usize, &sample[1].clone(), (x + 3) as usize)
            };
            let (context, sign) = if context_raw < 0 { (-context_raw, 1) } else { (context_raw, 0) };
            if std::env::var_os("FFDBG").is_some() && x < 2 && plane_index == 1 {
            }
            let cc = self.slices[si].planes[plane_index].context_count;
            if context >= cc {
            }
            let mut diff: i32;
            if ac != AC_GOLOMB_RICE {
                let p = &mut self.slices[si].planes[plane_index];
                if p.state.is_empty() {
                    p.state = vec![128u8; cc.max(0) as usize * CONTEXT_SIZE];
                }
                let base = context as usize * CONTEXT_SIZE;
                let mut st = [0u8; 32];
                st.copy_from_slice(&p.state[base..base + 32]);
                diff = get_symbol_inline(c, buf, &mut st, true);
                p.state[base..base + 32].copy_from_slice(&st);
                if diff < 0 {
                }
            } else {
                if context == 0 && run_mode == 0 {
                    run_mode = 1;
                }
                if run_mode != 0 {
                    if run_count == 0 && run_mode == 1 {
                        if gb.get_bits1() != 0 {
                            run_count = 1 << FF_LOG2_RUN[run_index as usize];
                            if x + run_count <= wi && run_index < 31 {
                                run_index += 1;
                            }
                        } else {
                            if FF_LOG2_RUN[run_index as usize] != 0 {
                                run_count = gb.get_bits(FF_LOG2_RUN[run_index as usize]) as i32;
                            } else {
                                run_count = 0;
                            }
                            if run_index != 0 {
                                run_index -= 1;
                            }
                            run_mode = 2;
                        }
                    }
                    if sample[1][(x - 1 + 3) as usize] == sample[0][(x - 1 + 3) as usize] {
                        while run_count > 1 && wi - x > 1 {
                            sample[1][(x + 3) as usize] = sample[0][(x + 3) as usize];
                            x += 1;
                            run_count -= 1;
                        }
                    } else {
                        while run_count > 1 && wi - x > 1 {
                            let pred = {
                                let cur = sample[1].clone();
                                let prev = sample[0].clone();
                                Self::predict(&cur, (x + 3) as usize, &prev, (x + 3) as usize)
                            };
                            sample[1][(x + 3) as usize] = pred as i16;
                            x += 1;
                            run_count -= 1;
                        }
                    }
                    run_count -= 1;
                    if run_count < 0 {
                        run_mode = 0;
                        run_count = 0;
                        let st = &mut self.slices[si].planes[plane_index].vlc_state[context as usize];
                        diff = get_vlc_symbol(gb, st, bits);
                        if diff >= 0 {
                            diff += 1;
                        }
                    } else {
                        diff = 0;
                    }
                } else {
                    let st = &mut self.slices[si].planes[plane_index].vlc_state[context as usize];
                    diff = get_vlc_symbol(gb, st, bits);
                }
            }
            if std::env::var_os("FFDBG2").is_some() && x < 6 && plane_index == 0 && self.slices[si].cur_y >= 1 && self.slices[si].cur_y <= 2 {
            }
            if sign != 0 {
                diff = diff.wrapping_neg();
            }
            let pred = {
                let cur = sample[1].clone();
                let prev = sample[0].clone();
                Self::predict(&cur, (x + 3) as usize, &prev, (x + 3) as usize)
            };
            let v = (pred as u32).wrapping_add(diff as u32);
            let v = if bits >= 32 { v as i32 } else { (v & ((1u32 << bits) - 1)) as i32 };
            sample[1][(x + 3) as usize] = v as i16;
            x += 1;
        }
        self.slices[si].run_index = run_index;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_plane(
        &mut self,
        si: usize,
        c: &mut RangeCoder,
        buf: &[u8],
        gb: &mut GetBitContext,
        out: &mut [u8],
        out_off: usize,
        w: usize,
        h: usize,
        stride: usize,
        plane_index: usize,
        remap_index: usize,
        pixel_stride: usize,
        ac: i32,
    ) -> Result<(), i32> {
        let bits_raw = self.bits_per_raw;
        let (bits, mask): (i32, i32) = if self.slices[si].remap != 0 {
            let cnt = self.slices[si].remap_count[remap_index];
            let b = ceil_log2_i32(cnt.max(1));
            (b, (1 << b) - 1)
        } else {
            (bits_raw, 0)
        };
        let mut sample: [Vec<i16>; 2] = [vec![0i16; w + 6], vec![0i16; w + 6]];
        self.slices[si].run_index = 0;
        for y in 0..h {
            self.slices[si].cur_y = y as i32;
            if y > 0 {
                sample.swap(0, 1);
            }
            sample[1][2] = sample[0][3];
            sample[0][w + 3] = sample[0][w + 2];
            if bits_raw <= 8 {
                self.decode_line(si, c, buf, gb, w, &mut sample, plane_index, 8, ac)?;
                if self.slices[si].remap != 0 {
                    for x in 0..w {
                        sample[1][x + 3] = self.slices[si].fltmap[remap_index][(sample[1][x + 3] as usize) & mask as usize];
                    }
                }
                for x in 0..w {
                    out[out_off + y * stride + x * pixel_stride] = sample[1][x + 3] as u8;
                }
            } else {
                self.decode_line(si, c, buf, gb, w, &mut sample, plane_index, bits, ac)?;
                if self.slices[si].remap != 0 {
                    for x in 0..w {
                        let v = self.slices[si].fltmap[remap_index][(sample[1][x + 3] as usize) & mask as usize];
                        if self.packed_at_lsb || bits_raw == 16 {
                            let o = out_off + y * stride + x * pixel_stride * 2;
                            out[o..o + 2].copy_from_slice(&(v as u16).to_le_bytes());
                        } else {
                            let vv = ((v << (16 - bits_raw)) | (v >> (2 * bits_raw - 16))) as u16;
                            let o = out_off + y * stride + x * pixel_stride * 2;
                            out[o..o + 2].copy_from_slice(&vv.to_le_bytes());
                        }
                    }
                } else if self.packed_at_lsb || bits_raw == 16 {
                    for x in 0..w {
                        let o = out_off + y * stride + x * pixel_stride * 2;
                        out[o..o + 2].copy_from_slice(&(sample[1][x + 3] as u16).to_le_bytes());
                    }
                } else {
                    for x in 0..w {
                        let v = ((sample[1][x + 3] as u16) << (16 - bits_raw)) | ((sample[1][x + 3] as u32 >> (2 * bits_raw - 16)) as u16);
                        let o = out_off + y * stride + x * pixel_stride * 2;
                        out[o..o + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            if std::env::var_os("FFDBG").is_some() && plane_index == 0 {
                let row: Vec<i16> = sample[1][3..3 + w.min(16)].to_vec();
            }
            // buffers ping-pong via swap at top of next iteration (stale content preserved)
        }
        Ok(())
    }

    fn decode_rgb_frame(
        &mut self,
        si: usize,
        c: &mut RangeCoder,
        buf: &[u8],
        gb: &mut GetBitContext,
        outs: &mut [&mut [u8]],
        out_offs: &[usize],
        w: usize,
        h: usize,
        strides: &[usize; 4],
    ) -> Result<(), i32> {
        let ac = if self.slices[si].slice_coding_mode == 1 { 1 } else { self.ac };
        let mut bits = [0i32; 4];
        let mut offset = 0i32;
        let mut mask = [0i32; 4];
        self.compute_bits(si, &mut bits, &mut offset, &mut mask);
        let transparency = self.transparency;
        let mut sample: [[Vec<i16>; 2]; 4] = Default::default();
        for x in 0..4 {
            sample[x][0] = vec![0i16; w + 6];
            sample[x][1] = vec![0i16; w + 6];
        }
        self.slices[si].run_index = 0;
        let lbd = self.bits_per_raw <= 8;
        for y in 0..h {
            for p in 0..3 + transparency as usize {
                // rotate
                sample[p].swap(0, 1);
                sample[p][1][2] = sample[p][0][3];
                sample[p][0][w + 3] = sample[p][0][w + 2];
                let b = if bits[p] == 9 { 9 } else { bits[p] };
                let plane_index = (p + 1) / 2;
                self.decode_line(si, c, buf, gb, w, &mut sample[p], plane_index, b, ac)?;
            }
            let by_coef = self.slices[si].slice_rct_by_coef;
            let ry_coef = self.slices[si].slice_rct_ry_coef;
            for x in 0..w {
                let mut g = sample[0][1][x + 3] as i32;
                let mut b = sample[1][1][x + 3] as i32;
                let mut r = sample[2][1][x + 3] as i32;
                let a = sample[3][1][x + 3] as i32;
                if self.slices[si].slice_coding_mode != 1 {
                    b -= offset;
                    r -= offset;
                    g -= (b * by_coef + r * ry_coef) >> 2;
                    b += g;
                    r += g;
                }
                if self.slices[si].remap != 0 {
                    g = self.slices[si].fltmap[0][(g as usize) & mask[0] as usize] as i32;
                    b = self.slices[si].fltmap[1][(b as usize) & mask[1] as usize] as i32;
                    r = self.slices[si].fltmap[2][(r as usize) & mask[2] as usize] as i32;
                }
                if lbd {
                    let o = out_offs[0] + y * strides[0] + x * 4;
                    let v = (b as u32 & 0xFF) | (((g as u32) & 0xFF) << 8) | (((r as u32) & 0xFF) << 16) | (((a as u32) & 0xFF) << 24);
                    outs[0][o..o + 4].copy_from_slice(&v.to_le_bytes());
                } else if self.use32bit {
                    return Err(-mktag(b'P', b'A', b'W', b'E'));
                } else if transparency != 0 {
                    let o0 = out_offs[0] + y * strides[0] + x * 2;
                    outs[0][o0..o0 + 2].copy_from_slice(&(g as u16).to_le_bytes());
                    let o1 = out_offs[1] + y * strides[1] + x * 2;
                    outs[1][o1..o1 + 2].copy_from_slice(&(b as u16).to_le_bytes());
                    let o2 = out_offs[2] + y * strides[2] + x * 2;
                    outs[2][o2..o2 + 2].copy_from_slice(&(r as u16).to_le_bytes());
                    let o3 = out_offs[3] + y * strides[3] + x * 2;
                    outs[3][o3..o3 + 2].copy_from_slice(&(a as u16).to_le_bytes());
                } else {
                    let o0 = out_offs[0] + y * strides[0] + x * 2;
                    outs[0][o0..o0 + 2].copy_from_slice(&(b as u16).to_le_bytes());
                    let o1 = out_offs[1] + y * strides[1] + x * 2;
                    outs[1][o1..o1 + 2].copy_from_slice(&(g as u16).to_le_bytes());
                    let o2 = out_offs[2] + y * strides[2] + x * 2;
                    outs[2][o2..o2 + 2].copy_from_slice(&(r as u16).to_le_bytes());
                }
            }
        }
        Ok(())
    }

    fn compute_bits(&mut self, si: usize, bits: &mut [i32; 4], offset: &mut i32, mask: &mut [i32; 4]) {
        if self.slices[si].remap == 0 {
            let v = 1 << (if self.bits_per_raw > 0 { self.bits_per_raw } else { 8 });
            self.slices[si].remap_count = [v, v, v, v];
        }
        let rc = self.slices[si].remap_count;
        for p in 0..3 + self.transparency as usize + self.bayer as usize {
            bits[p] = ceil_log2_i32(rc[p].max(1));
            mask[p] = (1 << bits[p]) - 1;
        }
        if self.slices[si].slice_coding_mode == 0 {
            *offset = rc[0];
            bits[0] = ceil_log2_i32(rc[0].max(rc[1]).max(rc[2]));
            bits[1] = ceil_log2_i32(rc[0] + rc[1]);
            bits[2] = ceil_log2_i32(rc[0] + rc[2]);
            if self.bayer {
                bits[3] = ceil_log2_i32(rc[0] + rc[3]);
            }
            if self.combined_version < 0x40008 {
                bits[0] += 1;
                if self.transparency != 0 {
                    bits[3] += 1;
                }
            }
        }
    }
}

fn ceil_log2_i32(v: i32) -> i32 {
    if v <= 1 {
        0
    } else {
        32 - (v - 1).leading_zeros() as i32
    }
}

impl Ffv1Decoder {
    fn decode_slice(
        &mut self,
        si: usize,
        c: &mut RangeCoder,
        buf: &[u8],
        planes: &mut [Vec<u8>],
        strides: &mut [usize; 4],
        frame_flags: &mut i32,
        is_key: bool,
    ) -> Result<(), i32> {
        let ac = if self.ac != 0 || self.slices[si].slice_coding_mode == 1 { self.ac } else { 0 };
        self.slices[si].slice_rct_by_coef = 1;
        self.slices[si].slice_rct_ry_coef = 1;
        if self.version > 2 {
            self.init_slice_state(si);
            self.decode_slice_header(si, c, buf, frame_flags)?;
            if std::env::var_os("FFDBG").is_some() {
                let sc = &self.slices[si];
                eprintln!("SLICEHDR si={} x={} y={} w={} h={} mode={} cpos={} low={} range={}", si, sc.slice_x, sc.slice_y, sc.slice_width, sc.slice_height, sc.slice_coding_mode, c.pos, c.low, c.range);
            }
        }
        self.init_slice_state(si);
        if is_key || self.slices[si].slice_reset_contexts {
            self.clear_slice_state(si);
        } else if self.slices[si].slice_damaged {
        }
        let width = self.slices[si].slice_width;
        let height = self.slices[si].slice_height;
        let x = self.slices[si].slice_x;
        let y = self.slices[si].slice_y;
        if self.slices[si].remap != 0 {
            self.decode_remap(si, c, buf)?;
        }
        let mut gb = GetBitContext::init_get_bits(&buf[c.pos.min(buf.len())..]);
        if ac == AC_GOLOMB_RICE {
            if self.combined_version >= 0x30002 {
                let mut keystate: u8 = 129;
                c.get_rac(&mut keystate, buf);
            }
            let ac_byte_count = if self.version > 2 || (x == 0 && y == 0) {
                (c.pos as i64 - 1).max(0) as usize
            } else {
                0
            };
            gb = GetBitContext::init_get_bits(&buf[ac_byte_count.min(buf.len())..]);
            if std::env::var_os("FFDBG").is_some() { eprintln!("GRICE si={} acb={} cpos={} buflen={}", si, ac_byte_count, c.pos, buf.len()); }
        }
        let ps = if self.bits_per_raw > 8 || self.pix_fmt >= 118 { 2 } else { 1 };
        if self.colorspace == 0 && (self.chroma_planes != 0 || self.transparency == 0) {
            let chroma_w = ceil_rshift(width, self.chroma_h_shift);
            let chroma_h = ceil_rshift(height, self.chroma_v_shift);
            let cx = x >> self.chroma_h_shift;
            let cy = y >> self.chroma_v_shift;
            self.decode_plane(si, c, buf, &mut gb, &mut planes[0], (ps * x as usize) + (y as usize) * strides[0], width as usize, height as usize, strides[0], 0, 0, 1, ac)?;
            if self.chroma_planes != 0 {
                self.decode_plane(si, c, buf, &mut gb, &mut planes[1], (ps * cx as usize) + (cy as usize) * strides[1], chroma_w, chroma_h, strides[1], 1, 1, 1, ac)?;
                self.decode_plane(si, c, buf, &mut gb, &mut planes[2], (ps * cx as usize) + (cy as usize) * strides[2], chroma_w, chroma_h, strides[2], 1, 2, 1, ac)?;
            }
            if self.transparency != 0 {
                let pi = if self.version >= 4 && self.chroma_planes == 0 { 1 } else { 2 };
                let ri = if self.version >= 4 && self.chroma_planes == 0 { 1 } else { 3 };
                self.decode_plane(si, c, buf, &mut gb, &mut planes[3], (ps * x as usize) + (y as usize) * strides[3], width as usize, height as usize, strides[3], pi, ri, 1, ac)?;
            }
        } else if self.colorspace == 0 {
            self.decode_plane(si, c, buf, &mut gb, &mut planes[0], (ps * x as usize) + (y as usize) * strides[0], width as usize, height as usize, strides[0], 0, 0, 2, ac)?;
            self.decode_plane(si, c, buf, &mut gb, &mut planes[0], (ps * x as usize) + (y as usize) * strides[0] + (ps >> 1), width as usize, height as usize, strides[0], 1, 1, 2, ac)?;
        } else if self.bayer {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        } else if self.use32bit {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        } else {
            let mut outs: Vec<&mut [u8]> = {
                let (a, rest) = planes.split_at_mut(1);
                let (b, rest) = rest.split_at_mut(1);
                let (cc, d) = rest.split_at_mut(1);
                vec![&mut a[0], &mut b[0], &mut cc[0], &mut d[0]]
            };
            let offs = [
                (ps * x as usize) + (y as usize) * strides[0],
                (ps * x as usize) + (y as usize) * strides[1],
                (ps * x as usize) + (y as usize) * strides[2],
                (ps * x as usize) + (y as usize) * strides[3],
            ];
            self.decode_rgb_frame(si, c, buf, &mut gb, &mut outs, &offs, width as usize, height as usize, strides)?;
        }
        Ok(())
    }

    fn decode_remap(&mut self, si: usize, c: &mut RangeCoder, buf: &[u8]) -> Result<(), i32> {
        let end: i64 = (1i64 << self.bits_per_raw) - 1;
        let flip = if self.slices[si].remap == 2 { end >> 1 } else { 0 };
        let nplanes = 1 + 2 * self.chroma_planes + self.transparency;
        for p in 0..nplanes as usize {
            let is_chroma = (p == 1 || p == 2) && self.chroma_planes != 0;
            let plane_w = ceil_rshift(self.slices[si].slice_width, if is_chroma { self.chroma_h_shift } else { 0 });
            let plane_h = ceil_rshift(self.slices[si].slice_height, if is_chroma { self.chroma_v_shift } else { 0 });
            let pixel_num = ((plane_w * plane_h) as i64).min(end + 1) as usize;
            let mut state = [[[128u8; 32]; 3]; 2];
            let mul_count = get_symbol(c, buf, &mut state[0][0], false);
            if mul_count > 4096 || mul_count < 0 {
            }
            let mul_count = mul_count as usize;
            let mut mul = vec![-1i32; mul_count + 1];
            mul[mul_count] = 1;
            let mut decode_mul = |c: &mut RangeCoder, st: &mut [u8; 32], i: i64| -> i32 {
                let ndx = ((i * mul_count as i64) >> 32) as usize;
                if mul[ndx] < 0 {
                    mul[ndx] = get_symbol(c, buf, st, false) & 0x3FFFFFFF;
                }
                mul[ndx]
            };
            let mut fltmap = vec![0i16; pixel_num.max(1)];
            let mut j = 0usize;
            let mut lu = 0usize;
            let mut i: i64 = 0;
            let mut current_mul: i32 = 1;
            while i <= end {
                let run = get_symbol_inline(c, buf, &mut state[lu][0], false) as u32;
                let run0 = if lu == 1 { 0 } else { run };
                let mut run1 = if lu == 1 { run } else { 1 };
                i += run0 as i64 * current_mul as i64;
                while run1 > 0 {
                    run1 -= 1;
                    if current_mul > 1 {
                        let delta = get_symbol_inline(c, buf, &mut state[lu][1], true);
                        if delta <= -current_mul || delta > current_mul / 2 {
                        }
                        i += (current_mul - 1 + delta) as i64;
                    }
                    if i - 1 >= end {
                        break;
                    }
                    if j >= pixel_num {
                    }
                    let v = if end <= 0xFFFF {
                        (i ^ if i & 0x8000 == 0 { flip } else { 0 }) as i16
                    } else {
                        (i ^ if i & 0x8000_0000 == 0 { flip } else { 0 }) as i16
                    };
                    fltmap[j] = v;
                    j += 1;
                    i += 1;
                    current_mul = decode_mul(c, &mut state[0][2], i);
                }
                if lu == 1 {
                    i += current_mul as i64;
                }
                if run == 0 {
                    lu ^= 1;
                }
                let _ = &mut state;
            }
            if j == 0 {
            }
            self.slices[si].remap_count[p] = j as i32;
            self.slices[si].fltmap[p] = fltmap;
        }
        Ok(())
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut c = RangeCoder::new(data.len());
        c.init_decoder(data);
        c.build_states((0.05 * (1i64 << 32) as f64) as i32, 256 - 8);
        let mut keystate: u8 = 128;
        let is_key = c.get_rac(&mut keystate, data) != 0;
        if is_key {
            self.read_header(&mut c, data)?;
            self.key_frame_ok = true;
        } else {
            if !self.key_frame_ok {
            }
        }
        if self.ac != AC_GOLOMB_RICE {
            if data.len() < (self.width as usize * self.height as usize) / 1024 {
            }
        }
        // slice splitting by trailers (reverse chain)
        let n = self.slice_count as usize;
        if n == 0 {
        }
        let mut slice_ranges: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut buf_end = data.len();
        for i in (0..n).rev() {
            let v = if i != 0 || self.version > 2 {
                let trailer = 3 + 5 * (self.ec != 0) as usize;
                if trailer > buf_end {
                }
                let size = (((data[buf_end - trailer] as usize) << 16)
                    | ((data[buf_end - trailer + 1] as usize) << 8)
                    | data[buf_end - trailer + 2] as usize)
                    + trailer;
                size
            } else {
                buf_end
            };
            if buf_end < v {
            }
            let pos = if i != 0 { buf_end - v } else { 0 };
            slice_ranges.push((pos, pos + v));
            buf_end -= v;
        }
        slice_ranges.reverse();
        let w = self.width as usize;
        let h = self.height as usize;
        let wide = self.bits_per_raw > 8;
        let chw = ceil_rshift(self.width, self.chroma_h_shift) as usize;
        let chh = ceil_rshift(self.height, self.chroma_v_shift) as usize;
        let bpp = if wide { 2 } else { 1 };
        let packed32 = self.pix_fmt == 118 || self.pix_fmt == 119;
        let p0bytes = if packed32 { w * h * 4 } else { w * h * bpp };
        let mut planes: Vec<Vec<u8>> = vec![
            vec![0u8; p0bytes],
            vec![0u8; chw * chh * bpp],
            vec![0u8; chw * chh * bpp],
            vec![0u8; w * h * bpp],
        ];
        let mut strides = [if packed32 { w * 4 } else { w * bpp }, chw * bpp, chw * bpp, w * bpp];
        let mut frame_flags: i32 = if is_key { 4 } else { 0 };
        // configure custom transitions for range slices
        if self.ac == AC_RANGE_CUSTOM_TAB {
            for j in 1..256 {
                // applied per-slice in decode via c.one_state override below
                let _ = j;
            }
        }
        for i in 0..n {
            let (pos, end) = slice_ranges[i];
            let sbuf = &data[pos..end];
            let mut sc = RangeCoder::new(sbuf.len());
            if i == 0 {
                sc = c.clone();
                sc.end = end;
                sc.start = pos;
                // adjust: c.pos is absolute in data; slice buf for refill uses sbuf indexing — keep absolute buf instead
                self.decode_slice_abs(i, &mut sc, data, pos, end, &mut planes, &mut strides, &mut frame_flags, is_key)?;
            } else {
                sc.init_decoder(sbuf);
                sc.build_states((0.05 * (1i64 << 32) as f64) as i32, 256 - 8);
                self.decode_slice_abs(i, &mut sc, sbuf, 0, sbuf.len(), &mut planes, &mut strides, &mut frame_flags, is_key)?;
            }
        }
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.flags = frame_flags;
        let np = plane_count_of(self.pix_fmt);
        for i in 0..np.min(4) {
            frame.buf[i] = Some(AVBuffer::from_bytes(&planes[i]));
            frame.linesize[i] = strides[i] as i32;
        }
        self.last_frame_planes = planes;
        Ok(frame)
    }

    fn decode_slice_abs(
        &mut self,
        si: usize,
        c: &mut RangeCoder,
        buf: &[u8],
        base: usize,
        _end: usize,
        planes: &mut [Vec<u8>],
        strides: &mut [usize; 4],
        frame_flags: &mut i32,
        is_key: bool,
    ) -> Result<(), i32> {
        // RangeCoder in slice 0 shares absolute positions; for refill we pass the slice buf remapped.
        // Simplify: operate on sub-slice buf[base..] with a fresh coder offset by base.
        if si == 0 && base != 0 {
            let mut c2 = RangeCoder::new(buf.len() - base);
            c2.low = c.low;
            c2.range = c.range;
            c2.pos = c.pos - base;
            c2.start = 0;
            c2.end = buf.len() - base;
            c2.zero_state = c.zero_state;
            c2.one_state = c.one_state;
            c2.overread = c.overread;
            if self.ac == AC_RANGE_CUSTOM_TAB {
                for j in 1..256 {
                    c2.one_state[j] = self.state_transition[j];
                    c2.zero_state[256 - j] = (256i32 - self.state_transition[j] as i32) as u8;
                }
            }
            return self.decode_slice(si, &mut c2, &buf[base..], planes, strides, frame_flags, is_key);
        }
        if self.ac == AC_RANGE_CUSTOM_TAB {
            for j in 1..256 {
                c.one_state[j] = self.state_transition[j];
                c.zero_state[256 - j] = (256i32 - self.state_transition[j] as i32) as u8;
            }
        }
        self.decode_slice(si, c, buf, planes, strides, frame_flags, is_key)
    }
}

fn ceil_rshift(v: i32, shift: i32) -> usize {
    ((v + (1 << shift) - 1) >> shift).max(0) as usize
}

fn plane_count_of(pix_fmt: i32) -> usize {
    // GRAY=1, YA=2, YUV=3, YUVA=4, GBRP=3, GBRAP=4, RGB32=1, 0RGB32=1
    match pix_fmt {
        8 => 1,
        76 => 2,
        5 | 4 | 0 | 7 | 6 => 3,
        79 | 78 | 77 => 4,
        71 | 75 | 135 | 137 => 3,
        111 | 163 | 161 | 226 => 4,
        118 | 119 => 1,
        _ => 3,
    }
}

impl Decoder for Ffv1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        if par.width <= 0 || par.height <= 0 {
        }
        self.extradata = par.extradata.clone();
        if !par.extradata.is_empty() {
            self.read_extra_header(&par.extradata.clone())?;
        }
        if std::env::var_os("FFDBG").is_some() {
            for t in 0..self.quant_table_count.min(2) as usize {
                for r in 0..5 {
                }
            }
        }
        self.init_slice_contexts();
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
                }
                let f = self.decode_frame_inner(pkt.data())?;
                self.queue.push_back(f);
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FFV1
    }
    fn name(&self) -> &'static str {
        "ffv1"
    }
}
