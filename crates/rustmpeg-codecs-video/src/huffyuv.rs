//! Huffyuv decoder — port of `libavcodec/huffyuvdec.c` 8-bit paths
//! (classic v0/v1 tables, v2 contexts, v3 plane modes), plus the C
//! helpers from `huffyuvdsp.c` / `lossless_videodsp.c` it uses.
//! Joint-VLC fast paths are replaced by per-symbol reads (upstream
//! falls back to singles identically). >8 bps returns INVALIDDATA.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, Encoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};

const PRED_LEFT: i32 = 0;
const PRED_PLANE: i32 = 1;
const PRED_MEDIAN: i32 = 2;

fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    let (max2, min2) = if a >= b { (a, b) } else { (b, a) };
    let m = if c >= max2 { max2 } else { c };
    if m >= min2 { m } else { min2 }
}

fn add_left_pred(dst: &mut [u8], src: &[u8], mut acc: i32) -> i32 {
    for i in 0..src.len() {
        acc = acc.wrapping_add(src[i] as i32);
        dst[i] = acc as u8;
    }
    acc
}

fn add_bytes(dst: &mut [u8], src: &[u8]) {
    for i in 0..dst.len() {
        dst[i] = dst[i].wrapping_add(src[i]);
    }
}

fn add_median_pred(dst: &mut [u8], src1: &[u8], diff: &[u8], left: &mut i32, left_top: &mut i32) {
    let mut l = *left as u8;
    let mut lt = *left_top as u8;
    for i in 0..diff.len() {
        l = (mid_pred(l as i32, src1[i] as i32, (l as i32 + src1[i] as i32 - lt as i32) & 0xFF) as u8)
            .wrapping_add(diff[i]);
        lt = src1[i];
        dst[i] = l;
    }
    *left = l as i32;
    *left_top = lt as i32;
}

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
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn peek_u8(&self) -> u8 {
        self.data.get(self.pos).copied().unwrap_or(0)
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }
}

fn read_len_table(dst: &mut [u8], gb: &mut ByteReader, n: usize) -> Result<(), i32> {
    let mut i = 0usize;
    while i < n {
        if gb.left() == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let repeat0 = gb.peek_u8() >> 5;
        let val = gb.get_u8() & 0x1F;
        let mut repeat = repeat0 as usize;
        if repeat == 0 {
            if gb.left() == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            repeat = gb.get_u8() as usize;
        }
        if i + repeat > n {
            return Err(AVERROR_INVALIDDATA);
        }
        while repeat > 0 {
            dst[i] = val;
            i += 1;
            repeat -= 1;
        }
    }
    Ok(())
}

/// Literal port of `ff_huffyuv_generate_bits_table` (huffyuv.c): codes
/// are assigned bottom-up — the tree is built from the deepest level,
/// so longer codes occupy the left subtrees and lengths are mirrored
/// relative to canonical top-down Huffman assignment.
fn generate_bits_table(len: &[u8], codes: &mut [u32], n: usize) -> Result<(), i32> {
    let mut lens = [0i32; 33];
    let mut codes32 = [0u32; 33];
    for i in 0..n {
        lens[len[i] as usize] += 1;
    }
    codes32[32] = 0;
    for i in (1..33).rev() {
        if (lens[i] as u32 + codes32[i]) & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        codes32[i - 1] = (lens[i] as u32 + codes32[i]) >> 1;
    }
    for i in 0..n {
        let l = len[i] as usize;
        if l > 0 {
            codes[i] = codes32[l];
            codes32[l] += 1;
        }
    }
    Ok(())
}

fn vlc_from_len_bits(len: &[u8], bits: &[u32], n: usize) -> Result<VlcTable, i32> {
    // Upstream builds via vlc_init -> ff_vlc_init_sparse with the
    // explicit generated (or classic literal) codes at VLC_BITS=12.
    VlcTable::init_from_codes(12, &len[..n], &bits[..n])
}

fn sign_extend8(v: i32) -> i32 {
    ((v << 24) >> 24)
}

fn generate_joint_tables(ctx: &mut Ctx) -> Result<(), i32> {
    if ctx.bitstream_bpp >= 24 && ctx.version <= 2 {
        // BGR24/BGRA joint-BGR table (vlc[4]) is an encoder-speed path;
        // the singles fallback is bit-identical (upstream note in
        // generate_joint_tables), so leave joint_vlc[0] unset.
        return Ok(());
    }
    let count = 1 + ctx.alpha as usize + 2 * ctx.chroma as usize;
    for p in 0..count {
        let p0 = if ctx.version > 2 { p } else { 0 };
        let mut lens: Vec<u8> = Vec::new();
        let mut codes: Vec<u32> = Vec::new();
        let mut syms: Vec<i32> = Vec::new();
        for y in 0..ctx.vlc_n {
            let len0 = ctx.len_tab[p0][y] as i32;
            let limit = 12 - len0;
            if limit <= 0 || len0 == 0 {
                continue;
            }
            if sign_extend8(y as i32) & ((ctx.vlc_n as i32) - 1) != y as i32 {
                continue;
            }
            for u in 0..ctx.vlc_n {
                let len1 = ctx.len_tab[p][u] as i32;
                if len1 > limit || len1 == 0 {
                    continue;
                }
                if sign_extend8(u as i32) & ((ctx.vlc_n as i32) - 1) != u as i32 {
                    continue;
                }
                lens.push((len0 + len1) as u8);
                codes.push((ctx.bits_tab[p0][y] << len1) + ctx.bits_tab[p][u]);
                syms.push(((y as i32) << 8) + ((u as i32) & 0xFF));
            }
        }
        ctx.joint_vlc[p] = Some(VlcTable::init_sparse(12, &lens, &codes, Some(&syms))?);
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct Ctx {
    version: i32,
    bps: i32,
    n: usize,
    vlc_n: usize,
    bitstream_bpp: i32,
    predictor: i32,
    decorrelate: bool,
    context: bool,
    chroma: bool,
    yuv: bool,
    alpha: bool,
    chroma_h_shift: i32,
    chroma_v_shift: i32,
    interlaced: bool,
    pix_fmt: i32,
    width: i32,
    height: i32,
    yuy2: bool,
    vlc: [Option<VlcTable>; 4],
    joint_vlc: [Option<VlcTable>; 4],
    len_tab: Vec<Vec<u8>>,
    bits_tab: Vec<Vec<u32>>,
    codec_id: i32,
}

pub struct HuffyuvDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    ctx: Option<Ctx>,
    leftover: Vec<u8>,
}

impl Default for HuffyuvDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            ctx: None,
            leftover: Vec::new(),
        }
    }
}

impl HuffyuvDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        let mut d = Self::default();
        if codec_id != 0 {
            d.ctx = Some(Ctx {
                version: 0,
                bps: 8,
                n: 256,
                vlc_n: 256,
                bitstream_bpp: 0,
                predictor: PRED_LEFT,
                decorrelate: false,
                context: false,
                chroma: true,
                yuv: false,
                alpha: false,
                chroma_h_shift: 0,
                chroma_v_shift: 0,
                interlaced: false,
                pix_fmt: -1,
                width: 0,
                height: 0,
                yuy2: false,
                vlc: [None, None, None, None],
                joint_vlc: [None, None, None, None],
                len_tab: vec![Vec::new(); 4],
                bits_tab: vec![Vec::new(); 4],
                codec_id,
            });
        }
        d
    }
}
const CLASSIC_SHIFT_LUMA: [u8; 42] = [
    34, 36, 35, 69, 135, 232, 9, 16, 10, 24, 11, 23, 12, 16, 13, 10,
    14, 8, 15, 8, 16, 8, 17, 20, 16, 10, 207, 206, 205, 236, 11, 8,
    10, 21, 9, 23, 8, 8, 199, 70, 69, 68,
];

const CLASSIC_SHIFT_CHROMA: [u8; 59] = [
    66, 36, 37, 38, 39, 40, 41, 75, 76, 77, 110, 239, 144, 81, 82, 83,
    84, 85, 118, 183, 56, 57, 88, 89, 56, 89, 154, 57, 58, 57, 26, 141,
    57, 56, 58, 57, 58, 57, 184, 119, 214, 245, 116, 83, 82, 49, 80, 79,
    78, 77, 44, 75, 41, 40, 39, 38, 37, 36, 34,
];

const CLASSIC_ADD_LUMA: [u8; 256] = [
    3, 9, 5, 12, 10, 35, 32, 29, 27, 50, 48, 45, 44, 41, 39, 37,
    73, 70, 68, 65, 64, 61, 58, 56, 53, 50, 49, 46, 44, 41, 38, 36,
    68, 65, 63, 61, 58, 55, 53, 51, 48, 46, 45, 43, 41, 39, 38, 36,
    35, 33, 32, 30, 29, 27, 26, 25, 48, 47, 46, 44, 43, 41, 40, 39,
    37, 36, 35, 34, 32, 31, 30, 28, 27, 26, 24, 23, 22, 20, 19, 37,
    35, 34, 33, 31, 30, 29, 27, 26, 24, 23, 21, 20, 18, 17, 15, 29,
    27, 26, 24, 22, 21, 19, 17, 16, 14, 26, 25, 23, 21, 19, 18, 16,
    15, 27, 25, 23, 21, 19, 17, 16, 14, 26, 25, 23, 21, 18, 17, 14,
    12, 17, 19, 13, 4, 9, 2, 11, 1, 7, 8, 0, 16, 3, 14, 6,
    12, 10, 5, 15, 18, 11, 10, 13, 15, 16, 19, 20, 22, 24, 27, 15,
    18, 20, 22, 24, 26, 14, 17, 20, 22, 24, 27, 15, 18, 20, 23, 25,
    28, 16, 19, 22, 25, 28, 32, 36, 21, 25, 29, 33, 38, 42, 45, 49,
    28, 31, 34, 37, 40, 42, 44, 47, 49, 50, 52, 54, 56, 57, 59, 60,
    62, 64, 66, 67, 69, 35, 37, 39, 40, 42, 43, 45, 47, 48, 51, 52,
    54, 55, 57, 59, 60, 62, 63, 66, 67, 69, 71, 72, 38, 40, 42, 43,
    46, 47, 49, 51, 26, 28, 30, 31, 33, 34, 18, 19, 11, 13, 7, 8,
];

const CLASSIC_ADD_CHROMA: [u8; 256] = [
    3, 1, 2, 2, 2, 2, 3, 3, 7, 5, 7, 5, 8, 6, 11, 9,
    7, 13, 11, 10, 9, 8, 7, 5, 9, 7, 6, 4, 7, 5, 8, 7,
    11, 8, 13, 11, 19, 15, 22, 23, 20, 33, 32, 28, 27, 29, 51, 77,
    43, 45, 76, 81, 46, 82, 75, 55, 56, 144, 58, 80, 60, 74, 147, 63,
    143, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 27, 30, 21, 22,
    17, 14, 5, 6, 100, 54, 47, 50, 51, 53, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 4, 117, 118, 92, 94, 121, 122, 3, 124, 103, 2, 1,
    0, 129, 130, 131, 120, 119, 126, 125, 136, 137, 138, 139, 140, 141, 142, 134,
    135, 132, 133, 104, 64, 101, 62, 57, 102, 95, 93, 59, 61, 28, 97, 96,
    52, 49, 48, 29, 32, 25, 24, 46, 23, 98, 45, 44, 43, 20, 42, 41,
    19, 18, 99, 40, 15, 39, 38, 16, 13, 12, 11, 37, 10, 9, 8, 36,
    7, 128, 127, 105, 123, 116, 35, 34, 33, 145, 31, 79, 42, 146, 78, 26,
    83, 48, 49, 50, 44, 47, 26, 31, 30, 18, 17, 19, 21, 24, 25, 13,
    14, 16, 17, 18, 20, 21, 12, 14, 15, 9, 10, 6, 9, 6, 5, 8,
    6, 12, 8, 10, 7, 9, 6, 4, 6, 2, 2, 3, 3, 3, 3, 2,
];


impl HuffyuvDecoder {
    fn read_huffman_tables(&mut self, src: &[u8]) -> Result<usize, i32> {
        let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let mut gb = ByteReader::new(src);
        let count = if ctx.version > 2 {
            1 + ctx.alpha as usize + 2 * ctx.chroma as usize
        } else {
            3
        };
        for i in 0..count {
            let n = ctx.vlc_n;
            let mut len = vec![0u8; n];
            read_len_table(&mut len, &mut gb, n)?;
            let mut bits = vec![0u32; n];
            generate_bits_table(&len, &mut bits, n)?;
            let t = vlc_from_len_bits(&len, &bits, n)?;
            ctx.len_tab[i] = len;
            ctx.bits_tab[i] = bits;
            ctx.vlc[i] = Some(t);
        }
        generate_joint_tables(ctx)?;
        Ok(gb.pos)
    }

    fn read_old_huffman_tables(&mut self) -> Result<(), i32> {
        let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        let mut gb = ByteReader::new(&CLASSIC_SHIFT_LUMA);
        let mut len0 = vec![0u8; 256];
        read_len_table(&mut len0, &mut gb, 256)?;
        let mut gb2 = ByteReader::new(&CLASSIC_SHIFT_CHROMA);
        let mut len1 = vec![0u8; 256];
        read_len_table(&mut len1, &mut gb2, 256)?;
        let bits0: Vec<u32> = CLASSIC_ADD_LUMA.iter().map(|&v| v as u32).collect();
        let mut bits1: Vec<u32> = CLASSIC_ADD_CHROMA.iter().map(|&v| v as u32).collect();
        if ctx.bitstream_bpp >= 24 {
            bits1 = bits0.clone();
            len1 = len0.clone();
        }
        let bits2 = bits1.clone();
        let len2 = len1.clone();
        ctx.len_tab = vec![len0, len1, len2, vec![0; 256]];
        ctx.bits_tab = vec![bits0, bits1, bits2, vec![0; 256]];
        for i in 0..4 {
            let l = ctx.len_tab[i].clone();
            let b = ctx.bits_tab[i].clone();
            ctx.vlc[i] = Some(vlc_from_len_bits(&l, &b, 256)?);
        }
        generate_joint_tables(ctx)
    }

    fn init_from_par(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = par.extradata.clone();
        {
            let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
            ctx.width = par.width;
            ctx.height = par.height;
            ctx.interlaced = par.height > 288;
            if !ed.is_empty() {
                if (par.bits_per_coded_sample & 7) != 0 && par.bits_per_coded_sample != 12 {
                    ctx.version = 1;
                } else if ed.len() > 3 && ed[3] == 0 {
                    ctx.version = 2;
                } else {
                    ctx.version = 3;
                }
            } else {
                ctx.version = 0;
            }
            ctx.bps = 8;
            ctx.n = 256;
            ctx.vlc_n = 256;
            ctx.chroma = true;
            if ctx.version >= 2 {
                if ed.len() < 4 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let method = ed[0];
                ctx.decorrelate = method & 64 != 0;
                ctx.predictor = (method & 63) as i32;
                if ctx.version == 2 {
                    ctx.bitstream_bpp = ed[1] as i32;
                    if ctx.bitstream_bpp == 0 {
                        ctx.bitstream_bpp = par.bits_per_coded_sample & !7;
                    }
                } else {
                    ctx.bps = ((ed[1] >> 4) + 1) as i32;
                    ctx.n = 1usize << ctx.bps;
                    ctx.vlc_n = ctx.n.min(256);
                    ctx.chroma_h_shift = (ed[1] & 3) as i32;
                    ctx.chroma_v_shift = ((ed[1] >> 2) & 3) as i32;
                    ctx.yuv = ed[2] & 1 != 0;
                    ctx.chroma = ed[2] & 3 != 0;
                    ctx.alpha = ed[2] & 4 != 0;
                }
                let interlace = (ed[2] >> 4) & 3;
                ctx.interlaced = match interlace {
                    1 => true,
                    2 => false,
                    _ => ctx.interlaced,
                };
                ctx.context = ed[2] & 0x40 != 0;
            } else {
                match par.bits_per_coded_sample & 7 {
                    1 => {
                        ctx.predictor = PRED_LEFT;
                        ctx.decorrelate = false;
                    }
                    2 => {
                        ctx.predictor = PRED_LEFT;
                        ctx.decorrelate = true;
                    }
                    3 => {
                        ctx.predictor = PRED_PLANE;
                        ctx.decorrelate = par.bits_per_coded_sample >= 24;
                    }
                    4 => {
                        ctx.predictor = PRED_MEDIAN;
                        ctx.decorrelate = false;
                    }
                    _ => {
                        ctx.predictor = PRED_LEFT;
                        ctx.decorrelate = false;
                    }
                }
                ctx.bitstream_bpp = par.bits_per_coded_sample & !7;
                ctx.context = false;
            }
        }
        let version = self.ctx.as_ref().unwrap().version;
        if version >= 2 {
            self.read_huffman_tables(&ed[4..])?;
            if self.ctx.as_ref().unwrap().bps > 8 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            self.read_old_huffman_tables()?;
        }
        let ctx = self.ctx.as_mut().unwrap();
        if ctx.version <= 2 {
            ctx.pix_fmt = match ctx.bitstream_bpp {
                12 => {
                    ctx.yuv = true;
                    AV_PIX_FMT_YUV420P
                }
                16 => {
                    ctx.yuv = true;
                    if ctx.yuy2 {
                        AV_PIX_FMT_YUYV422
                    } else {
                        AV_PIX_FMT_YUV422P
                    }
                }
                // upstream bgr32=1 always: 24bpp -> AV_PIX_FMT_0RGB32 (118)
                24 => AV_PIX_FMT_0RGB,
                32 => {
                    ctx.alpha = true;
                    AV_PIX_FMT_BGRA
                }
                _ => return Err(AVERROR_INVALIDDATA),
            };
            let (hs, vs) = chroma_shifts(ctx.pix_fmt);
            ctx.chroma_h_shift = hs;
            ctx.chroma_v_shift = vs;
        } else {
            let key = ((ctx.chroma as i32) << 10)
                | ((ctx.yuv as i32) << 9)
                | ((ctx.alpha as i32) << 8)
                | ((ctx.bps - 1) << 4)
                | ctx.chroma_h_shift
                | (ctx.chroma_v_shift << 2);
            ctx.pix_fmt = match key {
                0x070 => AV_PIX_FMT_GRAY8,
                0x470 => AV_PIX_FMT_GBRP,
                0x570 => AV_PIX_FMT_GBRAP,
                0x670 => AV_PIX_FMT_YUV444P,
                0x671 => AV_PIX_FMT_YUV422P,
                0x674 => AV_PIX_FMT_YUV440P,
                0x675 => AV_PIX_FMT_YUV420P,
                0x67A => AV_PIX_FMT_YUV410P,
                0x770 => AV_PIX_FMT_YUVA444P,
                0x771 => AV_PIX_FMT_YUVA422P,
                0x775 => AV_PIX_FMT_YUVA420P,
                _ => return Err(AVERROR_INVALIDDATA),
            };
        }
        if (ctx.pix_fmt == AV_PIX_FMT_YUV422P || ctx.pix_fmt == AV_PIX_FMT_YUV420P) && par.width & 1 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ctx.predictor == PRED_MEDIAN && ctx.pix_fmt == AV_PIX_FMT_YUV422P && par.width % 4 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn vlc_raw(&self, gb: &mut GetBitContext, table_idx: usize) -> i32 {
        let ctx = self.ctx.as_ref().unwrap();
        match &ctx.vlc[table_idx] {
            Some(t) => t.get_vlc2(gb, 3),
            None => -1,
        }
    }

    fn read_2pix(&self, gb: &mut GetBitContext, plane: usize) -> (i32, i32) {
        let ctx = self.ctx.as_ref().unwrap();
        let p0 = if ctx.version > 2 { plane } else { 0 };
        if let Some(joint) = &ctx.joint_vlc[plane] {
            if let Some((packed, len)) = joint.decode(gb, 12) {
                return (packed >> 8, packed & 0xFF);
            }
        }
        (self.vlc_raw(gb, p0), self.vlc_raw(gb, plane))
    }

    fn decode_422_row(
        &self,
        gb: &mut GetBitContext,
        ty: &mut [u8],
        tu: &mut [u8],
        tv: &mut [u8],
        count: usize,
    ) {
        // upstream decode_422_bitstream: count is in pixels, /= 2 here.
        for i in 0..count / 2 {
            let (y0, u) = self.read_2pix(gb, 1);
            let (y1, v) = self.read_2pix(gb, 2);
            ty[2 * i] = y0 as u8;
            ty[2 * i + 1] = y1 as u8;
            tu[i] = u as u8;
            tv[i] = v as u8;
        }
    }

    fn decode_plane_row(&self, gb: &mut GetBitContext, temp: &mut [u8], plane: usize, width: usize) {
        let mut i = 0usize;
        while i + 1 < width {
            let (a, b) = self.read_2pix(gb, plane);
            temp[i] = a as u8;
            temp[i + 1] = b as u8;
            i += 2;
        }
        if width & 1 != 0 {
            temp[width - 1] = self.vlc_raw(gb, plane) as u8;
        }
    }

    fn decode_gray_row(&self, gb: &mut GetBitContext, temp: &mut [u8], count: usize) {
        // upstream decode_gray_bitstream: count /= 2.
        for i in 0..count / 2 {
            temp[2 * i] = self.vlc_raw(gb, 0) as u8;
            temp[2 * i + 1] = self.vlc_raw(gb, 0) as u8;
        }
    }

    fn decode_bgr_row(&self, gb: &mut GetBitContext, temp: &mut [u8], count: usize) {
        let ctx = self.ctx.as_ref().unwrap();
        let decorrelate = ctx.decorrelate;
        let with_alpha = ctx.bitstream_bpp == 32;
        for i in 0..count {
            let base = 4 * i;
            if decorrelate {
                let g = self.vlc_raw(gb, 1);
                temp[base + 1] = g as u8; // G
                let bcode = self.vlc_raw(gb, 0);
                temp[base + 0] = bcode.wrapping_add(g) as u8; // B
                let rcode = self.vlc_raw(gb, 2);
                temp[base + 2] = rcode.wrapping_add(g) as u8; // R
            } else {
                temp[base + 0] = self.vlc_raw(gb, 0) as u8; // B
                temp[base + 1] = self.vlc_raw(gb, 1) as u8; // G
                temp[base + 2] = self.vlc_raw(gb, 2) as u8; // R
            }
            if with_alpha {
                temp[base + 3] = self.vlc_raw(gb, 2) as u8; // A
            } else {
                temp[base + 3] = 0;
            }
        }
    }
}

#[derive(Debug, Clone)]
struct PlaneSet {
    planes: Vec<Vec<u8>>,
    strides: Vec<usize>,
    dims: Vec<(usize, usize)>,
}

impl HuffyuvDecoder {
    fn decode_slice_v3(
        &self,
        gb: &mut GetBitContext,
        planes: &mut [Vec<u8>],
        strides: &[usize],
        dims: &[(usize, usize)],
    ) -> Result<(), i32> {
        let ctx = self.ctx.as_ref().unwrap();
        let nplanes = 1 + 2 * ctx.chroma as usize + ctx.alpha as usize;
        let mut temp = vec![0u8; ctx.width as usize + 64];
        for plane in 0..nplanes {
            let (w, h) = dims[plane];
            let stride = strides[plane];
            let fake_stride = if ctx.interlaced { stride * 2 } else { stride };
            match ctx.predictor {
                PRED_LEFT | PRED_PLANE => {
                    let mut left: i32 = 0;
                    for y in 0..h {
                        self.decode_plane_row(gb, &mut temp, plane, w);
                        let row_start = y * stride;
                        left = add_left_pred(&mut planes[plane][row_start..row_start + w], &temp[..w].to_vec(), left);
                        if ctx.predictor == PRED_PLANE && y > ctx.interlaced as usize {
                            let (dst, src) = planes[plane].split_at_mut(row_start);
                            add_bytes(&mut dst[row_start..row_start + w], &src[row_start - fake_stride..row_start - fake_stride + w]);
                        }
                    }
                }
                PRED_MEDIAN => {
                    // first row: left prediction
                    self.decode_plane_row(gb, &mut temp, plane, w);
                    let mut left = add_left_pred(&mut planes[plane][0..w], &temp[..w].to_vec(), 0);
                    let mut y = 1usize;
                    if y >= h {
                        continue;
                    }
                    if ctx.interlaced {
                        self.decode_plane_row(gb, &mut temp, plane, w);
                        left = add_left_pred(&mut planes[plane][stride..stride + w], &temp[..w].to_vec(), left);
                        y += 1;
                        if y >= h {
                            continue;
                        }
                    }
                    let mut lefttop = planes[plane][0] as i32;
                    self.decode_plane_row(gb, &mut temp, plane, w);
                    {
                        // upstream: dst = data + fake_stride, src = data (first row)
                        let src_row: Vec<u8> = planes[plane][..w].to_vec();
                        let diff: Vec<u8> = temp[..w].to_vec();
                        let mut out = vec![0u8; w];
                        add_median_pred(&mut out, &src_row, &diff, &mut left, &mut lefttop);
                        planes[plane][fake_stride..fake_stride + w].copy_from_slice(&out);
                    }
                    y += 1;
                    for yy in y..h {
                        self.decode_plane_row(gb, &mut temp, plane, w);
                        let row_start = yy * stride;
                        let src_row: Vec<u8> = planes[plane][row_start - fake_stride..row_start - fake_stride + w].to_vec();
                        let diff: Vec<u8> = temp[..w].to_vec();
                        let mut out = vec![0u8; w];
                        add_median_pred(&mut out, &src_row, &diff, &mut left, &mut lefttop);
                        planes[plane][row_start..row_start + w].copy_from_slice(&out);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn decode_slice(
        &self,
        gb: &mut GetBitContext,
        planes: &mut [Vec<u8>],
        strides: &[usize],
        dims: &[(usize, usize)],
        y_offset: usize,
        slice_height: usize,
    ) -> Result<(), i32> {
        let ctx = self.ctx.as_ref().unwrap();
        if ctx.version > 2 {
            return self.decode_slice_v3(gb, planes, strides, dims);
        }
        if ctx.bitstream_bpp < 24 {
            return self.decode_slice_422(gb, planes, strides, dims, y_offset, slice_height);
        }
        self.decode_slice_bgr(gb, planes, strides, dims, y_offset, slice_height)
    }

    fn decode_slice_422(
        &self,
        gb: &mut GetBitContext,
        planes: &mut [Vec<u8>],
        strides: &[usize],
        dims: &[(usize, usize)],
        y_offset: usize,
        height: usize,
    ) -> Result<(), i32> {
        let ctx = self.ctx.as_ref().unwrap();
        let width = ctx.width as usize;
        let width2 = width >> 1;
        let fake_ystride = if ctx.interlaced { strides[0] * 2 } else { strides[0] };
        let fake_ustride = if ctx.interlaced { strides[1] * 2 } else { strides[1] };
        let fake_vstride = if ctx.interlaced { strides[2] * 2 } else { strides[2] };
        let mut ty = vec![0u8; width + 64];
        let mut tu = vec![0u8; width2 + 64];
        let mut tv = vec![0u8; width2 + 64];

        if ctx.yuy2 {
            // first pixel bytes then unsupported upstream
            let _ = gb.get_bits(8);
            let _ = gb.get_bits(8);
            let _ = gb.get_bits(8);
            let _ = gb.get_bits(8);
            return Err(rustmpeg_util::AVERROR_PATCHWELCOME);
        }
        let mut leftv = gb.get_bits(8) as i32;
        planes[2][y_offset * strides[2]] = leftv as u8;
        let mut lefty = gb.get_bits(8) as i32;
        planes[0][y_offset * strides[0] + 1] = lefty as u8;
        let mut leftu = gb.get_bits(8) as i32;
        planes[1][y_offset * strides[1]] = leftu as u8;
        planes[0][y_offset * strides[0]] = gb.get_bits(8) as u8;

        if ctx.predictor == PRED_LEFT || ctx.predictor == PRED_PLANE {
            self.decode_422_row(gb, &mut ty, &mut tu, &mut tv, width - 2);
            lefty = add_left_pred(&mut planes[0][y_offset * strides[0] + 2..y_offset * strides[0] + width], &ty[..width - 2].to_vec(), lefty);
            leftu = add_left_pred(&mut planes[1][y_offset * strides[1] + 1..y_offset * strides[1] + width2], &tu[..width2 - 1].to_vec(), leftu);
            leftv = add_left_pred(&mut planes[2][y_offset * strides[2] + 1..y_offset * strides[2] + width2], &tv[..width2 - 1].to_vec(), leftv);

            let mut cy = 1usize;
            let mut y = 1usize;
            while y < height {
                if ctx.bitstream_bpp == 12 {
                    self.decode_gray_row(gb, &mut ty, width);
                    let ydst = (y + y_offset) * strides[0];
                    lefty = add_left_pred(&mut planes[0][ydst..ydst + width], &ty[..width].to_vec(), lefty);
                    if ctx.predictor == PRED_PLANE && y > ctx.interlaced as usize {
                        let (a, b) = planes[0].split_at_mut(ydst);
                        add_bytes(&mut a[ydst..ydst + width], &b[ydst - fake_ystride..ydst - fake_ystride + width]);
                    }
                    y += 1;
                    if y >= height {
                        break;
                    }
                }
                let ydst = (y + y_offset) * strides[0];
                let udst = (cy + y_offset) * strides[1];
                let vdst = (cy + y_offset) * strides[2];
                self.decode_422_row(gb, &mut ty, &mut tu, &mut tv, width);
                lefty = add_left_pred(&mut planes[0][ydst..ydst + width], &ty[..width].to_vec(), lefty);
                leftu = add_left_pred(&mut planes[1][udst..udst + width2], &tu[..width2].to_vec(), leftu);
                leftv = add_left_pred(&mut planes[2][vdst..vdst + width2], &tv[..width2].to_vec(), leftv);
                if ctx.predictor == PRED_PLANE && cy > ctx.interlaced as usize {
                    {
                        let (a, b) = planes[0].split_at_mut(ydst);
                        add_bytes(&mut a[ydst..ydst + width], &b[ydst - fake_ystride..ydst - fake_ystride + width]);
                    }
                    {
                        let (a, b) = planes[1].split_at_mut(udst);
                        add_bytes(&mut a[udst..udst + width2], &b[udst - fake_ustride..udst - fake_ustride + width2]);
                    }
                    {
                        let (a, b) = planes[2].split_at_mut(vdst);
                        add_bytes(&mut a[vdst..vdst + width2], &b[vdst - fake_vstride..vdst - fake_vstride + width2]);
                    }
                }
                y += 1;
                cy += 1;
            }
            return Ok(());
        }

        if ctx.predictor == PRED_MEDIAN {
            self.decode_422_row(gb, &mut ty, &mut tu, &mut tv, width - 2);
            lefty = add_left_pred(&mut planes[0][2..width], &ty[..width - 2].to_vec(), lefty);
            leftu = add_left_pred(&mut planes[1][1..width2], &tu[..width2 - 1].to_vec(), leftu);
            leftv = add_left_pred(&mut planes[2][1..width2], &tv[..width2 - 1].to_vec(), leftv);
            let mut cy = 1usize;
            let mut y = 1usize;
            if y >= height {
                return Ok(());
            }
            if ctx.interlaced {
                self.decode_422_row(gb, &mut ty, &mut tu, &mut tv, width);
                lefty = add_left_pred(&mut planes[0][strides[0]..strides[0] + width], &ty[..width].to_vec(), lefty);
                leftu = add_left_pred(&mut planes[1][strides[2]..strides[2] + width2], &tu[..width2].to_vec(), leftu);
                leftv = add_left_pred(&mut planes[2][strides[1]..strides[1] + width2], &tv[..width2].to_vec(), leftv);
                y += 1;
                cy += 1;
                if y >= height {
                    return Ok(());
                }
            }
            // next 4 pixels left-predicted (row y)
            self.decode_422_row(gb, &mut ty, &mut tu, &mut tv, 4);
            lefty = add_left_pred(&mut planes[0][fake_ystride..fake_ystride + 4], &ty[..4].to_vec(), lefty);
            leftu = add_left_pred(&mut planes[1][fake_ustride..fake_ustride + 2], &tu[..2].to_vec(), leftu);
            leftv = add_left_pred(&mut planes[2][fake_vstride..fake_vstride + 2], &tv[..2].to_vec(), leftv);
            // rest of row y median
            let mut lefttopy = planes[0][3] as i32;
            self.decode_422_row(gb, &mut ty, &mut tu, &mut tv, width - 4);
            {
                let src_row: Vec<u8> = planes[0][4..width].to_vec();
                let diff: Vec<u8> = ty[..width - 4].to_vec();
                let mut out = vec![0u8; width - 4];
                add_median_pred(&mut out, &src_row, &diff, &mut lefty, &mut lefttopy);
                planes[0][fake_ystride + 4..fake_ystride + width].copy_from_slice(&out);
            }
            let mut lefttopu = planes[1][1] as i32;
            let mut lefttopv = planes[2][1] as i32;
            {
                let src_row: Vec<u8> = planes[1][2..width2].to_vec();
                let diff: Vec<u8> = tu[..width2 - 2].to_vec();
                let mut out = vec![0u8; width2 - 2];
                add_median_pred(&mut out, &src_row, &diff, &mut leftu, &mut lefttopu);
                planes[1][fake_ustride + 2..fake_ustride + width2].copy_from_slice(&out);
            }
            {
                let src_row: Vec<u8> = planes[2][2..width2].to_vec();
                let diff: Vec<u8> = tv[..width2 - 2].to_vec();
                let mut out = vec![0u8; width2 - 2];
                add_median_pred(&mut out, &src_row, &diff, &mut leftv, &mut lefttopv);
                planes[2][fake_vstride + 2..fake_vstride + width2].copy_from_slice(&out);
            }
            y += 1;
            cy += 1;
            while y < height {
                if ctx.bitstream_bpp == 12 {
                    while 2 * cy > y {
                        self.decode_gray_row(gb, &mut ty, width);
                        let ydst = y * strides[0];
                        let src_row: Vec<u8> = planes[0][ydst - fake_ystride..ydst - fake_ystride + width].to_vec();
                        let diff: Vec<u8> = ty[..width].to_vec();
                        let mut out = vec![0u8; width];
                        add_median_pred(&mut out, &src_row, &diff, &mut lefty, &mut lefttopy);
                        planes[0][ydst..ydst + width].copy_from_slice(&out);
                        y += 1;
                    }
                    if y >= height {
                        break;
                    }
                }
                self.decode_422_row(gb, &mut ty, &mut tu, &mut tv, width);
                let ydst = y * strides[0];
                let udst = cy * strides[1];
                let vdst = cy * strides[2];
                {
                    let src_row: Vec<u8> = planes[0][ydst - fake_ystride..ydst - fake_ystride + width].to_vec();
                    let diff: Vec<u8> = ty[..width].to_vec();
                    let mut out = vec![0u8; width];
                    add_median_pred(&mut out, &src_row, &diff, &mut lefty, &mut lefttopy);
                    planes[0][ydst..ydst + width].copy_from_slice(&out);
                }
                {
                    let src_row: Vec<u8> = planes[1][udst - fake_ustride..udst - fake_ustride + width2].to_vec();
                    let diff: Vec<u8> = tu[..width2].to_vec();
                    let mut out = vec![0u8; width2];
                    add_median_pred(&mut out, &src_row, &diff, &mut leftu, &mut lefttopu);
                    planes[1][udst..udst + width2].copy_from_slice(&out);
                }
                {
                    let src_row: Vec<u8> = planes[2][vdst - fake_vstride..vdst - fake_vstride + width2].to_vec();
                    let diff: Vec<u8> = tv[..width2].to_vec();
                    let mut out = vec![0u8; width2];
                    add_median_pred(&mut out, &src_row, &diff, &mut leftv, &mut lefttopv);
                    planes[2][vdst..vdst + width2].copy_from_slice(&out);
                }
                y += 1;
                cy += 1;
            }
            return Ok(());
        }
        Ok(())
    }

    fn decode_slice_bgr(
        &self,
        gb: &mut GetBitContext,
        planes: &mut [Vec<u8>],
        strides: &[usize],
        dims: &[(usize, usize)],
        y_offset: usize,
        height: usize,
    ) -> Result<(), i32> {
        let ctx = self.ctx.as_ref().unwrap();
        let width = ctx.width as usize;
        let stride = strides[0];
        let fake_ystride = if ctx.interlaced { stride * 2 } else { stride };
        // BGRA channel indices in temp row: B=0,G=1,R=2,A=3
        let mut left = [0u8; 4];
        let last_line = (y_offset + height - 1) * stride;
        if ctx.bitstream_bpp == 32 {
            left[3] = gb.get_bits(8) as u8;
            planes[0][last_line + 3] = left[3];
            left[2] = gb.get_bits(8) as u8;
            planes[0][last_line + 2] = left[2];
            left[1] = gb.get_bits(8) as u8;
            planes[0][last_line + 1] = left[1];
            left[0] = gb.get_bits(8) as u8;
            planes[0][last_line + 0] = left[0];
        } else {
            left[2] = gb.get_bits(8) as u8;
            planes[0][last_line + 2] = left[2];
            left[1] = gb.get_bits(8) as u8;
            planes[0][last_line + 1] = left[1];
            left[0] = gb.get_bits(8) as u8;
            planes[0][last_line + 0] = left[0];
            left[3] = 255;
            gb.skip_bits(8);
        }
        match ctx.predictor {
            PRED_LEFT | PRED_PLANE => {
                let mut temp = vec![0u8; width * 4 + 64];
                self.decode_bgr_row(gb, &mut temp, width - 1);
                bgr_left_pred(&mut planes[0][last_line + 4..last_line + 4 * width], &temp, width - 1, &mut left);
                // dst slice above is 4*width-4 bytes; bgr_left_pred writes 4*(width-1)
                let mut y = height as i32 - 2;
                while y >= 0 {
                    self.decode_bgr_row(gb, &mut temp, width);
                    let row = (y as usize + y_offset) * stride;
                    bgr_left_pred(&mut planes[0][row..row + 4 * width], &temp, width, &mut left);
                    if ctx.predictor == PRED_PLANE {
                        if ctx.bitstream_bpp != 32 {
                            left[3] = 0;
                        }
                        if y < height as i32 - 1 - ctx.interlaced as i32 {
                            let (a, b) = planes[0].split_at_mut(row + fake_ystride);
                            add_bytes(&mut a[row..row + 4 * width], &b[..4 * width]);
                        }
                    }
                    y -= 1;
                }
            }
            _ => {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        let _ = dims;
        Ok(())
    }
}

fn fake_stride_y(y: usize, fake_stride: usize) -> usize {
    y * fake_stride
}

fn bgr_left_pred(dst: &mut [u8], src: &[u8], w: usize, left: &mut [u8; 4]) {
    let (mut b, mut g, mut r, mut a) = (left[0], left[1], left[2], left[3]);
    for i in 0..w {
        b = b.wrapping_add(src[4 * i]);
        g = g.wrapping_add(src[4 * i + 1]);
        r = r.wrapping_add(src[4 * i + 2]);
        a = a.wrapping_add(src[4 * i + 3]);
        dst[4 * i] = b;
        dst[4 * i + 1] = g;
        dst[4 * i + 2] = r;
        dst[4 * i + 3] = a;
    }
    left[0] = b;
    left[1] = g;
    left[2] = r;
    left[3] = a;
}

impl HuffyuvDecoder {
    fn decode_frame_inner(&mut self, buf_in: &[u8]) -> Result<AVFrame, i32> {
        let ctx = self.ctx.clone().ok_or(AVERROR_INVALIDDATA)?;
        // bswap32 whole packet (upstream bswap_buf on buf_size/4 dwords)
        let mut buf: Vec<u8> = buf_in.to_vec();
        for chunk in buf.chunks_exact_mut(4) {
            chunk.swap(0, 3);
            chunk.swap(1, 2);
        }
        let width = ctx.width as usize;
        let height = ctx.height as usize;
        if buf.len() < (width * height + 7) / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut table_size = 0usize;
        if ctx.context {
            // read_huffman_tables must run on the bswapped buffer; re-read
            // tables from it (upstream reads from bitstream_buffer).
            let before = self.ctx.clone().unwrap();
            let _ = before;
            table_size = self.read_huffman_tables(&buf)?;
        }
        let ctx = self.ctx.clone().unwrap();
        // HYMT slicing
        let is_hymt = ctx.codec_id == AV_CODEC_ID_HYMT;
        let (nb_slices, slice_height, slices_info_offset, hymt_ok) = if is_hymt
            && buf_in.len() > 32
            && u32::from_le_bytes(buf_in[buf_in.len() - 16..buf_in.len() - 12].try_into().unwrap()) == 0
        {
            let so = u32::from_le_bytes(buf_in[buf_in.len() - 4..].try_into().unwrap()) as usize;
            let sh = u32::from_le_bytes(buf_in[buf_in.len() - 8..buf_in.len() - 4].try_into().unwrap()) as i32;
            let ns = u32::from_le_bytes(buf_in[buf_in.len() - 12..buf_in.len() - 8].try_into().unwrap()) as usize;
            if ns * 8 + so > buf_in.len() - 16 || ctx.chroma_v_shift != 0 || sh <= 0 || ns * sh as usize > height {
                return Err(AVERROR_INVALIDDATA);
            }
            (ns, sh as usize, so, true)
        } else {
            (1usize, height, 0usize, false)
        };

        // plane allocation
        let pix_fmt = ctx.pix_fmt;
        let nplanes = match pix_fmt {
            x if x == AV_PIX_FMT_GRAY8 as i32 => 1,
            x if x == AV_PIX_FMT_GBRAP as i32 || x == AV_PIX_FMT_YUVA420P as i32 || x == AV_PIX_FMT_YUVA422P as i32 || x == AV_PIX_FMT_YUVA444P as i32 => 4,
            x if x == AV_PIX_FMT_BGRA as i32 || x == AV_PIX_FMT_0RGB as i32 => 1,
            _ => 3,
        };
        let mut planes: Vec<Vec<u8>> = Vec::new();
        let mut strides: Vec<usize> = Vec::new();
        let mut dims: Vec<(usize, usize)> = Vec::new();
        for i in 0..nplanes {
            let (pw, ph) = plane_dims(pix_fmt, width, height, i);
            let bpp = if pix_fmt == AV_PIX_FMT_BGRA as i32 || pix_fmt == AV_PIX_FMT_0RGB as i32 { 4 } else { 1 };
            planes.push(vec![0u8; pw * ph * bpp]);
            strides.push(pw * bpp);
            dims.push((pw, ph));
        }

        for slice in 0..nb_slices {
            let (y_offset, slice_size, slice_offset) = if hymt_ok {
                let off = u32::from_le_bytes(buf_in[slices_info_offset + slice * 8..slices_info_offset + slice * 8 + 4].try_into().unwrap());
                let size = u32::from_le_bytes(buf_in[slices_info_offset + slice * 8 + 4..slices_info_offset + slice * 8 + 8].try_into().unwrap());
                if off & 3 != 0 || size == 0 || off as usize + size as usize > buf_in.len() {
                    // offset<0 impossible (u32); slice_size<=0 checked
                    return Err(AVERROR_INVALIDDATA);
                }
                let yo = height - (slice + 1) * slice_height;
                (yo, size as usize, off as usize)
            } else {
                (0usize, buf.len(), 0usize)
            };
            if hymt_ok {
                // re-bswap just this slice into buf front (upstream reuses buffer)
                let mut tmp = buf_in[slice_offset..slice_offset + slice_size].to_vec();
                for chunk in tmp.chunks_exact_mut(4) {
                    chunk.swap(0, 3);
                    chunk.swap(1, 2);
                }
                let mut gb = GetBitContext::init_get_bits(&tmp[table_size.min(tmp.len())..]);
                self.decode_slice(&mut gb, &mut planes, &strides, &dims, y_offset, slice_height)?;
            } else {
                let mut gb = GetBitContext::init_get_bits(&buf[table_size..]);
                self.decode_slice(&mut gb, &mut planes, &strides, &dims, y_offset, slice_height)?;
            }
            let _ = slice_size;
        }

        let mut frame = AVFrame::new();
        frame.format = pix_fmt;
        frame.width = ctx.width;
        frame.height = ctx.height;
        frame.time_base = rustmpeg_util::AVRational::new(1, 25);
        for i in 0..nplanes.min(8) {
            frame.linesize[i] = strides[i] as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&planes[i]));
        }
        if ctx.interlaced {
            frame.flags |= 1;
        }
        Ok(frame)
    }
}

fn chroma_shifts(pix_fmt: i32) -> (i32, i32) {
    match pix_fmt {
        x if x == AV_PIX_FMT_YUV420P as i32 || x == AV_PIX_FMT_YUV410P as i32 || x == AV_PIX_FMT_YUVA420P as i32 => (1, 1),
        x if x == AV_PIX_FMT_YUV422P as i32 || x == AV_PIX_FMT_YUVA422P as i32 => (1, 0),
        x if x == AV_PIX_FMT_YUV411P as i32 => (2, 0),
        x if x == AV_PIX_FMT_YUV440P as i32 => (0, 1),
        _ => (0, 0),
    }
}

fn plane_dims(pix_fmt: i32, width: usize, height: usize, plane: usize) -> (usize, usize) {
    // (w,h) in samples for 8-bit formats used here
    let hs = match pix_fmt {
        x if x == AV_PIX_FMT_YUV420P as i32 || x == AV_PIX_FMT_YUV410P as i32 || x == AV_PIX_FMT_YUVA420P as i32 => 1,
        x if x == AV_PIX_FMT_YUV422P as i32 || x == AV_PIX_FMT_YUVA422P as i32 => 1,
        _ => 0,
    };
    let vs = match pix_fmt {
        x if x == AV_PIX_FMT_YUV420P as i32 || x == AV_PIX_FMT_YUV410P as i32 || x == AV_PIX_FMT_YUVA420P as i32 => 1,
        x if x == AV_PIX_FMT_YUV440P as i32 => 0,
        x if x == AV_PIX_FMT_YUV411P as i32 => 2,
        _ => 0,
    };
    if plane == 0 {
        (width, height)
    } else {
        (width >> hs, height >> vs)
    }
}

impl Decoder for HuffyuvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if self.ctx.is_none() {
            self.ctx = Some(Ctx {
                version: 0,
                bps: 8,
                n: 256,
                vlc_n: 256,
                bitstream_bpp: 0,
                predictor: PRED_LEFT,
                decorrelate: false,
                context: false,
                chroma: true,
                yuv: false,
                alpha: false,
                chroma_h_shift: 0,
                chroma_v_shift: 0,
                interlaced: false,
                pix_fmt: -1,
                width: 0,
                height: 0,
                yuy2: false,
                vlc: [None, None, None, None],
                joint_vlc: [None, None, None, None],
                len_tab: vec![Vec::new(); 4],
                bits_tab: vec![Vec::new(); 4],
                codec_id: par.codec_id,
            });
        }
        self.ctx.as_mut().unwrap().codec_id = par.codec_id;
        self.init_from_par(par)?;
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
                let frame = self.decode_frame_inner(pkt.data())?;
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
        self.leftover.clear();
    }

    fn codec_id(&self) -> i32 {
        self.ctx.as_ref().map(|c| c.codec_id).unwrap_or(AV_CODEC_ID_HUFFYUV)
    }

    fn name(&self) -> &'static str {
        match self.codec_id() {
            AV_CODEC_ID_FFVHUFF => "ffvhuff",
            AV_CODEC_ID_HYMT => "hymt",
            _ => "huffyuv",
        }
    }
}

// ===========================================================================
// Huffyuv / FFVHuff encoder — port of libavcodec/huffyuvenc.c together with
// the C reference paths of huffyuvencdsp.c, lossless_videoencdsp.c and
// bswapdsp.c. Two-pass (AV_CODEC_FLAG_PASS1/PASS2) rate control is not
// implemented; everything else follows the C code operation by operation.
// ===========================================================================

const ENC_MAX_VLC_N: usize = 16384;
/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// MSB-first bit writer with `put_bits` semantics. The emitted byte stream
/// is identical to libavcodec's `PutBitContext` for every BUF_BITS width:
/// values are concatenated MSB-first and the tail is zero-padded on flush.
#[derive(Debug, Default)]
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self::default()
    }

    fn put_bits(&mut self, n: u32, v: u32) {
        if n == 0 {
            return;
        }
        debug_assert!(n <= 32);
        let mask = (1u64 << n) - 1;
        self.acc = (self.acc << n) | (u64::from(v) & mask);
        self.nbits += n;
        while self.nbits >= 8 {
            self.nbits -= 8;
            self.out.push((self.acc >> self.nbits) as u8);
        }
        self.acc &= (1u64 << self.nbits) - 1;
    }

    fn bit_count(&self) -> u64 {
        self.out.len() as u64 * 8 + u64::from(self.nbits)
    }

    fn flush(&mut self) {
        if self.nbits > 0 {
            self.out.push((self.acc << (8 - self.nbits)) as u8);
        }
        self.acc = 0;
        self.nbits = 0;
    }
}

/// `bswap_buf` (bswapdsp.c): byte-swap each 32-bit word in place.
fn bswap_words(buf: &mut [u8]) {
    for c in buf.chunks_exact_mut(4) {
        c.swap(0, 3);
        c.swap(1, 2);
    }
}

/// `heap_sift` from libavcodec/huffman.c (min-heap on `.val` only).
fn heap_sift(h: &mut [(u64, i32)], root: usize, size: usize) {
    let mut root = root;
    while root * 2 + 1 < size {
        let mut child = root * 2 + 1;
        if child < size - 1 && h[child].0 > h[child + 1].0 {
            child += 1;
        }
        if h[root].0 > h[child].0 {
            h.swap(root, child);
            root = child;
        } else {
            break;
        }
    }
}

/// `ff_huff_gen_len_table` (libavcodec/huffman.c) — heap Huffman with the
/// exact upstream tie-breaking (strict `>` comparisons, merged node reinserted
/// at the root with `val = INT64_MAX + min1v` wrapping).
pub(crate) fn huff_gen_len_table(dst: &mut [u8], stats: &[u64], skip0: bool) {
    let stats_size = stats.len();
    let mut map: Vec<usize> = Vec::with_capacity(stats_size);
    for i in 0..stats_size {
        dst[i] = 255;
        if stats[i] != 0 || !skip0 {
            map.push(i);
        }
    }
    let size = map.len();
    if size == 0 {
        return;
    }
    // Upstream leaves `up[]` uninitialised for a single symbol; resolve that
    // undefined behaviour deterministically (one-bit code).
    if size == 1 {
        dst[map[0]] = 1;
        return;
    }
    let mut h: Vec<(u64, i32)> = vec![(0, 0); size];
    let mut up: Vec<i32> = vec![0; 2 * size];
    let mut len: Vec<u8> = vec![0; 2 * size];
    let mut offset: u64 = 1;
    loop {
        for i in 0..size {
            h[i] = ((stats[map[i]] << 14) + offset, i as i32);
        }
        for i in (0..size / 2).rev() {
            heap_sift(&mut h, i, size);
        }
        for next in size..size * 2 - 1 {
            let min1v = h[0].0;
            up[h[0].1 as usize] = next as i32;
            h[0].0 = i64::MAX as u64;
            heap_sift(&mut h, 0, size);
            up[h[0].1 as usize] = next as i32;
            h[0].1 = next as i32;
            h[0].0 = h[0].0.wrapping_add(min1v);
            heap_sift(&mut h, 0, size);
        }
        len[2 * size - 2] = 0;
        for i in (size..2 * size - 2).rev() {
            len[i] = len[up[i] as usize].wrapping_add(1);
        }
        let mut i = 0;
        while i < size {
            dst[map[i]] = len[up[i] as usize].wrapping_add(1);
            if dst[map[i]] >= 32 {
                break;
            }
            i += 1;
        }
        if i == size {
            break;
        }
        offset <<= 1;
    }
}

/// `store_table` (huffyuvenc.c): run-length packed code lengths.
fn store_table(len: &[u8], n: usize, buf: &mut Vec<u8>) -> Result<(), i32> {
    let mut i = 0usize;
    while i < n {
        let val = len[i];
        let mut repeat = 0usize;
        while i < n && len[i] == val && repeat < 255 {
            repeat += 1;
            i += 1;
        }
        if val == 0 || val >= 32 || repeat == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if repeat > 7 {
            buf.push(val);
            buf.push(repeat as u8);
        } else {
            buf.push(val | ((repeat as u8) << 5));
        }
    }
    Ok(())
}

#[inline]
fn rd16(buf: &[u8], i: usize) -> u16 {
    u16::from_ne_bytes([buf[2 * i], buf[2 * i + 1]])
}

#[inline]
fn wr16(buf: &mut [u8], i: usize, v: u16) {
    let b = v.to_ne_bytes();
    buf[2 * i] = b[0];
    buf[2 * i + 1] = b[1];
}

/// `diff_bytes` (lossless_videoencdsp.c / huffyuvencdsp.c `diff_int16`):
/// byte-wise (masked sample-wise) subtraction; a negative length is a no-op
/// exactly like the C loops.
fn enc_diff_bytes(dst: &mut [u8], src1: &[u8], src2: &[u8], w: i32) {
    let mut i = 0i32;
    while i < w {
        let k = i as usize;
        dst[k] = src1[k].wrapping_sub(src2[k]);
        i += 1;
    }
}

fn enc_diff_int16(dst: &mut [u8], src1: &[u8], src2: &[u8], mask: u32, w: i32) {
    let mut i = 0i32;
    while i < w {
        let k = i as usize;
        let v = (u32::from(rd16(src1, k)).wrapping_sub(u32::from(rd16(src2, k)))) & mask;
        wr16(dst, k, v as u16);
        i += 1;
    }
}

/// `sub_left_prediction` 8-bit path: first `min(w,32)` samples scalar, the
/// remainder via `diff_bytes` (byte-identical to a full left-difference).
fn enc_sub_left(dst: &mut [u8], src: &[u8], w: usize, mut left: i32) -> i32 {
    let min_width = w.min(32);
    for i in 0..min_width {
        let t = i32::from(src[i]);
        dst[i] = (t - left) as u8;
        left = t;
    }
    if w < 32 {
        return left;
    }
    for i in 32..w {
        dst[i] = src[i].wrapping_sub(src[i - 1]);
    }
    i32::from(src[w - 1])
}

/// `sub_left_prediction` >8 bps path (`diff_int16` with mask).
fn enc_sub_left16(dst: &mut [u8], src: &[u8], w: usize, mut left: i32, mask: u32) -> i32 {
    let min_width = w.min(32);
    for i in 0..min_width {
        let t = i32::from(rd16(src, i));
        wr16(dst, i, (t - left) as u16);
        left = t;
    }
    if w < 32 {
        return left;
    }
    for i in 32..w {
        let v = (u32::from(rd16(src, i)).wrapping_sub(u32::from(rd16(src, i - 1)))) & mask;
        wr16(dst, i, v as u16);
    }
    i32::from(rd16(src, w - 1))
}

/// `sub_median_pred_c`.
fn enc_sub_median(dst: &mut [u8], src1: &[u8], src2: &[u8], w: usize, left: &mut i32, left_top: &mut i32) {
    let mut l = *left as u8;
    let mut lt = *left_top as u8;
    for i in 0..w {
        let pred = mid_pred(
            i32::from(l),
            i32::from(src1[i]),
            (i32::from(l) + i32::from(src1[i]) - i32::from(lt)) & 0xFF,
        );
        lt = src1[i];
        l = src2[i];
        dst[i] = l.wrapping_sub(pred as u8);
    }
    *left = i32::from(l);
    *left_top = i32::from(lt);
}

/// `sub_hfyu_median_pred_int16_c`.
fn enc_sub_median16(
    dst: &mut [u8],
    src1: &[u8],
    src2: &[u8],
    mask: u32,
    w: usize,
    left: &mut i32,
    left_top: &mut i32,
) {
    let mut l = *left as u16;
    let mut lt = *left_top as u16;
    for i in 0..w {
        let s1 = rd16(src1, i);
        let pred = mid_pred(
            i32::from(l),
            i32::from(s1),
            (i32::from(l) + i32::from(s1) - i32::from(lt)) & mask as i32,
        );
        lt = s1;
        l = rd16(src2, i);
        let v = ((i32::from(l) - pred) as u32) & mask;
        wr16(dst, i, v as u16);
    }
    *left = i32::from(l);
    *left_top = i32::from(lt);
}

#[derive(Debug, Clone)]
struct EncCtx {
    predictor: i32,
    context: bool,
    interlaced: bool,
    version: i32,
    bps: i32,
    mask: u32,
    vlc_n: usize,
    alpha: bool,
    chroma: bool,
    chroma_h_shift: i32,
    chroma_v_shift: i32,
    bitstream_bpp: i32,
    width: i32,
    height: i32,
    pix_fmt: i32,
    stats: Vec<Vec<u64>>,
    len: Vec<Vec<u8>>,
    bits: Vec<Vec<u32>>,
    temp: [Vec<u8>; 3],
}

impl EncCtx {
    /// `encode_422_bitstream`.
    fn write_422(&mut self, bw: &mut BitWriter, temp: &[Vec<u8>; 3], offset: usize, count: usize) {
        let count = count / 2;
        for i in 0..count {
            let y0 = temp[0][offset + 2 * i] as usize;
            let y1 = temp[0][offset + 2 * i + 1] as usize;
            let u0 = temp[1][offset / 2 + i] as usize;
            let v0 = temp[2][offset / 2 + i] as usize;
            if self.context {
                self.stats[0][y0] += 1;
            }
            bw.put_bits(u32::from(self.len[0][y0]), self.bits[0][y0]);
            if self.context {
                self.stats[1][u0] += 1;
            }
            bw.put_bits(u32::from(self.len[1][u0]), self.bits[1][u0]);
            if self.context {
                self.stats[0][y1] += 1;
            }
            bw.put_bits(u32::from(self.len[0][y1]), self.bits[0][y1]);
            if self.context {
                self.stats[2][v0] += 1;
            }
            bw.put_bits(u32::from(self.len[2][v0]), self.bits[2][v0]);
        }
    }

    /// `encode_gray_bitstream`.
    fn write_gray(&mut self, bw: &mut BitWriter, temp0: &[u8], count: usize) {
        let count = count / 2;
        for i in 0..count {
            let y0 = temp0[2 * i] as usize;
            let y1 = temp0[2 * i + 1] as usize;
            if self.context {
                self.stats[0][y0] += 1;
                self.stats[0][y1] += 1;
            }
            bw.put_bits(u32::from(self.len[0][y0]), self.bits[0][y0]);
            bw.put_bits(u32::from(self.len[0][y1]), self.bits[0][y1]);
        }
    }

    /// `encode_bgra_bitstream` (planes = 3 for RGB24, 4 for RGB32).
    fn write_bgra(&mut self, bw: &mut BitWriter, temp0: &[u8], count: usize, planes: usize) {
        for i in 0..count {
            let g = temp0[if planes == 3 { 3 * i + 1 } else { 4 * i + 1 }] as usize;
            let b = temp0[if planes == 3 { 3 * i + 2 } else { 4 * i }].wrapping_sub(g as u8)
                as usize;
            let r = temp0[if planes == 3 { 3 * i } else { 4 * i + 2 }].wrapping_sub(g as u8)
                as usize;
            if self.context {
                self.stats[0][b] += 1;
                self.stats[1][g] += 1;
                self.stats[2][r] += 1;
                if planes == 4 {
                    let a = temp0[4 * i + 3] as usize;
                    self.stats[2][a] += 1;
                }
            }
            bw.put_bits(u32::from(self.len[1][g]), self.bits[1][g]);
            bw.put_bits(u32::from(self.len[0][b]), self.bits[0][b]);
            bw.put_bits(u32::from(self.len[2][r]), self.bits[2][r]);
            if planes == 4 {
                let a = temp0[4 * i + 3] as usize;
                bw.put_bits(u32::from(self.len[2][a]), self.bits[2][a]);
            }
        }
    }

    /// `encode_plane_bitstream` for the v3 per-plane modes.
    fn write_plane(&mut self, bw: &mut BitWriter, temp0: &[u8], width: usize, plane: usize) {
        let count = width / 2;
        if self.bps <= 8 {
            for i in 0..count {
                let y0 = temp0[2 * i] as usize;
                let y1 = temp0[2 * i + 1] as usize;
                if self.context {
                    self.stats[plane][y0] += 1;
                    self.stats[plane][y1] += 1;
                }
                bw.put_bits(u32::from(self.len[plane][y0]), self.bits[plane][y0]);
                bw.put_bits(u32::from(self.len[plane][y1]), self.bits[plane][y1]);
            }
            if width & 1 != 0 {
                let y0 = temp0[width - 1] as usize;
                if self.context {
                    self.stats[plane][y0] += 1;
                }
                bw.put_bits(u32::from(self.len[plane][y0]), self.bits[plane][y0]);
            }
        } else if self.bps <= 14 {
            let mask = self.mask;
            for i in 0..count {
                let y0 = (u32::from(rd16(temp0, 2 * i)) & mask) as usize;
                let y1 = (u32::from(rd16(temp0, 2 * i + 1)) & mask) as usize;
                if self.context {
                    self.stats[plane][y0] += 1;
                    self.stats[plane][y1] += 1;
                }
                bw.put_bits(u32::from(self.len[plane][y0]), self.bits[plane][y0]);
                bw.put_bits(u32::from(self.len[plane][y1]), self.bits[plane][y1]);
            }
            if width & 1 != 0 {
                let y0 = (u32::from(rd16(temp0, width - 1)) & mask) as usize;
                if self.context {
                    self.stats[plane][y0] += 1;
                }
                bw.put_bits(u32::from(self.len[plane][y0]), self.bits[plane][y0]);
            }
        } else {
            for i in 0..count {
                let y0 = rd16(temp0, 2 * i) as usize;
                let y1 = rd16(temp0, 2 * i + 1) as usize;
                if self.context {
                    self.stats[plane][y0 >> 2] += 1;
                    self.stats[plane][y1 >> 2] += 1;
                }
                bw.put_bits(u32::from(self.len[plane][y0 >> 2]), self.bits[plane][y0 >> 2]);
                bw.put_bits(2, (y0 & 3) as u32);
                bw.put_bits(u32::from(self.len[plane][y1 >> 2]), self.bits[plane][y1 >> 2]);
                bw.put_bits(2, (y1 & 3) as u32);
            }
            if width & 1 != 0 {
                let y0 = rd16(temp0, width - 1) as usize;
                if self.context {
                    self.stats[plane][y0 >> 2] += 1;
                }
                bw.put_bits(u32::from(self.len[plane][y0 >> 2]), self.bits[plane][y0 >> 2]);
                bw.put_bits(2, (y0 & 3) as u32);
            }
        }
    }
}

/// `store_huffman_tables`: (re)build the code length/code tables from the
/// running statistics and append their packed form to `buf`.
fn enc_store_huffman_tables(
    version: i32,
    alpha: bool,
    chroma: bool,
    vlc_n: usize,
    stats: &[Vec<u64>],
    len: &mut [Vec<u8>],
    bits: &mut [Vec<u32>],
    buf: &mut Vec<u8>,
) -> Result<usize, i32> {
    let count = if version > 2 {
        1 + alpha as usize + 2 * chroma as usize
    } else {
        3
    };
    for i in 0..count {
        huff_gen_len_table(&mut len[i], &stats[i], false);
        generate_bits_table(&len[i], &mut bits[i], vlc_n)?;
        store_table(&len[i], vlc_n, buf)?;
    }
    Ok(buf.len())
}

fn enc_is_v3_pix_fmt(fmt: i32) -> bool {
    fmt == AV_PIX_FMT_YUV444P
        || fmt == AV_PIX_FMT_YUV410P
        || fmt == AV_PIX_FMT_YUV411P
        || fmt == AV_PIX_FMT_YUV440P
        || fmt == AV_PIX_FMT_GBRP
        || fmt == AV_PIX_FMT_GRAY8
        || fmt == AV_PIX_FMT_YUVA420P
        || fmt == AV_PIX_FMT_YUVA422P
        || fmt == AV_PIX_FMT_YUVA444P
        || fmt == AV_PIX_FMT_GBRAP
        || fmt == AV_PIX_FMT_YUV420P10LE
        || fmt == AV_PIX_FMT_YUV422P10LE
        || fmt == AV_PIX_FMT_YUV444P10LE
        || fmt == AV_PIX_FMT_GBRP10LE
        || fmt == AV_PIX_FMT_GBRP10
        || fmt == AV_PIX_FMT_GBRP16LE
        || fmt == AV_PIX_FMT_GRAY16LE
}

/// Huffyuv / FFVHuff encoder (`libavcodec/huffyuvenc.c`).
pub struct HuffyuvEncoder {
    /// Prediction method: 0 = left, 1 = plane, 2 = median (`pred` option).
    pub predictor: i32,
    /// Per-frame Huffman tables (`context` option; ffvhuff only upstream).
    pub context: bool,
    /// Interlaced row pairing (`AV_CODEC_FLAG_INTERLACED_ME`).
    pub interlaced: bool,
    codec_id: i32,
    queue: std::collections::VecDeque<AVPacket>,
    flushed: bool,
    opened: bool,
    ctx: Option<EncCtx>,
    extradata: Vec<u8>,
}

impl HuffyuvEncoder {
    /// Encoder for `codec_id` (`AV_CODEC_ID_HUFFYUV` or `AV_CODEC_ID_FFVHUFF`)
    /// with upstream defaults: left predictor, static tables.
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self::with_options(codec_id, 0, false, false)
    }

    /// Encoder with explicit options (mirrors the `pred` / `context` /
    /// interlaced-flag AVOptions).
    #[must_use]
    pub fn with_options(codec_id: i32, predictor: i32, context: bool, interlaced: bool) -> Self {
        Self {
            predictor,
            context,
            interlaced,
            codec_id,
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            ctx: None,
            extradata: Vec::new(),
        }
    }

    /// Extradata generated by `open` (upstream `avctx->extradata`).
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    /// `encode_init`.
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let pix_fmt = par.format;
        let desc = rustmpeg_util::av_pix_fmt_desc_get(pix_fmt).ok_or(AVERROR_INVALIDDATA)?;
        let width = par.width;
        let height = par.height;
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let predictor = self.predictor;
        if !(0..=2).contains(&predictor) {
            return Err(AVERROR_EINVAL);
        }
        let context = self.context;
        let interlaced = self.interlaced;
        let bps = desc.comp[0].depth;
        if !(1..=16).contains(&bps) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mask = (1u32 << bps) - 1;
        let vlc_n = (1usize << bps).min(ENC_MAX_VLC_N);
        // Upstream reads desc->flags; `av_pix_fmt_flags` carries the same
        // ABI flags (and is authoritative where the descriptor data lags).
        let fmt_flags = av_pix_fmt_flags(pix_fmt);
        let yuv = fmt_flags & AV_PIX_FMT_FLAG_RGB == 0 && desc.nb_components >= 2;
        let chroma = desc.nb_components > 2;
        let alpha = fmt_flags & AV_PIX_FMT_FLAG_ALPHA != 0;
        let planar = fmt_flags & AV_PIX_FMT_FLAG_PLANAR != 0;
        let chroma_h_shift = desc.log2_chroma_w;
        let chroma_v_shift = desc.log2_chroma_h;

        let mut version = 2i32;
        let mut bitstream_bpp = 0i32;
        if pix_fmt == AV_PIX_FMT_YUV420P || pix_fmt == AV_PIX_FMT_YUV422P {
            if width & 1 != 0 {
                return Err(AVERROR_EINVAL);
            }
            bitstream_bpp = if pix_fmt == AV_PIX_FMT_YUV420P { 12 } else { 16 };
        } else if enc_is_v3_pix_fmt(pix_fmt) {
            version = 3;
        } else if pix_fmt == AV_PIX_FMT_BGRA || pix_fmt == AV_PIX_FMT_0RGB {
            bitstream_bpp = 32;
        } else if pix_fmt == AV_PIX_FMT_RGB24 {
            bitstream_bpp = 24;
        } else {
            // Upstream gates this through CODEC_PIXFMTS (av_unreachable).
            return Err(AVERROR_INVALIDDATA);
        }

        let decorrelate = bitstream_bpp >= 24 && !yuv && !planar;

        if bitstream_bpp >= 24 && predictor == PRED_MEDIAN && version <= 2 {
            return Err(AVERROR_EINVAL);
        }
        if predictor == PRED_MEDIAN
            && version <= 2
            && (width < 4 || height < (2 + i32::from(interlaced)) << chroma_v_shift)
        {
            return Err(AVERROR_EINVAL);
        }

        let mut ed = vec![0u8; 4];
        ed[0] = (predictor | (i32::from(decorrelate) << 6)) as u8;
        ed[2] = if interlaced { 0x10 } else { 0x20 };
        if context {
            ed[2] |= 0x40;
        }
        if version < 3 {
            ed[1] = bitstream_bpp as u8;
            ed[3] = 0;
        } else {
            ed[1] = (((bps - 1) << 4) | chroma_h_shift | (chroma_v_shift << 2)) as u8;
            if chroma {
                ed[2] |= if yuv { 1 } else { 2 };
            }
            if alpha {
                ed[2] |= 4;
            }
            ed[3] = 1;
        }

        let mut stats = vec![vec![0u64; vlc_n]; 4];
        for i in 0..4 {
            for j in 0..vlc_n {
                let d = j.min(vlc_n - j) as i64;
                stats[i][j] = 100_000_000u64 / ((d * d + 1) as u64);
            }
        }
        let mut len = vec![vec![0u8; vlc_n]; 4];
        let mut bits = vec![vec![0u32; vlc_n]; 4];

        enc_store_huffman_tables(
            version, alpha, chroma, vlc_n, &stats, &mut len, &mut bits, &mut ed,
        )?;

        if context {
            for i in 0..4 {
                let pels = (i64::from(width) * i64::from(height)) / if i != 0 { 40 } else { 10 };
                for j in 0..vlc_n {
                    let d = j.min(vlc_n - j) as i64;
                    stats[i][j] = (pels / (d * d + 1)) as u64;
                }
            }
        } else {
            for s in stats.iter_mut() {
                s.iter_mut().for_each(|v| *v = 0);
            }
        }

        let temp = [
            vec![0u8; 4 * width as usize + 16],
            vec![0u8; 4 * width as usize + 16],
            vec![0u8; 4 * width as usize + 16],
        ];

        self.ctx = Some(EncCtx {
            predictor,
            context,
            interlaced,
            version,
            bps,
            mask,
            vlc_n,
            alpha,
            chroma,
            chroma_h_shift,
            chroma_v_shift,
            bitstream_bpp,
            width,
            height,
            pix_fmt,
            stats,
            len,
            bits,
            temp,
        });
        self.extradata = ed;
        Ok(())
    }
}

/// Row view of a planar frame (positive linesize required).
fn enc_row8<'a>(frame: &'a AVFrame, plane: usize, y: usize, need: usize) -> Result<&'a [u8], i32> {
    let ls = frame.linesize[plane];
    if ls <= 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let start = y.checked_mul(ls as usize).ok_or(AVERROR_INVALIDDATA)?;
    let data = frame.plane(plane);
    if start.checked_add(need).map_or(true, |e| e > data.len()) {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(&data[start..start + need])
}

/// `sub_left_prediction_bgr32` (start is in pixels; the C caller passes
/// `data + 4` for the first row, i.e. start = 1).
fn enc_sub_left_bgr32(
    dst: &mut [u8],
    row: &[u8],
    start: usize,
    w: usize,
    red: &mut i32,
    green: &mut i32,
    blue: &mut i32,
    alpha: &mut i32,
) {
    let min_width = w.min(8);
    let (mut r, mut g, mut b, mut a) = (*red, *green, *blue, *alpha);
    for i in 0..min_width {
        let idx = (start + i) * 4;
        let rt = i32::from(row[idx + 2]);
        let gt = i32::from(row[idx + 1]);
        let bt = i32::from(row[idx]);
        let at = i32::from(row[idx + 3]);
        dst[i * 4 + 2] = (rt - r) as u8;
        dst[i * 4 + 1] = (gt - g) as u8;
        dst[i * 4] = (bt - b) as u8;
        dst[i * 4 + 3] = (at - a) as u8;
        r = rt;
        g = gt;
        b = bt;
        a = at;
    }
    let src_off = start * 4;
    let wlen = (w * 4) as i32 - 32;
    if wlen > 0 {
        for k in 0..wlen as usize {
            dst[32 + k] = row[src_off + 32 + k].wrapping_sub(row[src_off + 32 + k - 4]);
        }
    }
    let last = (start + w) as isize - 1;
    if last >= 0 {
        let li = last as usize * 4;
        *red = i32::from(row[li + 2]);
        *green = i32::from(row[li + 1]);
        *blue = i32::from(row[li]);
        *alpha = i32::from(row[li + 3]);
    }
}

/// `sub_left_prediction_rgb24` (start in pixels).
fn enc_sub_left_rgb24(
    dst: &mut [u8],
    row: &[u8],
    start: usize,
    w: usize,
    red: &mut i32,
    green: &mut i32,
    blue: &mut i32,
) {
    let min_width = w.min(16);
    let (mut r, mut g, mut b) = (*red, *green, *blue);
    for i in 0..min_width {
        let idx = (start + i) * 3;
        let rt = i32::from(row[idx]);
        let gt = i32::from(row[idx + 1]);
        let bt = i32::from(row[idx + 2]);
        dst[i * 3] = (rt - r) as u8;
        dst[i * 3 + 1] = (gt - g) as u8;
        dst[i * 3 + 2] = (bt - b) as u8;
        r = rt;
        g = gt;
        b = bt;
    }
    let src_off = start * 3;
    let wlen = (w * 3) as i32 - 48;
    if wlen > 0 {
        for k in 0..wlen as usize {
            dst[48 + k] = row[src_off + 48 + k].wrapping_sub(row[src_off + 48 + k - 3]);
        }
    }
    let last = (start + w) as isize - 1;
    if last >= 0 {
        let li = last as usize * 3;
        *red = i32::from(row[li]);
        *green = i32::from(row[li + 1]);
        *blue = i32::from(row[li + 2]);
    }
}

/// `encode_frame` for YUV422P / YUV420P (v2 bitstream_bpp 16 / 12).
fn enc_422(
    ctx: &mut EncCtx,
    frame: &AVFrame,
    bw: &mut BitWriter,
    temp: &mut [Vec<u8>; 3],
) -> Result<(), i32> {
    let width = ctx.width as usize;
    let width2 = width >> 1;
    let height = ctx.height as usize;
    let interlaced = ctx.interlaced;
    let fake_ys = if interlaced { 2usize } else { 1 };

    let r0 = enc_row8(frame, 0, 0, width)?;
    let r1 = enc_row8(frame, 1, 0, width2)?;
    let r2 = enc_row8(frame, 2, 0, width2)?;
    let mut leftv = i32::from(r2[0]);
    bw.put_bits(8, leftv as u32);
    let mut lefty = i32::from(r0[1]);
    bw.put_bits(8, lefty as u32);
    let mut leftu = i32::from(r1[0]);
    bw.put_bits(8, leftu as u32);
    bw.put_bits(8, u32::from(r0[0]));

    lefty = enc_sub_left(&mut temp[0], r0, width, 0);
    leftu = enc_sub_left(&mut temp[1], r1, width2, 0);
    leftv = enc_sub_left(&mut temp[2], r2, width2, 0);

    ctx.write_422(bw, temp, 2, width - 2);

    if ctx.predictor == PRED_MEDIAN {
        let mut lefttopy;
        let mut lefttopu;
        let mut lefttopv;
        let mut cy = 1usize;
        let mut y = 1usize;
        if interlaced {
            lefty = enc_sub_left(&mut temp[0], enc_row8(frame, 0, 1, width)?, width, lefty);
            leftu = enc_sub_left(&mut temp[1], enc_row8(frame, 1, 1, width2)?, width2, leftu);
            leftv = enc_sub_left(&mut temp[2], enc_row8(frame, 2, 1, width2)?, width2, leftv);
            ctx.write_422(bw, temp, 0, width);
            y += 1;
            cy += 1;
        }

        lefty = enc_sub_left(&mut temp[0], enc_row8(frame, 0, y, 4)?, 4, lefty);
        leftu = enc_sub_left(&mut temp[1], enc_row8(frame, 1, cy, 2)?, 2, leftu);
        leftv = enc_sub_left(&mut temp[2], enc_row8(frame, 2, cy, 2)?, 2, leftv);

        ctx.write_422(bw, temp, 0, 4);

        lefttopy = i32::from(enc_row8(frame, 0, 0, width)?[3]);
        lefttopu = i32::from(enc_row8(frame, 1, 0, width2)?[1]);
        lefttopv = i32::from(enc_row8(frame, 2, 0, width2)?[1]);

        {
            let s1 = enc_row8(frame, 0, 0, width)?;
            let s2 = enc_row8(frame, 0, y, width)?;
            enc_sub_median(&mut temp[0], &s1[4..], &s2[4..], width - 4, &mut lefty, &mut lefttopy);
        }
        {
            let s1 = enc_row8(frame, 1, 0, width2)?;
            let s2 = enc_row8(frame, 1, cy, width2)?;
            enc_sub_median(&mut temp[1], &s1[2..], &s2[2..], width2 - 2, &mut leftu, &mut lefttopu);
        }
        {
            let s1 = enc_row8(frame, 2, 0, width2)?;
            let s2 = enc_row8(frame, 2, cy, width2)?;
            enc_sub_median(&mut temp[2], &s1[2..], &s2[2..], width2 - 2, &mut leftv, &mut lefttopv);
        }
        ctx.write_422(bw, temp, 0, width - 4);
        y += 1;
        cy += 1;

        while y < height {
            if ctx.bitstream_bpp == 12 {
                while 2 * cy > y {
                    let ydst = enc_row8(frame, 0, y, width)?;
                    if y >= fake_ys {
                        let prev = enc_row8(frame, 0, y - fake_ys, width)?;
                        enc_sub_median(&mut temp[0], prev, ydst, width, &mut lefty, &mut lefttopy);
                    }
                    ctx.write_gray(bw, &temp[0], width);
                    y += 1;
                }
                if y >= height {
                    break;
                }
            }
            let ydst = enc_row8(frame, 0, y, width)?;
            let udst = enc_row8(frame, 1, cy, width2)?;
            let vdst = enc_row8(frame, 2, cy, width2)?;
            let yprev = enc_row8(frame, 0, y - fake_ys, width)?;
            let uprev = enc_row8(frame, 1, cy - fake_ys, width2)?;
            let vprev = enc_row8(frame, 2, cy - fake_ys, width2)?;
            enc_sub_median(&mut temp[0], yprev, ydst, width, &mut lefty, &mut lefttopy);
            enc_sub_median(&mut temp[1], uprev, udst, width2, &mut leftu, &mut lefttopu);
            enc_sub_median(&mut temp[2], vprev, vdst, width2, &mut leftv, &mut lefttopv);
            ctx.write_422(bw, temp, 0, width);
            y += 1;
            cy += 1;
        }
    } else {
        let mut y = 1usize;
        let mut cy = 1usize;
        while y < height {
            if ctx.bitstream_bpp == 12 {
                let ydst = enc_row8(frame, 0, y, width)?;
                if ctx.predictor == PRED_PLANE && (interlaced as usize) < y {
                    let prev = enc_row8(frame, 0, y - fake_ys, width)?;
                    enc_diff_bytes(&mut temp[1], ydst, prev, width as i32);
                    let src = temp[1].clone();
                    lefty = enc_sub_left(&mut temp[0], &src, width, lefty);
                } else {
                    lefty = enc_sub_left(&mut temp[0], ydst, width, lefty);
                }
                ctx.write_gray(bw, &temp[0], width);
                y += 1;
                if y >= height {
                    break;
                }
            }
            let ydst = enc_row8(frame, 0, y, width)?;
            let udst = enc_row8(frame, 1, cy, width2)?;
            let vdst = enc_row8(frame, 2, cy, width2)?;
            if ctx.predictor == PRED_PLANE && (interlaced as usize) < cy {
                let yprev = enc_row8(frame, 0, y - fake_ys, width)?;
                let uprev = enc_row8(frame, 1, cy - fake_ys, width2)?;
                let vprev = enc_row8(frame, 2, cy - fake_ys, width2)?;
                enc_diff_bytes(&mut temp[1], ydst, yprev, width as i32);
                enc_diff_bytes(&mut temp[2], udst, uprev, width2 as i32);
                {
                    let (t2a, t2b) = temp[2].split_at_mut(width2);
                    enc_diff_bytes(t2b, vdst, vprev, width2 as i32);
                    let _ = t2a;
                }
                {
                    let [t0, t1, t2] = temp;
                    lefty = enc_sub_left(t0, t1, width, lefty);
                    leftu = enc_sub_left(t1, t2, width2, leftu);
                    let (t2a, t2b) = t2.split_at_mut(width2);
                    leftv = enc_sub_left(t2a, t2b, width2, leftv);
                }
            } else {
                let [t0, t1, t2] = temp;
                lefty = enc_sub_left(t0, ydst, width, lefty);
                leftu = enc_sub_left(t1, udst, width2, leftu);
                leftv = enc_sub_left(t2, vdst, width2, leftv);
            }
            ctx.write_422(bw, temp, 0, width);
            y += 1;
            cy += 1;
        }
    }
    Ok(())
}

/// `encode_frame` for version 3 planar formats (`encode_plane_bitstream`).
fn enc_planes(
    ctx: &mut EncCtx,
    frame: &AVFrame,
    bw: &mut BitWriter,
    temp: &mut [Vec<u8>; 3],
) -> Result<(), i32> {
    let width = ctx.width as usize;
    let height = ctx.height as usize;
    let interlaced = ctx.interlaced;
    let fake_s = if interlaced { 2usize } else { 1 };
    let bps = ctx.bps;
    let mask = ctx.mask;
    let nplanes = 1 + 2 * usize::from(ctx.chroma) + usize::from(ctx.alpha);
    for plane in 0..nplanes {
        let mut w = width;
        let mut h = height;
        if ctx.chroma && (plane == 1 || plane == 2) {
            w >>= ctx.chroma_h_shift;
            h >>= ctx.chroma_v_shift;
        }
        let wb = if bps > 8 { 2 * w } else { w };
        let mut left = if bps <= 8 {
            enc_sub_left(&mut temp[0], enc_row8(frame, plane, 0, wb)?, w, 0)
        } else {
            enc_sub_left16(&mut temp[0], enc_row8(frame, plane, 0, wb)?, w, 0, mask)
        };
        ctx.write_plane(bw, &temp[0], w, plane);

        if ctx.predictor == PRED_MEDIAN {
            let mut y = 1usize;
            if interlaced && h > 1 {
                left = if bps <= 8 {
                    enc_sub_left(&mut temp[0], enc_row8(frame, plane, 1, wb)?, w, left)
                } else {
                    enc_sub_left16(&mut temp[0], enc_row8(frame, plane, 1, wb)?, w, left, mask)
                };
                ctx.write_plane(bw, &temp[0], w, plane);
                y += 1;
            }
            let row0 = enc_row8(frame, plane, 0, wb)?;
            let mut lefttop = if bps <= 8 {
                i32::from(row0[0])
            } else {
                i32::from(rd16(row0, 0)) & 0xFF
            };
            while y < h {
                let dst = enc_row8(frame, plane, y, wb)?;
                let prev = enc_row8(frame, plane, y - fake_s, wb)?;
                if bps <= 8 {
                    enc_sub_median(&mut temp[0], prev, dst, w, &mut left, &mut lefttop);
                } else {
                    enc_sub_median16(&mut temp[0], prev, dst, mask, w, &mut left, &mut lefttop);
                }
                ctx.write_plane(bw, &temp[0], w, plane);
                y += 1;
            }
        } else {
            for y in 1..h {
                let dst = enc_row8(frame, plane, y, wb)?;
                if ctx.predictor == PRED_PLANE && (interlaced as usize) < y {
                    let prev = enc_row8(frame, plane, y - fake_s, wb)?;
                    if bps <= 8 {
                        enc_diff_bytes(&mut temp[1], dst, prev, w as i32);
                        let src = temp[1].clone();
                        left = enc_sub_left(&mut temp[0], &src, w, left);
                    } else {
                        enc_diff_int16(&mut temp[1], dst, prev, mask, w as i32);
                        let src = temp[1].clone();
                        left = enc_sub_left16(&mut temp[0], &src, w, left, mask);
                    }
                } else if bps <= 8 {
                    left = enc_sub_left(&mut temp[0], dst, w, left);
                } else {
                    left = enc_sub_left16(&mut temp[0], dst, w, left, mask);
                }
                ctx.write_plane(bw, &temp[0], w, plane);
            }
        }
    }
    Ok(())
}

/// `encode_frame` for AV_PIX_FMT_RGB32 (BGRA / 0RGB on a little-endian host).
fn enc_bgr32(
    ctx: &mut EncCtx,
    frame: &AVFrame,
    bw: &mut BitWriter,
    temp: &mut [Vec<u8>; 3],
) -> Result<(), i32> {
    let width = ctx.width as usize;
    let height = ctx.height as usize;
    let interlaced = ctx.interlaced as usize;
    let ls = frame.linesize[0];
    if ls <= 0 || height == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let stride = ls as usize;
    let need = width * 4;
    let plane = frame.plane(0);
    if (height - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(need))
        .map_or(true, |end| end > plane.len())
    {
        return Err(AVERROR_INVALIDDATA);
    }
    let row = |yi: usize| -> &[u8] { &plane[yi * stride..yi * stride + need] };

    let base_y = height - 1;
    let mut leftr;
    let mut leftg;
    let mut leftb;
    let mut lefta;
    {
        let r = row(base_y);
        lefta = i32::from(r[3]);
        bw.put_bits(8, lefta as u32);
        leftr = i32::from(r[2]);
        bw.put_bits(8, leftr as u32);
        leftg = i32::from(r[1]);
        bw.put_bits(8, leftg as u32);
        leftb = i32::from(r[0]);
        bw.put_bits(8, leftb as u32);
    }
    {
        let r = row(base_y);
        enc_sub_left_bgr32(
            &mut temp[0], r, 1, width - 1, &mut leftr, &mut leftg, &mut leftb, &mut lefta,
        );
    }
    ctx.write_bgra(bw, &temp[0], width - 1, 4);
    for yi in 1..height {
        let yimg = base_y - yi;
        let dst = row(yimg);
        if ctx.predictor == PRED_PLANE && interlaced < yi {
            let prev = row(yimg + 1 + interlaced);
            enc_diff_bytes(&mut temp[1], dst, prev, (width * 4) as i32);
            let src = temp[1].clone();
            enc_sub_left_bgr32(
                &mut temp[0], &src, 0, width, &mut leftr, &mut leftg, &mut leftb, &mut lefta,
            );
        } else {
            enc_sub_left_bgr32(
                &mut temp[0], dst, 0, width, &mut leftr, &mut leftg, &mut leftb, &mut lefta,
            );
        }
        ctx.write_bgra(bw, &temp[0], width, 4);
    }
    Ok(())
}

/// `encode_frame` for AV_PIX_FMT_RGB24.
fn enc_rgb24(
    ctx: &mut EncCtx,
    frame: &AVFrame,
    bw: &mut BitWriter,
    temp: &mut [Vec<u8>; 3],
) -> Result<(), i32> {
    let width = ctx.width as usize;
    let height = ctx.height as usize;
    let interlaced = ctx.interlaced as usize;
    let ls = frame.linesize[0];
    if ls <= 0 || height == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let stride = ls as usize;
    let need = width * 3;
    let plane = frame.plane(0);
    if (height - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(need))
        .map_or(true, |end| end > plane.len())
    {
        return Err(AVERROR_INVALIDDATA);
    }
    let row = |yi: usize| -> &[u8] { &plane[yi * stride..yi * stride + need] };

    let base_y = height - 1;
    let mut leftr;
    let mut leftg;
    let mut leftb;
    {
        let r = row(base_y);
        leftr = i32::from(r[0]);
        bw.put_bits(8, leftr as u32);
        leftg = i32::from(r[1]);
        bw.put_bits(8, leftg as u32);
        leftb = i32::from(r[2]);
        bw.put_bits(8, leftb as u32);
        bw.put_bits(8, 0);
    }
    {
        let r = row(base_y);
        enc_sub_left_rgb24(&mut temp[0], r, 1, width - 1, &mut leftr, &mut leftg, &mut leftb);
    }
    ctx.write_bgra(bw, &temp[0], width - 1, 3);
    for yi in 1..height {
        let yimg = base_y - yi;
        let dst = row(yimg);
        if ctx.predictor == PRED_PLANE && interlaced < yi {
            let prev = row(yimg + 1 + interlaced);
            enc_diff_bytes(&mut temp[1], dst, prev, (width * 3) as i32);
            let src = temp[1].clone();
            enc_sub_left_rgb24(&mut temp[0], &src, 0, width, &mut leftr, &mut leftg, &mut leftb);
        } else {
            enc_sub_left_rgb24(&mut temp[0], dst, 0, width, &mut leftr, &mut leftg, &mut leftb);
        }
        ctx.write_bgra(bw, &temp[0], width, 3);
    }
    Ok(())
}

/// `encode_frame` core: tables (context mode), payload, 31-bit padding,
/// 32-bit words byte swap.
fn enc_encode_frame(ctx: &mut EncCtx, frame: &AVFrame) -> Result<Vec<u8>, i32> {
    let mut tables: Vec<u8> = Vec::new();
    if ctx.context {
        {
            let EncCtx {
                version,
                alpha,
                chroma,
                vlc_n,
                stats,
                len,
                bits,
                ..
            } = ctx;
            enc_store_huffman_tables(
                *version, *alpha, *chroma, *vlc_n, stats, len, bits, &mut tables,
            )?;
        }
        for i in 0..4 {
            for j in 0..ctx.vlc_n {
                ctx.stats[i][j] >>= 1;
            }
        }
    }

    let mut bw = BitWriter::new();
    let mut temp = std::mem::take(&mut ctx.temp);
    let res = if ctx.pix_fmt == AV_PIX_FMT_YUV422P || ctx.pix_fmt == AV_PIX_FMT_YUV420P {
        enc_422(ctx, frame, &mut bw, &mut temp)
    } else if ctx.pix_fmt == AV_PIX_FMT_BGRA || ctx.pix_fmt == AV_PIX_FMT_0RGB {
        enc_bgr32(ctx, frame, &mut bw, &mut temp)
    } else if ctx.pix_fmt == AV_PIX_FMT_RGB24 {
        enc_rgb24(ctx, frame, &mut bw, &mut temp)
    } else if ctx.version > 2 {
        enc_planes(ctx, frame, &mut bw, &mut temp)
    } else {
        Err(AVERROR_INVALIDDATA)
    };
    ctx.temp = temp;
    res?;

    let mut size = tables.len() + ((bw.bit_count() + 31) / 8) as usize;
    bw.put_bits(16, 0);
    bw.put_bits(15, 0);
    size /= 4;
    bw.flush();

    let mut out = tables;
    out.extend_from_slice(&bw.out);
    out.truncate(size * 4);
    bswap_words(&mut out);
    Ok(out)
}

impl Encoder for HuffyuvEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init(par)?;
        self.queue.clear();
        self.flushed = false;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;
                let data = enc_encode_frame(ctx, f)?;
                let mut pkt = AVPacket::new(&data);
                pkt.pts = f.pts;
                pkt.dts = f.pts;
                pkt.duration = f.pkt_duration;
                pkt.time_base = f.time_base;
                pkt.flags = rustmpeg_util::pkt_flag::KEY;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None => {
                if self.flushed {
                    Err(rustmpeg_util::AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.codec_id == AV_CODEC_ID_FFVHUFF {
            "ffvhuff"
        } else {
            "huffyuv"
        }
    }
}

#[cfg(test)]
mod enc_tests {
    use super::*;

    fn par(pix: i32, w: i32, h: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(0, AV_CODEC_ID_FFVHUFF);
        p.format = pix;
        p.width = w;
        p.height = h;
        p
    }

    #[test]
    fn rejects_unsupported_pix_fmt() {
        let mut e = HuffyuvEncoder::new(AV_CODEC_ID_FFVHUFF);
        assert_eq!(e.open(&par(AV_PIX_FMT_YUYV422, 64, 48)).unwrap_err(), AVERROR_INVALIDDATA);
    }

    #[test]
    fn rejects_median_for_packed_rgb_v2() {
        let mut e = HuffyuvEncoder::with_options(AV_CODEC_ID_HUFFYUV, PRED_MEDIAN, false, false);
        assert_eq!(e.open(&par(AV_PIX_FMT_RGB24, 64, 48)).unwrap_err(), AVERROR_EINVAL);
        let mut e = HuffyuvEncoder::with_options(AV_CODEC_ID_HUFFYUV, PRED_MEDIAN, false, false);
        assert_eq!(e.open(&par(AV_PIX_FMT_BGRA, 64, 48)).unwrap_err(), AVERROR_EINVAL);
    }

    #[test]
    fn rejects_tiny_frame_for_median_v2() {
        let mut e = HuffyuvEncoder::with_options(AV_CODEC_ID_HUFFYUV, PRED_MEDIAN, false, false);
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV422P, 2, 2)).unwrap_err(), AVERROR_EINVAL);
    }

    #[test]
    fn rejects_odd_width_for_422() {
        let mut e = HuffyuvEncoder::new(AV_CODEC_ID_HUFFYUV);
        assert_eq!(e.open(&par(AV_PIX_FMT_YUV422P, 63, 48)).unwrap_err(), AVERROR_EINVAL);
    }

    #[test]
    fn extradata_layout() {
        // yuv444p: version 3, 8 bps, 4:4:4 YUV.
        let mut e = HuffyuvEncoder::new(AV_CODEC_ID_FFVHUFF);
        e.open(&par(AV_PIX_FMT_YUV444P, 64, 48)).unwrap();
        assert_eq!(&e.extradata()[..4], &[0, 0x70, 0x21, 1]);

        // gray: version 3, one plane -> one table.
        let mut e = HuffyuvEncoder::new(AV_CODEC_ID_FFVHUFF);
        e.open(&par(AV_PIX_FMT_GRAY8, 64, 48)).unwrap();
        assert_eq!(&e.extradata()[..4], &[0, 0x70, 0x20, 1]);

        // yuv420p10le: version 3, bps 10, 4:2:0 YUV (h/v chroma shift 1).
        let mut e = HuffyuvEncoder::new(AV_CODEC_ID_FFVHUFF);
        e.open(&par(AV_PIX_FMT_YUV420P10LE, 64, 48)).unwrap();
        assert_eq!(&e.extradata()[..4], &[0, 0x95, 0x21, 1]);

        // yuv422p (v2): bpp 16, progressive marker 0x20.
        let mut e = HuffyuvEncoder::new(AV_CODEC_ID_HUFFYUV);
        e.open(&par(AV_PIX_FMT_YUV422P, 64, 48)).unwrap();
        assert_eq!(&e.extradata()[..4], &[0, 16, 0x20, 0]);

        // interlaced flag flips the marker to 0x10.
        let mut e = HuffyuvEncoder::with_options(AV_CODEC_ID_HUFFYUV, PRED_LEFT, false, true);
        e.open(&par(AV_PIX_FMT_YUV422P, 64, 48)).unwrap();
        assert_eq!(&e.extradata()[..4], &[0, 16, 0x10, 0]);
    }

    #[test]
    fn packed_0rgb_roundtrip() {
        // 0RGB (BGR0 on LE) goes through the 32-bit packed path; all four
        // bytes including the zero alpha survive a decode roundtrip.
        let (w, h) = (16usize, 8usize);
        let mut raw = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = 4 * (y * w + x);
                raw[i] = (x * 13 + y * 7) as u8;
                raw[i + 1] = (x * 5 + y * 11) as u8;
                raw[i + 2] = (x * 3 + y * 17) as u8;
                raw[i + 3] = 0;
            }
        }
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_0RGB;
        f.width = w as i32;
        f.height = h as i32;
        f.linesize[0] = (w * 4) as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&raw));

        let p = par(AV_PIX_FMT_0RGB, w as i32, h as i32);
        let mut e = HuffyuvEncoder::new(AV_CODEC_ID_HUFFYUV);
        e.open(&p).unwrap();
        e.send_frame(Some(&f)).unwrap();
        let pkt = e.receive_packet().unwrap();

        let mut dpar = p.clone();
        dpar.extradata = e.extradata().to_vec();
        let mut d = HuffyuvDecoder::new(AV_CODEC_ID_HUFFYUV);
        d.open(&dpar).unwrap();
        d.send_packet(Some(&pkt)).unwrap();
        let df = d.receive_frame().unwrap();
        assert_eq!(df.format, AV_PIX_FMT_BGRA);
        assert_eq!(&df.plane(0)[..w * h * 4], &raw[..]);
    }

    #[test]
    fn huffman_lengths_are_prefix_free() {
        // default statistics -> a complete Huffman tree for 256 symbols
        let mut len = vec![0u8; 256];
        let stats: Vec<u64> = (0..256u64).map(|j| 100_000_000 / (j.min(256 - j) * j.min(256 - j) + 1)).collect();
        huff_gen_len_table(&mut len, &stats, false);
        let kraft: u64 = len.iter().map(|&l| 1u64 << (32 - l as u32)).sum();
        assert_eq!(kraft, 1u64 << 32);
        assert!(len.iter().all(|&l| l > 0 && l < 32));
    }
}
