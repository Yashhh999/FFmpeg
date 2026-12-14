//! Intel Indeo Video Interactive 4 decoder - port of
//! libavcodec/indeo4.c + ivi.c + ivi_dsp.c (release/9.1).

use crate::indeo4_tables::*;
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_INDEO4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;
use std::sync::OnceLock;

fn le32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }

const IVI4_ZIGZAG_DIRECT_U8: [u8; 64] = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63];

const MB_HUFF_DESC: [(i32, [u8; 16]); 8] = [
    (8, [0, 4, 5, 4, 4, 4, 6, 6, 0, 0, 0, 0, 0, 0, 0, 0]),
    (12, [0, 2, 2, 3, 3, 3, 3, 5, 3, 2, 2, 2, 0, 0, 0, 0]),
    (12, [0, 2, 3, 4, 3, 3, 3, 3, 4, 3, 2, 2, 0, 0, 0, 0]),
    (12, [0, 3, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 0, 0, 0, 0]),
    (13, [0, 4, 4, 3, 3, 3, 3, 2, 3, 3, 2, 1, 1, 0, 0, 0]),
    (9, [0, 4, 4, 4, 4, 3, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0]),
    (10, [0, 4, 4, 4, 4, 3, 3, 2, 2, 2, 0, 0, 0, 0, 0, 0]),
    (12, [0, 4, 4, 4, 3, 3, 2, 3, 2, 2, 2, 2, 0, 0, 0, 0]),
];
const BLK_HUFF_DESC: [(i32, [u8; 16]); 8] = [
    (10, [1, 2, 3, 4, 4, 7, 5, 5, 4, 1, 0, 0, 0, 0, 0, 0]),
    (11, [2, 3, 4, 4, 4, 7, 5, 4, 3, 3, 2, 0, 0, 0, 0, 0]),
    (12, [2, 4, 5, 5, 5, 5, 6, 4, 4, 3, 1, 1, 0, 0, 0, 0]),
    (13, [3, 3, 4, 4, 5, 6, 6, 4, 4, 3, 2, 1, 1, 0, 0, 0]),
    (11, [3, 4, 4, 5, 5, 5, 6, 5, 4, 2, 2, 0, 0, 0, 0, 0]),
    (13, [3, 4, 5, 5, 5, 5, 6, 4, 3, 3, 2, 1, 1, 0, 0, 0]),
    (13, [3, 4, 5, 5, 5, 6, 5, 4, 3, 3, 2, 1, 1, 0, 0, 0]),
    (9, [3, 4, 4, 5, 5, 5, 6, 5, 5, 0, 0, 0, 0, 0, 0, 0]),
];

fn rev_code_bits(code: u32, len: u32) -> u32 {
    code.reverse_bits() >> (32 - len)
}

fn huff_from_desc(desc: &[(i32, [u8; 16])], idx: usize, rows_override: Option<i32>, xbits_override: Option<[u8; 16]>) -> Result<VlcTable, i32> {
    let (rows0, xbits0) = desc[idx];
    let (rows, xbits) = (rows_override.unwrap_or(rows0), xbits_override.unwrap_or(xbits0));
    let mut bits: Vec<u8> = Vec::new();
    let mut codes: Vec<u32> = Vec::new();
    let mut syms: Vec<i32> = Vec::new();
    let mut pos: i32 = 0;
    for i in 0..rows {
        let codes_per_row = 1i32 << xbits[i as usize];
        let not_last = if i != rows - 1 { 1 } else { 0 };
        let prefix = ((1 << i) - 1) << (xbits[i as usize] as i32 + not_last);
        for j in 0..codes_per_row {
            if pos >= 256 {
                break;
            }
            let mut blen = i + xbits[i as usize] as i32 + not_last;
            if blen > 13 {
                return Err(AVERROR_INVALIDDATA);
            }
            if blen == 0 {
                blen = 1;
            }
            bits.push(blen as u8);
            codes.push(rev_code_bits((prefix | j) as u32, blen as u32));
            syms.push(pos);
            pos += 1;
        }
    }
    VlcTable::init_sparse_le(13, &bits, &codes, Some(&syms)).map_err(|_| AVERROR_INVALIDDATA)
}

fn static_vlcs() -> &'static ([VlcTable; 8], [VlcTable; 8]) {
    static T: OnceLock<([VlcTable; 8], [VlcTable; 8])> = OnceLock::new();
    T.get_or_init(|| {
        let mut mb: Vec<VlcTable> = Vec::new();
        let mut blk: Vec<VlcTable> = Vec::new();
        for i in 0..8 {
            mb.push(huff_from_desc(&MB_HUFF_DESC, i, None, None).unwrap());
            blk.push(huff_from_desc(&BLK_HUFF_DESC, i, None, None).unwrap());
        }
        (mb.try_into().unwrap(), blk.try_into().unwrap())
    })
}

#[derive(Clone)]
struct HuffTab {
    tab_sel: i32,
    cust_rows: i32,
    cust_xbits: [u8; 16],
    cust_tab: Option<std::sync::Arc<VlcTable>>,
}

impl Default for HuffTab {
    fn default() -> Self {
        Self { tab_sel: 7, cust_rows: 0, cust_xbits: [0; 16], cust_tab: None }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum TF {
    Haar8,
    RowHaar8,
    ColHaar8,
    PutPixels8,
    Slant8,
    RowSlant8,
    ColSlant8,
    Haar4,
    Slant4,
    RowHaar4,
    ColHaar4,
    RowSlant4,
    ColSlant4,
}

impl TF {
    fn size(self) -> i32 {
        match self {
            TF::Haar4 | TF::Slant4 | TF::RowHaar4 | TF::ColHaar4 | TF::RowSlant4 | TF::ColSlant4 => 4,
            _ => 8,
        }
    }
    fn is_2d(self) -> bool {
        matches!(self, TF::Haar8 | TF::PutPixels8 | TF::Slant8 | TF::Haar4 | TF::Slant4)
    }
}

fn transform_by_id(id: i32) -> Option<TF> {
    Some(match id {
        0 => TF::Haar8,
        1 => TF::RowHaar8,
        2 => TF::ColHaar8,
        3 => TF::PutPixels8,
        4 => TF::Slant8,
        5 => TF::RowSlant8,
        6 => TF::ColSlant8,
        10 => TF::Haar4,
        11 => TF::Slant4,
        13 => TF::RowHaar4,
        14 => TF::ColHaar4,
        15 => TF::RowSlant4,
        16 => TF::ColSlant4,
        _ => return None,
    })
}

fn haar_bfly(s1: i32, s2: i32) -> (i32, i32) {
    let o1 = (s1 + s2) >> 1;
    (o1, (s1 - s2) >> 1)
}

fn inv_haar8(s: [i32; 8]) -> [i32; 8] {
    let (t1, t5) = haar_bfly(s[0] * 2, s[4] * 2);
    let (t1, t3) = haar_bfly(t1, s[2]);
    let (t5, t7) = haar_bfly(t5, s[6]);
    let (t1, t2) = haar_bfly(t1, s[1]);
    let (t3, t4) = haar_bfly(t3, s[3]);
    let (t5, t6) = haar_bfly(t5, s[5]);
    let (t7, t8) = haar_bfly(t7, s[7]);
    [t1, t2, t3, t4, t5, t6, t7, t8]
}

fn inv_haar4(s: [i32; 4]) -> [i32; 4] {
    let (t0, t1) = haar_bfly(s[0], s[2]);
    let (t2, t3) = haar_bfly(t0, s[1]);
    let (t2b, t3b) = haar_bfly(t1, s[3]);
    [t2, t3, t2b, t3b]
}

fn slant_bfly(s1: i32, s2: i32) -> (i32, i32) {
    (s1 + s2, s1 - s2)
}
fn ireflect(s1: i32, s2: i32) -> (i32, i32) {
    let o1 = ((s1 + s2 * 2 + 2) >> 2) + s1;
    let o2 = (((s1) * 2 - s2 + 2) >> 2) - s2;
    (o1, o2)
}
fn slant_part4(s1: i32, s2: i32) -> (i32, i32) {
    (s2 + (((s1) * 4 - s2 + 4) >> 3), s1 + (((-s1) - (s2) * 4 + 4) >> 3))
}

fn inv_slant8(s: [i32; 8], comp: bool) -> [i32; 8] {
    let (t4, t5) = slant_part4(s[3], s[4]);
    let (t1, t5) = slant_bfly(s[0], t5);
    let (t2, t6) = slant_bfly(s[1], s[5]);
    let (t7, t3) = slant_bfly(s[6], s[2]);
    let (t4, t8) = slant_bfly(t4, s[7]);
    let (t1, t2) = slant_bfly(t1, t2);
    let (t4, t3) = ireflect(t4, t3);
    let (t5, t6) = slant_bfly(t5, t6);
    let (t8, t7) = ireflect(t8, t7);
    let (t1, t4) = slant_bfly(t1, t4);
    let (t2, t3) = slant_bfly(t2, t3);
    let (t5, t8) = slant_bfly(t5, t8);
    let (t6, t7) = slant_bfly(t6, t7);
    let out = [t1, t2, t3, t4, t5, t6, t7, t8];
    if comp { out.map(|x| (x + 1) >> 1) } else { out }
}

fn inv_slant4(s: [i32; 4], comp: bool) -> [i32; 4] {
    let (t1, t2) = slant_bfly(s[0], s[1]);
    let (t4, t3) = ireflect(s[3], s[2]);
    let (t1, t4) = slant_bfly(t1, t4);
    let (t2, t3) = slant_bfly(t2, t3);
    let out = [t1, t2, t3, t4];
    if comp { out.map(|x| (x + 1) >> 1) } else { out }
}

fn apply_tf(kind: TF, input: &[i32; 64], flags: &[u8; 8], out: &mut [i16], pitch: usize) {
    let n = kind.size() as usize;
    match kind {
        TF::Haar8 => {
            let mut tmp = [0i32; 64];
            for i in 0..8 {
                if flags[i] != 0 {
                    let shift = if i & 4 == 0 { 1 } else { 0 };
                    let s = [
                        input[i] * (1 << shift),
                        input[8 + i] * (1 << shift),
                        input[16 + i] * (1 << shift),
                        input[24 + i] * (1 << shift),
                        input[32 + i],
                        input[40 + i],
                        input[48 + i],
                        input[56 + i],
                    ];
                    let d = inv_haar8(s);
                    for r in 0..8 {
                        tmp[r * 8 + i] = d[r];
                    }
                }
            }
            for r in 0..8 {
                let s: [i32; 8] = tmp[r * 8..r * 8 + 8].try_into().unwrap();
                if s.iter().all(|&v| v == 0) {
                    continue;
                }
                let d = inv_haar8(s);
                for c in 0..8 {
                    out[r * pitch + c] = d[c] as i16;
                }
            }
        }
        TF::Haar4 => {
            let mut tmp = [0i32; 16];
            for i in 0..4 {
                if flags[i] != 0 {
                    let shift = if i & 2 == 0 { 1 } else { 0 };
                    let s = [input[i] * (1 << shift), input[4 + i] * (1 << shift), input[8 + i], input[12 + i]];
                    let d = inv_haar4(s);
                    for r in 0..4 {
                        tmp[r * 4 + i] = d[r];
                    }
                }
            }
            for r in 0..4 {
                let s: [i32; 4] = tmp[r * 4..r * 4 + 4].try_into().unwrap();
                if s.iter().all(|&v| v == 0) {
                    continue;
                }
                let d = inv_haar4(s);
                for c in 0..4 {
                    out[r * pitch + c] = d[c] as i16;
                }
            }
        }
        TF::RowHaar8 => {
            for r in 0..8 {
                let s: [i32; 8] = input[r * 8..r * 8 + 8].try_into().unwrap();
                if s.iter().all(|&v| v == 0) { continue; }
                let d = inv_haar8(s);
                for c in 0..8 { out[r * pitch + c] = d[c] as i16; }
            }
        }
        TF::RowHaar4 => {
            for r in 0..4 {
                let s: [i32; 4] = input[r * 4..r * 4 + 4].try_into().unwrap();
                if s.iter().all(|&v| v == 0) { continue; }
                let d = inv_haar4(s);
                for c in 0..4 { out[r * pitch + c] = d[c] as i16; }
            }
        }
        TF::ColHaar8 => {
            for i in 0..8 {
                if flags[i] != 0 {
                    let s = [input[i], input[8 + i], input[16 + i], input[24 + i], input[32 + i], input[40 + i], input[48 + i], input[56 + i]];
                    let d = inv_haar8(s);
                    for r in 0..8 { out[r * pitch + i] = d[r] as i16; }
                }
            }
        }
        TF::ColHaar4 => {
            for i in 0..4 {
                if flags[i] != 0 {
                    let s = [input[i], input[4 + i], input[8 + i], input[12 + i]];
                    let d = inv_haar4(s);
                    for r in 0..4 { out[r * pitch + i] = d[r] as i16; }
                }
            }
        }
        TF::Slant8 => {
            let mut tmp = [0i32; 64];
            for i in 0..8 {
                if flags[i] != 0 {
                    let s = [input[i], input[8 + i], input[16 + i], input[24 + i], input[32 + i], input[40 + i], input[48 + i], input[56 + i]];
                    let d = inv_slant8(s, false);
                    for r in 0..8 { tmp[r * 8 + i] = d[r]; }
                }
            }
            for r in 0..8 {
                let s: [i32; 8] = tmp[r * 8..r * 8 + 8].try_into().unwrap();
                if s.iter().all(|&v| v == 0) { continue; }
                let d = inv_slant8(s, true);
                for c in 0..8 { out[r * pitch + c] = d[c] as i16; }
            }
        }
        TF::Slant4 => {
            let mut tmp = [0i32; 16];
            for i in 0..4 {
                if flags[i] != 0 {
                    let s = [input[i], input[4 + i], input[8 + i], input[12 + i]];
                    let d = inv_slant4(s, false);
                    for r in 0..4 { tmp[r * 4 + i] = d[r]; }
                }
            }
            for r in 0..4 {
                let s: [i32; 4] = tmp[r * 4..r * 4 + 4].try_into().unwrap();
                if s.iter().all(|&v| v == 0) { continue; }
                let d = inv_slant4(s, true);
                for c in 0..4 { out[r * pitch + c] = d[c] as i16; }
            }
        }
        TF::RowSlant8 => {
            for r in 0..8 {
                let s: [i32; 8] = input[r * 8..r * 8 + 8].try_into().unwrap();
                if s.iter().all(|&v| v == 0) { continue; }
                let d = inv_slant8(s, true);
                for c in 0..8 { out[r * pitch + c] = d[c] as i16; }
            }
        }
        TF::RowSlant4 => {
            for r in 0..4 {
                let s: [i32; 4] = input[r * 4..r * 4 + 4].try_into().unwrap();
                if s.iter().all(|&v| v == 0) { continue; }
                let d = inv_slant4(s, true);
                for c in 0..4 { out[r * pitch + c] = d[c] as i16; }
            }
        }
        TF::ColSlant8 => {
            for i in 0..8 {
                if flags[i] != 0 {
                    let s = [input[i], input[8 + i], input[16 + i], input[24 + i], input[32 + i], input[40 + i], input[48 + i], input[56 + i]];
                    let d = inv_slant8(s, true);
                    for r in 0..8 { out[r * pitch + i] = d[r] as i16; }
                }
            }
        }
        TF::ColSlant4 => {
            for i in 0..4 {
                if flags[i] != 0 {
                    let s = [input[i], input[4 + i], input[8 + i], input[12 + i]];
                    let d = inv_slant4(s, true);
                    for r in 0..4 { out[r * pitch + i] = d[r] as i16; }
                }
            }
        }
        TF::PutPixels8 => {
            for r in 0..n {
                for c in 0..n {
                    out[r * pitch + c] = input[r * n + c] as i16;
                }
            }
        }
    }
}

fn dc_tf(kind: TF, dc: i32, out: &mut [i16], pitch: usize, blk_size: usize) {
    // Port of ff_ivi_dc_haar_2d / dc_slant_2d / dc_row_slant / dc_col_slant /
    // put_dc_pixel_8x8 (ivi_dsp.c). Row/col Haar bands use dc_haar_2d in the
    // Indeo4 transforms table; row/col slant zero the remaining cells.
    let n = blk_size;
    match kind {
        TF::Haar8 | TF::Haar4 | TF::RowHaar8 | TF::ColHaar8 | TF::RowHaar4 | TF::ColHaar4 => {
            let v = (dc >> 3) as i16;
            for r in 0..n {
                for c in 0..n {
                    out[r * pitch + c] = v;
                }
            }
        }
        TF::Slant8 | TF::Slant4 => {
            let v = ((dc + 1) >> 1) as i16;
            for r in 0..n {
                for c in 0..n {
                    out[r * pitch + c] = v;
                }
            }
        }
        TF::RowSlant8 | TF::RowSlant4 => {
            let v = ((dc + 1) >> 1) as i16;
            for c in 0..n {
                out[c] = v;
            }
            for r in 1..n {
                for c in 0..n {
                    out[r * pitch + c] = 0;
                }
            }
        }
        TF::ColSlant8 | TF::ColSlant4 => {
            let v = ((dc + 1) >> 1) as i16;
            for r in 0..n {
                out[r * pitch] = v;
                for c in 1..n {
                    out[r * pitch + c] = 0;
                }
            }
        }
        TF::PutPixels8 => {
            out[0] = dc as i16;
            for c in 1..8 {
                out[c] = 0;
            }
            for r in 1..8 {
                for c in 0..8 {
                    out[r * pitch + c] = 0;
                }
            }
        }
    }
}

#[derive(Clone, Default)]
struct MbInfo4 {
    xpos: i32,
    ypos: i32,
    buf_offs: usize,
    ty: u8,
    cbp: u32,
    q_delta: i32,
    mv_x: i32,
    mv_y: i32,
    b_mv_x: i32,
    b_mv_y: i32,
}

#[derive(Clone)]
struct Tile4 {
    xpos: i32,
    ypos: i32,
    width: i32,
    height: i32,
    mb_size: i32,
    is_empty: bool,
    data_size: usize,
    mbs: Vec<MbInfo4>,
}

#[derive(Clone)]
struct Band4 {
    plane: usize,
    band_num: usize,
    width: usize,
    height: usize,
    aheight: usize,
    pitch: usize,
    bufs: [Vec<i16>; 4],
    is_empty: bool,
    mb_size: i32,
    blk_size: i32,
    is_halfpel: bool,
    inherit_mv: bool,
    inherit_qdelta: bool,
    qdelta_present: bool,
    glob_quant: i32,
    checksum: i32,
    checksum_present: bool,
    scan: &'static [u8],
    blk_vlc: HuffTab,
    num_corr: usize,
    corr: [u8; 122],
    rvmap_sel: usize,
    num_tiles: usize,
    tiles: Vec<Tile4>,
    transform: TF,
    quant_mat: usize,
    data_size: usize,
}

impl Default for Band4 {
    fn default() -> Self {
        Self {
            plane: 0, band_num: 0, width: 0, height: 0, aheight: 0, pitch: 0,
            bufs: Default::default(),
            is_empty: false, mb_size: 0, blk_size: 0, is_halfpel: false,
            inherit_mv: false, inherit_qdelta: false, qdelta_present: false,
            glob_quant: 0, checksum: 0, checksum_present: false, scan: &[],
            blk_vlc: HuffTab::default(),
            num_corr: 0, corr: [0; 122], rvmap_sel: 8,
            num_tiles: 0, tiles: Vec::new(),
            transform: TF::Slant8, quant_mat: 0, data_size: 0,
        }
    }
}

#[derive(Clone)]
struct Plane4 {
    width: usize,
    height: usize,
    num_bands: usize,
    bands: Vec<Band4>,
}

#[derive(Clone, Copy, PartialEq, Default)]
struct PicConfig4 {
    pic_width: usize,
    pic_height: usize,
    chroma_width: usize,
    chroma_height: usize,
    tile_width: usize,
    tile_height: usize,
    luma_bands: usize,
    chroma_bands: usize,
}

fn align_up4(v: usize, a: usize) -> usize { (v + a - 1) / a * a }

fn scan_for(idx: usize) -> &'static [u8] {
    match idx {
        0 => &IVI4_ZIGZAG_DIRECT_U8[..],
        1 => &IVI4_ALTERNATE_SCAN_8X8[..],
        2 => &crate::indeo5_tables::FF_IVI_HORIZONTAL_SCAN_8X8[..],
        3 => &crate::indeo5_tables::FF_IVI_VERTICAL_SCAN_8X8[..],
        4 => &IVI4_ZIGZAG_DIRECT_U8[..],
        5 => &crate::indeo5_tables::FF_IVI_DIRECT_SCAN_4X4[..],
        6 => &IVI4_ALTERNATE_SCAN_4X4[..],
        7 => &IVI4_VERTICAL_SCAN_4X4[..],
        8 => &IVI4_HORIZONTAL_SCAN_4X4[..],
        9 => &crate::indeo5_tables::FF_IVI_DIRECT_SCAN_4X4[..],
        _ => &crate::indeo5_tables::FF_IVI_HORIZONTAL_SCAN_8X8[..],
    }
}

pub struct Indeo4Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    frame_type: i32,
    prev_frame_type: i32,
    frame_num: u32,
    data_size: usize,
    has_b_frames: bool,
    has_transp: bool,
    uses_tiling: bool,
    is_scalable: bool,
    inter_scal: bool,
    pic_conf: PicConfig4,
    planes: [Plane4; 3],
    buf_switch: usize,
    dst_buf: usize,
    ref_buf: usize,
    ref2_buf: usize,
    b_ref_buf: usize,
    mb_tab: HuffTab,
    blk_tab: HuffTab,
    rvmap_sel: usize,
    rvmap_tabs: Vec<crate::indeo5_tables::RvMap>,
    in_imf: bool,
    in_q: bool,
    pic_glob_quant: i32,
    gop_invalid: bool,
    ref_tiles: Vec<Vec<Vec<Vec<MbInfo4>>>>,
    got_p_frame: Option<AVFrame>,
    p_frame_pending: bool,
}

impl Default for Indeo4Decoder {
    fn default() -> Self {
        let empty_plane = || Plane4 { width: 0, height: 0, num_bands: 0, bands: Vec::new() };
        Self {
            queue: VecDeque::new(), flushed: false, opened: false,
            width: 0, height: 0,
            frame_type: 0, prev_frame_type: 0, frame_num: 0, data_size: 0,
            has_b_frames: false, has_transp: false, uses_tiling: false,
            is_scalable: false, inter_scal: false,
            pic_conf: PicConfig4::default(),
            planes: [empty_plane(), empty_plane(), empty_plane()],
            buf_switch: 0, dst_buf: 0, ref_buf: 1, ref2_buf: 2, b_ref_buf: 3,
            mb_tab: HuffTab::default(), blk_tab: HuffTab::default(),
            rvmap_sel: 8,
            rvmap_tabs: crate::indeo5_tables::RVMAP_TABS.to_vec(),
            in_imf: false, in_q: false, pic_glob_quant: 0,
            gop_invalid: true,
            ref_tiles: Vec::new(),
            got_p_frame: None, p_frame_pending: false,
        }
    }
}

fn iv4_tosigned(val: u32) -> i32 {
    -(((val >> 1) as i32) ^ -((val & 1) as i32))
}

fn scale_mv4(mv: i32, scale: i32) -> i32 {
    (mv + if mv > 0 { 1 } else { 0 } + (1 << scale) - 1) >> scale
}

impl Indeo4Decoder {
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn init_planes(&mut self, cfg: &PicConfig4) -> Result<(), i32> {
        if cfg.pic_width == 0 || cfg.pic_height == 0 || cfg.luma_bands < 1 || cfg.chroma_bands < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut planes: [Plane4; 3] = [
            Plane4 { width: cfg.pic_width, height: cfg.pic_height, num_bands: cfg.luma_bands, bands: Vec::new() },
            Plane4 { width: cfg.chroma_width, height: cfg.chroma_height, num_bands: cfg.chroma_bands, bands: Vec::new() },
            Plane4 { width: cfg.chroma_width, height: cfg.chroma_height, num_bands: cfg.chroma_bands, bands: Vec::new() },
        ];
        for p in 0..3 {
            let bw = if planes[p].num_bands == 1 { planes[p].width } else { (planes[p].width + 1) >> 1 };
            let bh = if planes[p].num_bands == 1 { planes[p].height } else { (planes[p].height + 1) >> 1 };
            let align_fac = if p == 0 { 16 } else { 8 };
            let wa = align_up4(bw, align_fac);
            let ha = align_up4(bh, align_fac);
            let mut bands = Vec::new();
            for b in 0..planes[p].num_bands {
                let mut band = Band4::default();
                band.plane = p;
                band.band_num = b;
                band.width = bw;
                band.height = bh;
                band.pitch = wa;
                band.aheight = ha;
                band.bufs = [vec![0i16; wa * ha], vec![0i16; wa * ha], vec![0i16; wa * ha], vec![0i16; wa * ha]];
                bands.push(band);
            }
            planes[p].bands = bands;
        }
        self.planes = planes;
        Ok(())
    }

    fn init_tiles(&mut self, tile_w: usize, tile_h: usize) -> Result<(), i32> {
        for p in 0..3 {
            let mut tw = if p == 0 { tile_w } else { (tile_w + 3) >> 2 };
            let mut th = if p == 0 { tile_h } else { (tile_h + 3) >> 2 };
            if p == 0 && self.planes[0].num_bands == 4 {
                if tw % 2 != 0 || th % 2 != 0 {
                    return Err(-mktag(b'P', b'A', b'W', b'E'));
                }
                tw >>= 1;
                th >>= 1;
            }
            if tw == 0 || th == 0 {
                return Err(-22);
            }
            for b in 0..self.planes[p].num_bands {
                let (bw, bh, mb_size) = {
                    let band = &self.planes[p].bands[b];
                    (band.width, band.height, band.mb_size)
                };
                let x_tiles = (bw + tw - 1) / tw;
                let y_tiles = (bh + th - 1) / th;
                let mut tiles: Vec<Tile4> = Vec::new();
                for ty in 0..y_tiles {
                    for tx in 0..x_tiles {
                        let w = (bw - tx * tw).min(tw) as i32;
                        let h = (bh - ty * th).min(th) as i32;
                        let nmb = (((w as usize + mb_size as usize - 1) / mb_size as usize) * ((h as usize + mb_size as usize - 1) / mb_size as usize)) as usize;
                        tiles.push(Tile4 {
                            xpos: (tx * tw) as i32,
                            ypos: (ty * th) as i32,
                            width: w,
                            height: h,
                            mb_size,
                            is_empty: false,
                            data_size: 0,
                            mbs: vec![MbInfo4::default(); nmb],
                        });
                    }
                }
                self.planes[p].bands[b].num_tiles = tiles.len();
                self.planes[p].bands[b].tiles = tiles;
            }
        }
        Ok(())
    }

    fn dec_huff_desc(&mut self, gb: &mut GetBitContext, desc_coded: bool, which_blk: bool, ht: &mut HuffTab) -> Result<(), i32> {
        if !desc_coded {
            ht.tab_sel = 7;
            return Ok(());
        }
        ht.tab_sel = gb.get_bits_le(3) as i32;
        if ht.tab_sel == 7 {
            let rows = gb.get_bits_le(4) as i32;
            if rows == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut xbits = [0u8; 16];
            for i in 0..rows as usize {
                xbits[i] = gb.get_bits_le(4) as u8;
            }
            let need = ht.cust_tab.is_none() || ht.cust_rows != rows || ht.cust_xbits != xbits;
            if need {
                ht.cust_rows = rows;
                ht.cust_xbits = xbits;
                let desc = if which_blk { &BLK_HUFF_DESC[..] } else { &MB_HUFF_DESC[..] };
                let t = huff_from_desc(desc, 0, Some(rows), Some(xbits))?;
                ht.cust_tab = Some(std::sync::Arc::new(t));
            }
        }
        Ok(())
    }

    fn tab_clone(&self, ht: &HuffTab, blk: bool) -> std::sync::Arc<VlcTable> {
        let (mb, bl) = static_vlcs();
        if ht.tab_sel == 7 {
            if let Some(t) = &ht.cust_tab {
                return t.clone();
            }
            // desc_coded=0 selects static table 7 (ff_ivi_dec_huff_desc)
            return if blk {
                std::sync::Arc::new(VlcTable::clone(&bl[7]))
            } else {
                std::sync::Arc::new(VlcTable::clone(&mb[7]))
            };
        }
        if blk {
            std::sync::Arc::new(VlcTable::clone(&bl[ht.tab_sel as usize]))
        } else {
            std::sync::Arc::new(VlcTable::clone(&mb[ht.tab_sel as usize]))
        }
    }
}

impl Indeo4Decoder {
    fn decode_pic_hdr(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        if gb.get_bits_le(18) != 0x3_FFF8 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.prev_frame_type = self.frame_type;
        self.frame_type = gb.get_bits_le(3) as i32;
        if self.frame_type == 7 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frame_type == 3 {
            self.has_b_frames = true;
        }
        self.has_transp = gb.get_bits_le(1) != 0;
        if gb.get_bits_le(1) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.data_size = if gb.get_bits_le(1) != 0 { gb.get_bits_le(24) as usize } else { 0 };
        if self.frame_type >= 5 {
            return Ok(());
        }
        if gb.get_bits_le(1) != 0 {
            gb.skip_bits_long(32);
        }
        let pic_size_indx = gb.get_bits_le(3);
        let mut cfg = PicConfig4::default();
        if pic_size_indx == 7 {
            cfg.pic_height = gb.get_bits_le(16) as usize;
            cfg.pic_width = gb.get_bits_le(16) as usize;
        } else {
            cfg.pic_height = IVI4_COMMON_PIC_SIZES[pic_size_indx as usize * 2 + 1] as usize;
            cfg.pic_width = IVI4_COMMON_PIC_SIZES[pic_size_indx as usize * 2] as usize;
        }
        self.uses_tiling = gb.get_bits_le(1) != 0;
        if self.uses_tiling {
            let hs = gb.get_bits_le(4);
            let ws = gb.get_bits_le(4);
            cfg.tile_height = if hs == 15 { cfg.pic_height } else { ((hs + 1) << 5) as usize };
            cfg.tile_width = if ws == 15 { cfg.pic_width } else { ((ws + 1) << 5) as usize };
        } else {
            cfg.tile_height = cfg.pic_height;
            cfg.tile_width = cfg.pic_width;
        }
        if gb.get_bits_le(2) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        cfg.chroma_height = (cfg.pic_height + 3) >> 2;
        cfg.chroma_width = (cfg.pic_width + 3) >> 2;
        cfg.luma_bands = decode_plane_subdivision_iv4(gb);
        cfg.chroma_bands = 0;
        if cfg.luma_bands != 0 {
            cfg.chroma_bands = decode_plane_subdivision_iv4(gb);
        }
        if cfg.pic_width == 0 || cfg.pic_height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.is_scalable = cfg.luma_bands != 1 || cfg.chroma_bands != 1;
        if self.is_scalable && (cfg.luma_bands != 4 || cfg.chroma_bands != 1) {
            return Err(AVERROR_INVALIDDATA);
        }
        if cfg != self.pic_conf {
            self.init_planes(&cfg)?;
            self.pic_conf = cfg;
            for p in 0..3 {
                let lb = self.planes[p].num_bands;
                for i in 0..lb {
                    self.planes[p].bands[i].mb_size = if p == 0 { if !self.is_scalable { 16 } else { 8 } } else { 4 };
                    self.planes[p].bands[i].blk_size = if p == 0 { 8 } else { 4 };
                }
            }
            self.init_tiles(self.pic_conf.tile_width, self.pic_conf.tile_height)
                .map_err(|_| -12)?;
        }
        self.frame_num = if gb.get_bits_le(1) != 0 { gb.get_bits_le(20) } else { 0 };
        if gb.get_bits_le(1) != 0 {
            gb.skip_bits(8);
        }
        {
            let coded_mb = gb.get_bits_le(1) != 0;
            let mut ht = self.mb_tab.clone();
            self.dec_huff_desc(gb, coded_mb, false, &mut ht)?;
            self.mb_tab = ht;
        }
        {
            let coded_blk = gb.get_bits_le(1) != 0;
            let mut ht = self.blk_tab.clone();
            self.dec_huff_desc(gb, coded_blk, true, &mut ht)?;
            self.blk_tab = ht;
        }
        self.rvmap_sel = if gb.get_bits_le(1) != 0 { gb.get_bits_le(3) as usize } else { 8 };
        self.in_imf = gb.get_bits_le(1) != 0;
        self.in_q = gb.get_bits_le(1) != 0;
        self.pic_glob_quant = gb.get_bits_le(5) as i32;
        let _unknown1 = if gb.get_bits_le(1) != 0 { gb.get_bits_le(3) } else { 0 };
        let _ = _unknown1;
        let _checksum = if gb.get_bits_le(1) != 0 { gb.get_bits_le(16) } else { 0 };
        let _ = _checksum;
        while gb.get_bits_le(1) != 0 {
            if gb.bits_left() < 10 {
                return Err(AVERROR_INVALIDDATA);
            }
            gb.skip_bits(8);
        }
        let _ = gb.get_bits_le(1);
        gb.align_get_bits();
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn decode_band_hdr(&mut self, gb: &mut GetBitContext, pi: usize, bi: usize) -> Result<(), i32> {
        let cur = self.planes[pi].bands[bi].clone();
        let plane_rd = gb.get_bits_le(2) as usize;
        let band_rd = gb.get_bits_le(4) as usize;
        if cur.plane != plane_rd || cur.band_num != band_rd {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut band = cur.clone();
        band.is_empty = gb.get_bits_le(1) != 0;
        if !band.is_empty {
            let old_blk_size = band.blk_size;
            if gb.get_bits_le(1) != 0 {
                gb.skip_bits(16);
            }
            let hp = gb.get_bits_le(2);
            if hp >= 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            band.is_halfpel = hp != 0;
            band.checksum_present = gb.get_bits_le(1) != 0;
            if band.checksum_present {
                band.checksum = gb.get_bits_le(16) as i32;
            }
            let indx = gb.get_bits_le(2);
            if indx == 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            band.mb_size = 16 >> indx;
            band.blk_size = (8 >> (indx >> 1)) as i32;
            band.inherit_mv = gb.get_bits_le(1) != 0;
            band.inherit_qdelta = gb.get_bits_le(1) != 0;
            band.qdelta_present = band.inherit_qdelta;
            band.glob_quant = gb.get_bits_le(5) as i32;
            if gb.get_bits_le(1) == 0 || self.frame_type == 0 {
                let tid = gb.get_bits_le(5) as i32;
                let tf = transform_by_id(tid).ok_or(AVERROR_INVALIDDATA)?;
                if tid < 10 && band.blk_size < 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let tsize = tf.size();
                if band.blk_size != tsize {
                    return Err(AVERROR_INVALIDDATA);
                }
                let scan_indx = gb.get_bits_le(4) as usize;
                if scan_indx == 15 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if (5..10).contains(&scan_indx) {
                    if band.blk_size != 4 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                } else if band.blk_size != 8 {
                    return Err(AVERROR_INVALIDDATA);
                }
                band.scan = scan_for(scan_indx);
                let quant_mat = gb.get_bits_le(5) as usize;
                if quant_mat == 31 || quant_mat >= QUANT_INDEX_TO_TAB.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                band.quant_mat = quant_mat;
                band.transform = tf;
            } else if old_blk_size != band.blk_size {
                return Err(AVERROR_INVALIDDATA);
            }
            if QUANT_INDEX_TO_TAB[band.quant_mat] > 4 && band.blk_size == 4 {
                band.quant_mat = 0;
                return Err(AVERROR_INVALIDDATA);
            }
            if band.scan.len() as i32 != band.blk_size {
                // scan tables carry blk_size^2 entries; 64 for 8x8, 16 for 4x4
                let need = (band.blk_size * band.blk_size) as usize;
                if band.scan.len() < need {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            if band.transform.size() == 8 && band.blk_size < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            if gb.get_bits_le(1) == 0 {
                band.blk_vlc = self.blk_tab.clone();
            } else {
                let mut ht = band.blk_vlc.clone();
                self.dec_huff_desc(gb, true, true, &mut ht)?;
                band.blk_vlc = ht;
            }
            band.rvmap_sel = if gb.get_bits_le(1) != 0 { gb.get_bits_le(3) as usize } else { 8 };
            band.num_corr = 0;
            if gb.get_bits_le(1) != 0 {
                let nc = gb.get_bits_le(8) as usize;
                if nc > 61 {
                    return Err(AVERROR_INVALIDDATA);
                }
                band.num_corr = nc;
                for i in 0..nc * 2 {
                    band.corr[i] = gb.get_bits_le(8) as u8;
                }
            }
        }
        gb.align_get_bits();
        if band.scan.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.planes[pi].bands[bi] = band;
        Ok(())
    }

    fn tile_ref_mbs(&self, pi: usize, bi: usize, ti: usize) -> Vec<MbInfo4> {
        self.ref_tiles
            .get(pi)
            .and_then(|p| p.get(bi))
            .and_then(|b| b.get(ti))
            .cloned()
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_lines)]
    fn decode_mb_info(&mut self, gb: &mut GetBitContext, pi: usize, bi: usize, ti: usize) -> Result<(), i32> {
        let (mb_size, pitch, plane_no, band_num, inherit_mv, inherit_qd, qd_present, bufsize) = {
            let b = &self.planes[pi].bands[bi];
            (b.mb_size, b.pitch as i64, b.plane, b.band_num, b.inherit_mv, b.inherit_qdelta, b.qdelta_present, (b.pitch * b.aheight) as i64)
        };
        let blk_size = self.planes[pi].bands[bi].blk_size;
        let (tx, ty, tw, th) = {
            let t = &self.planes[pi].bands[bi].tiles[ti];
            (t.xpos, t.ypos, t.width, t.height)
        };
        let blks_per_mb: u32 = if mb_size != blk_size { 4 } else { 1 };
        let mb_type_bits: i32 = if self.frame_type == 3 { 2 } else { 1 };
        let mv_scale = (self.planes[0].bands[0].mb_size >> 3) - (mb_size >> 3);
        let ref_mbs = self.tile_ref_mbs(pi, bi, ti);
        let has_ref = !ref_mbs.is_empty();
        let mut mv_x: i32 = 0;
        let mut mv_y: i32 = 0;
        let s_halfpel = if self.planes[pi].bands[bi].is_halfpel { 1 } else { 0 };
        let mut mb_idx = 0usize;
        let mut offs = ty as i64 * pitch + tx as i64;
        let row_offset = mb_size as i64 * pitch;
        let mut y = ty;
        while y < ty + th {
            let mut mb_offset = offs;
            let mut x = tx;
            while x < tx + tw {
                let mut mb = MbInfo4::default();
                mb.xpos = x;
                mb.ypos = y;
                mb.buf_offs = mb_offset as usize;
                let ref_mb = ref_mbs.get(mb_idx).cloned();
                if gb.bits_left() < 1 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if gb.get_bits_le(1) != 0 {
                    if self.frame_type == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    mb.ty = 1;
                    mb.cbp = 0;
                    mb.q_delta = 0;
                    if plane_no == 0 && band_num == 0 && self.in_q {
                        let tab = self.tab_clone(&self.mb_tab, false);
                        let v = tab.get_vlc2_le(gb);
                        if v < 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        mb.q_delta = iv4_tosigned(v as u32);
                    }
                    mb.mv_x = 0;
                    mb.mv_y = 0;
                    if inherit_mv {
                        if let Some(rm) = &ref_mb {
                            if mv_scale != 0 {
                                mb.mv_x = scale_mv4(rm.mv_x, mv_scale);
                                mb.mv_y = scale_mv4(rm.mv_y, mv_scale);
                            } else {
                                mb.mv_x = rm.mv_x;
                                mb.mv_y = rm.mv_y;
                            }
                        }
                    }
                } else {
                    if inherit_mv {
                        match &ref_mb {
                            Some(rm) => mb.ty = rm.ty,
                            None => return Err(AVERROR_INVALIDDATA),
                        }
                    } else if self.frame_type == 0 || self.frame_type == 1 {
                        mb.ty = 0;
                    } else {
                        mb.ty = gb.get_bits_le(mb_type_bits) as u8;
                    }
                    mb.cbp = gb.get_bits_le(blks_per_mb as i32);
                    mb.q_delta = 0;
                    if inherit_qd {
                        if let Some(rm) = &ref_mb {
                            mb.q_delta = rm.q_delta;
                        }
                    } else if mb.cbp != 0 || (plane_no == 0 && band_num == 0 && self.in_q) {
                        let tab = self.tab_clone(&self.mb_tab, false);
                        let v = tab.get_vlc2_le(gb);
                        if v < 0 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        mb.q_delta = iv4_tosigned(v as u32);
                    }
                    let _ = qd_present;
                    if mb.ty == 0 {
                        mb.mv_x = 0;
                        mb.mv_y = 0;
                    } else {
                        if inherit_mv {
                            if let Some(rm) = &ref_mb {
                                if mv_scale != 0 {
                                    mb.mv_x = scale_mv4(rm.mv_x, mv_scale);
                                    mb.mv_y = scale_mv4(rm.mv_y, mv_scale);
                                } else {
                                    mb.mv_x = rm.mv_x;
                                    mb.mv_y = rm.mv_y;
                                }
                            }
                        } else {
                            let tab = self.tab_clone(&self.mb_tab, false);
                            let d1 = tab.get_vlc2_le(gb);
                            if d1 < 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            mv_y += iv4_tosigned(d1 as u32);
                            let d2 = tab.get_vlc2_le(gb);
                            if d2 < 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            mv_x += iv4_tosigned(d2 as u32);
                            mb.mv_x = mv_x;
                            mb.mv_y = mv_y;
                            if mb.ty == 3 {
                                let d3 = tab.get_vlc2_le(gb);
                                if d3 < 0 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                mv_y += iv4_tosigned(d3 as u32);
                                let d4 = tab.get_vlc2_le(gb);
                                if d4 < 0 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                mv_x += iv4_tosigned(d4 as u32);
                                mb.b_mv_x = -mv_x;
                                mb.b_mv_y = -mv_y;
                            }
                        }
                        if mb.ty == 2 {
                            mb.b_mv_x = -mb.mv_x;
                            mb.b_mv_y = -mb.mv_y;
                            mb.mv_x = 0;
                            mb.mv_y = 0;
                        }
                    }
                }
                if mb.ty != 0 {
                    let s = s_halfpel;
                    let lo = x as i64 + (mb.mv_x >> s) as i64 + (y as i64 + (mb.mv_y >> s) as i64) * pitch;
                    let hi = x as i64 + ((mb.mv_x + s) >> s) as i64 + (mb_size as i64 - 1) + (y as i64 + mb_size as i64 - 1 + ((mb.mv_y + s) >> s) as i64) * pitch;
                    if lo < 0 || hi > bufsize - 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
                if mb_idx >= self.planes[pi].bands[bi].tiles[ti].mbs.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.planes[pi].bands[bi].tiles[ti].mbs[mb_idx] = mb;
                mb_idx += 1;
                mb_offset += mb_size as i64;
                x += mb_size;
            }
            offs += row_offset;
            y += mb_size;
        }
        let _ = has_ref;
        gb.align_get_bits();
        Ok(())
    }
}

fn decode_plane_subdivision_iv4(gb: &mut GetBitContext) -> usize {
    match gb.get_bits_le(2) {
        3 => 1,
        2 => {
            for _ in 0..4 {
                if gb.get_bits_le(2) != 3 {
                    return 0;
                }
            }
            4
        }
        _ => 0,
    }
}

// ---- motion compensation (ports of IVI_MC_TEMPLATE / IVI_MC_AVG_TEMPLATE) ----
// buf/ref are band-buffer slices starting at the respective block origins
// (caller pre-offsets ref by MV); reads stay inside the aligned band buffers.

fn mc_block(buf: &mut [i16], buf_pitch: usize, ref_buf: &[i16], ref_pitch: usize, size: usize, mc_type: i32, delta: bool) {
    let get = |x: usize, y: usize| -> i32 { ref_buf[y * ref_pitch + x] as i32 };
    for i in 0..size {
        for j in 0..size {
            let v = match mc_type {
                0 => get(j, i),
                1 => (get(j, i) + get(j + 1, i)) >> 1,
                2 => (get(j, i) + get(j, i + 1)) >> 1,
                _ => (get(j, i) + get(j + 1, i) + get(j, i + 1) + get(j + 1, i + 1)) >> 2,
            };
            let o = i * buf_pitch + j;
            if delta {
                buf[o] = buf[o].wrapping_add(v as i16);
            } else {
                buf[o] = v as i16;
            }
        }
    }
}

fn mc_avg_block(buf: &mut [i16], buf_pitch: usize, ref1: &[i16], ref_pitch: usize, mc1: i32, ref2: &[i16], mc2: i32, size: usize, delta: bool) {
    // C IVI_MC_AVG_TEMPLATE: tmp = MC_no_delta(ref1); tmp += MC_delta(ref2); buf OP= tmp>>1
    let mut tmp = vec![0i16; size * size];
    mc_block(&mut tmp, size, ref1, ref_pitch, size, mc1, false);
    mc_block(&mut tmp, size, ref2, ref_pitch, size, mc2, true);
    for i in 0..size {
        for j in 0..size {
            let v = (tmp[i * size + j] as i32) >> 1;
            let o = i * buf_pitch + j;
            if delta {
                buf[o] = buf[o].wrapping_add(v as i16);
            } else {
                buf[o] = v as i16;
            }
        }
    }
}

impl Indeo4Decoder {
    fn band_quant_iv4(&self, pi: usize, bi: usize, intra: bool) -> [i32; 64] {
        let band = &self.planes[pi].bands[bi];
        let qi = QUANT_INDEX_TO_TAB[band.quant_mat] as usize;
        let mut out = [0i32; 64];
        if band.blk_size == 8 {
            let src: &[u16] = if intra {
                &IVI4_QUANT_8X8_INTRA[qi * 64..qi * 64 + 64]
            } else {
                &IVI4_QUANT_8X8_INTER[qi * 64..qi * 64 + 64]
            };
            for i in 0..64 {
                out[i] = src[i] as i32;
            }
        } else {
            let src: &[u16] = if intra {
                &IVI4_QUANT_4X4_INTRA[qi * 16..qi * 16 + 16]
            } else {
                &IVI4_QUANT_4X4_INTER[qi * 16..qi * 16 + 16]
            };
            for i in 0..16 {
                out[i] = src[i] as i32;
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn ivi_mc(&mut self, pi: usize, bi: usize, offs: usize, mv_x: i32, mv_y: i32, mv_x2: i32, mv_y2: i32, mc_type: i32, mc_type2: i32, delta: bool, blk_size: i32) {
        let pitch = self.planes[pi].bands[bi].pitch;
        let size = blk_size as usize;
        let (ref_idx, b_idx) = if self.frame_type == 3 {
            (self.b_ref_buf, self.ref_buf)
        } else {
            (self.ref_buf, 0usize)
        };
        let dst_buf = self.dst_buf;
        let ro1 = (offs as i64 + mv_y as i64 * pitch as i64 + mv_x as i64) as usize;
        if mc_type2 >= 0 {
            let ro2 = (offs as i64 + mv_y2 as i64 * pitch as i64 + mv_x2 as i64) as usize;
            let s1: Vec<i16> = self.planes[pi].bands[bi].bufs[ref_idx].clone();
            let s2: Vec<i16> = self.planes[pi].bands[bi].bufs[b_idx].clone();
            let mut buf: Vec<i16> = self.planes[pi].bands[bi].bufs[dst_buf][offs..].to_vec();
            mc_avg_block(&mut buf, pitch, &s1[ro1..], pitch, mc_type, &s2[ro2..], mc_type2, size, delta);
            self.planes[pi].bands[bi].bufs[dst_buf][offs..offs + buf.len()].copy_from_slice(&buf);
        } else {
            let snap: Vec<i16> = self.planes[pi].bands[bi].bufs[ref_idx].clone();
            let mut buf: Vec<i16> = self.planes[pi].bands[bi].bufs[dst_buf][offs..].to_vec();
            mc_block(&mut buf, pitch, &snap[ro1..], pitch, size, mc_type, delta);
            self.planes[pi].bands[bi].bufs[dst_buf][offs..offs + buf.len()].copy_from_slice(&buf);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_coded_blocks(
        &mut self,
        gb: &mut GetBitContext,
        pi: usize,
        bi: usize,
        mb: &MbInfo4,
        is_intra: bool,
        mc_type: i32,
        mc_type2: i32,
        quant: i32,
        offs: usize,
        prev_dc: &mut i32,
    ) -> Result<(), i32> {
        let (blk_size_i, pitch, aheight, transform, rvmap_sel) = {
            let band = &self.planes[pi].bands[bi];
            (band.blk_size, band.pitch, band.aheight, band.transform, band.rvmap_sel)
        };
        let blk_size = blk_size_i as usize;
        let num_coeffs = blk_size * blk_size;
        if pitch * (transform.size() as usize - 1) + transform.size() as usize > pitch * aheight - offs {
            return Err(AVERROR_INVALIDDATA);
        }
        let rvmap = &self.rvmap_tabs[rvmap_sel];
        let (runtab, valtab, eob_sym, esc_sym) = (rvmap.runtab, rvmap.valtab, rvmap.eob_sym, rvmap.esc_sym);
        let blk_tab = {
            let ht = &self.planes[pi].bands[bi].blk_vlc;
            if ht.tab_sel == 7 {
                if let Some(t) = &ht.cust_tab {
                    t.clone()
                } else {
                    let (_m, b) = static_vlcs();
                    std::sync::Arc::new(VlcTable::clone(&b[7]))
                }
            } else {
                let (_m, b) = static_vlcs();
                std::sync::Arc::new(VlcTable::clone(&b[ht.tab_sel as usize]))
            }
        };
        let mut trvec = [0i32; 64];
        let mut col_flags = [0u8; 8];
        let mut scan_pos: i32 = -1;
        let mut sym: i32 = 0;
        loop {
            sym = blk_tab.get_vlc2_le(gb);
            if sym < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if sym as u8 == eob_sym {
                break;
            }
            let (run, val) = if sym as u8 == esc_sym {
                let run = blk_tab.get_vlc2_le(gb) + 1;
                if run < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let lo = blk_tab.get_vlc2_le(gb);
                let hi = blk_tab.get_vlc2_le(gb);
                if lo < 0 || hi < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                (run, iv4_tosigned(((hi << 6) | lo) as u32))
            } else {
                if sym >= 256 {
                    return Err(AVERROR_INVALIDDATA);
                }
                (runtab[sym as usize] as i32, valtab[sym as usize] as i32)
            };
            scan_pos += run;
            if scan_pos >= num_coeffs as i32 || scan_pos < 0 {
                break;
            }
            let pos = self.planes[pi].bands[bi].scan[scan_pos as usize] as usize;
            let base_tab = self.band_quant_iv4(pi, bi, is_intra);
            let q = (base_tab[pos] * quant) >> 9;
            let mut v = val;
            if q > 1 {
                let sign = if v < 0 { -1 } else { 1 };
                v = v * q + sign * (((q ^ 1) - 1) >> 1);
            }
            trvec[pos] = v;
            if v != 0 {
                col_flags[pos & (blk_size - 1)] = 1;
            }
        }
        if scan_pos < 0 || (scan_pos >= num_coeffs as i32 && sym as u8 != eob_sym) {
            return Err(AVERROR_INVALIDDATA);
        }
        if is_intra && transform.is_2d() {
            *prev_dc += trvec[0];
            trvec[0] = *prev_dc;
            if *prev_dc != 0 {
                col_flags[0] = 1;
            }
        }
        if transform.size() > blk_size_i {
            return Err(AVERROR_INVALIDDATA);
        }
        {
            let dst_buf = self.dst_buf;
            let tsize = transform.size() as usize;
            let mut out = vec![0i16; pitch * tsize];
            apply_tf(transform, &trvec, &col_flags, &mut out, pitch);
            let buf = &mut self.planes[pi].bands[bi].bufs[dst_buf];
            for r in 0..tsize {
                buf[offs + r * pitch..offs + r * pitch + tsize].copy_from_slice(&out[r * pitch..r * pitch + tsize]);
            }
        }
        if !is_intra {
            let (mvx, mvy, mvx2, mvy2) = mv_tuple_mb(mb, self.planes[pi].bands[bi].is_halfpel);
            self.ivi_mc(pi, bi, offs, mvx, mvy, mvx2, mvy2, mc_type, mc_type2, true, blk_size_i);
        }
        Ok(())
    }

    fn decode_blocks(&mut self, gb: &mut GetBitContext, pi: usize, bi: usize, ti: usize) -> Result<(), i32> {
        let (blk_size, mb_size, pitch, aheight, is_halfpel, glob_quant) = {
            let b = &self.planes[pi].bands[bi];
            (b.blk_size, b.mb_size, b.pitch, b.aheight, b.is_halfpel, b.glob_quant)
        };
        let num_blocks = if mb_size != blk_size { 4 } else { 1 };
        let mut prev_dc: i32 = 0;
        let mbs: Vec<MbInfo4> = self.planes[pi].bands[bi].tiles[ti].mbs.clone();
        for mb in &mbs {
            let is_intra = mb.ty == 0;
            let mut quant = glob_quant + mb.q_delta;
            quant = quant.clamp(0, 31);
            let (mut mv_x, mut mv_y, mut mv_x2, mut mv_y2) = (0i32, 0i32, 0i32, 0i32);
            let mut mc_type: i32 = 0;
            let mut mc_type2: i32 = -1;
            if !is_intra {
                mv_x = mb.mv_x;
                mv_y = mb.mv_y;
                mv_x2 = mb.b_mv_x;
                mv_y2 = mb.b_mv_y;
                if is_halfpel {
                    mc_type = ((mv_y & 1) << 1) | (mv_x & 1);
                    mc_type2 = ((mv_y2 & 1) << 1) | (mv_x2 & 1);
                    mv_x >>= 1;
                    mv_y >>= 1;
                    mv_x2 >>= 1;
                    mv_y2 >>= 1;
                }
                if mb.ty == 2 {
                    mc_type = -1;
                }
                if mb.ty != 2 && mb.ty != 3 {
                    mc_type2 = -1;
                }
                if mb.ty != 0 {
                    check_mv_bounds(mb.xpos, mb.ypos, mb.mv_x, mb.mv_y, mb_size, pitch, aheight, is_halfpel)?;
                }
                if mb.ty == 2 || mb.ty == 3 {
                    check_mv_bounds(mb.xpos, mb.ypos, mb.b_mv_x, mb.b_mv_y, mb_size, pitch, aheight, is_halfpel)?;
                }
            }
            let mut cbp = mb.cbp;
            let mut buf_offs = mb.buf_offs;
            for blk in 0..num_blocks {
                if blk & 1 == 1 {
                    buf_offs += blk_size as usize;
                } else if blk == 2 {
                    buf_offs = buf_offs.wrapping_sub(blk_size as usize) + blk_size as usize * pitch;
                }
                if cbp & 1 != 0 {
                    self.decode_coded_blocks(gb, pi, bi, mb, is_intra, mc_type, mc_type2, quant, buf_offs, &mut prev_dc)?;
                } else {
                    let buf_size = pitch * aheight - buf_offs;
                    let min_size = (blk_size as usize - 1) * pitch + blk_size as usize;
                    if min_size > buf_size {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if is_intra {
                        let kind = self.planes[pi].bands[bi].transform;
                        let dst_buf = self.dst_buf;
                        let shared = kind.size() as usize;
                        let mut out = vec![0i16; pitch * shared];
                        dc_tf(kind, prev_dc, &mut out, pitch, blk_size as usize);
                        let buf = &mut self.planes[pi].bands[bi].bufs[dst_buf];
                        for r in 0..shared {
                            buf[buf_offs + r * pitch..buf_offs + r * pitch + shared].copy_from_slice(&out[r * pitch..r * pitch + shared]);
                        }
                    } else {
                        self.ivi_mc(pi, bi, buf_offs, mv_x, mv_y, mv_x2, mv_y2, mc_type, mc_type2, false, blk_size);
                    }
                }
                cbp >>= 1;
            }
        }
        gb.align_get_bits();
        Ok(())
    }

    fn process_empty_tile(&mut self, pi: usize, bi: usize, ti: usize) -> Result<(), i32> {
        let (pitch, aheight, mb_size, blk_size, is_halfpel, inherit_mv, inherit_qd, qd_present, glob_quant) = {
            let b = &self.planes[pi].bands[bi];
            (b.pitch, b.aheight, b.mb_size, b.blk_size, b.is_halfpel, b.inherit_mv, b.inherit_qdelta, b.qdelta_present, b.glob_quant)
        };
        let (tx, ty, tw, th) = {
            let t = &self.planes[pi].bands[bi].tiles[ti];
            (t.xpos, t.ypos, t.width, t.height)
        };
        let mv_scale = (self.planes[0].bands[0].mb_size >> 3) - (mb_size >> 3);
        let clear_first = !qd_present && pi == 0 && bi == 0;
        let ref_mbs = self.tile_ref_mbs(pi, bi, ti);
        let mut need_mc = false;
        let mut mb_idx = 0usize;
        let mut offs = ty as i64 * pitch as i64 + tx as i64;
        let row_offset = mb_size as i64 * pitch as i64;
        let mut y = ty;
        while y < ty + th {
            let mut mb_offset = offs;
            let mut x = tx;
            while x < tx + tw {
                let mut mb = MbInfo4::default();
                mb.xpos = x;
                mb.ypos = y;
                mb.buf_offs = mb_offset as usize;
                mb.ty = 1;
                mb.cbp = 0;
                if clear_first {
                    mb.q_delta = glob_quant;
                    mb.mv_x = 0;
                    mb.mv_y = 0;
                }
                if let Some(rm) = ref_mbs.get(mb_idx) {
                    if inherit_qd {
                        mb.q_delta = rm.q_delta;
                    }
                    if inherit_mv {
                        if mv_scale != 0 {
                            mb.mv_x = scale_mv4(rm.mv_x, mv_scale);
                            mb.mv_y = scale_mv4(rm.mv_y, mv_scale);
                        } else {
                            mb.mv_x = rm.mv_x;
                            mb.mv_y = rm.mv_y;
                        }
                        need_mc |= mb.mv_x != 0 || mb.mv_y != 0;
                        check_mv_bounds(x, y, mb.mv_x, mb.mv_y, mb_size, pitch, aheight, is_halfpel)?;
                    }
                }
                self.planes[pi].bands[bi].tiles[ti].mbs[mb_idx] = mb;
                mb_idx += 1;
                mb_offset += mb_size as i64;
                x += mb_size;
            }
            offs += row_offset;
            y += mb_size;
        }
        if inherit_mv && need_mc {
            let num_blocks = if mb_size != blk_size { 4 } else { 1 };
            let mbs = self.planes[pi].bands[bi].tiles[ti].mbs.clone();
            for mb in &mbs {
                let (mvx, mvy, _x2, _y2) = mv_tuple_mb(mb, is_halfpel);
                let mc_type = if is_halfpel { ((mb.mv_y & 1) << 1) | (mb.mv_x & 1) } else { 0 };
                for blk in 0..num_blocks {
                    let offs = mb.buf_offs + blk_size as usize * ((blk & 1) + if blk & 2 != 0 { pitch } else { 0 });
                    self.ivi_mc(pi, bi, offs, mvx, mvy, 0, 0, mc_type, -1, false, blk_size);
                }
            }
        } else {
            let ref_buf = self.ref_buf;
            let dst_buf = self.dst_buf;
            let src = self.planes[pi].bands[bi].bufs[ref_buf].clone();
            for r in 0..th as usize {
                let s = (ty as usize + r) * pitch + tx as usize;
                let d = s;
                self.planes[pi].bands[bi].bufs[dst_buf][d..d + tw as usize].copy_from_slice(&src[s..s + tw as usize]);
            }
        }
        Ok(())
    }

    fn output_plane(&self, pi: usize, dst: &mut [u8], dst_pitch: usize) {
        let plane = &self.planes[pi];
        let pitch = plane.bands[0].pitch;
        if plane.bands[0].bufs[self.dst_buf].is_empty() {
            return;
        }
        let src = &plane.bands[0].bufs[self.dst_buf];
        for y in 0..plane.height {
            let mut m: i32 = 0;
            for x in 0..plane.width {
                let t = src[y * pitch + x] as i32 + 128;
                dst[y * dst_pitch + x] = t as u8;
                m |= t;
            }
            if m & !255 != 0 {
                for x in 0..plane.width {
                    dst[y * dst_pitch + x] = (src[y * pitch + x] as i32 + 128).clamp(0, 255) as u8;
                }
            }
        }
    }

    fn recompose_haar(&self, dst: &mut [u8], dst_pitch: usize) {
        let plane = &self.planes[0];
        let pitch = plane.bands[0].pitch;
        let bi = self.dst_buf;
        let bld = |b: usize, y: usize, x: usize| -> i32 { plane.bands[b].bufs[bi][y * pitch + x] as i32 };
        let mut y = 0usize;
        while y < plane.height {
            let mut x = 0usize;
            while x < plane.width {
                let b0 = bld(0, y / 2, x / 2);
                let b1 = bld(1, y / 2, x / 2);
                let b2 = bld(2, y / 2, x / 2);
                let b3 = bld(3, y / 2, x / 2);
                let p0 = (b0 + b1 + b2 + b3 + 2) >> 2;
                let p1 = (b0 + b1 - b2 - b3 + 2) >> 2;
                let p2 = (b0 - b1 + b2 - b3 + 2) >> 2;
                let p3 = (b0 - b1 - b2 + b3 + 2) >> 2;
                let base = y * dst_pitch + x;
                dst[base] = (p0 + 128).clamp(0, 255) as u8;
                if x + 1 < plane.width {
                    dst[base + 1] = (p1 + 128).clamp(0, 255) as u8;
                }
                if y + 1 < plane.height {
                    dst[base + dst_pitch] = (p2 + 128).clamp(0, 255) as u8;
                    if x + 1 < plane.width {
                        dst[base + dst_pitch + 1] = (p3 + 128).clamp(0, 255) as u8;
                    }
                }
                x += 2;
            }
            y += 2;
        }
    }
}

fn mv_tuple_mb(mb: &MbInfo4, is_halfpel: bool) -> (i32, i32, i32, i32) {
    let (mut x, mut y, mut x2, mut y2) = (mb.mv_x, mb.mv_y, mb.b_mv_x, mb.b_mv_y);
    if is_halfpel {
        x >>= 1;
        y >>= 1;
        x2 >>= 1;
        y2 >>= 1;
    }
    (x, y, x2, y2)
}

fn check_mv_bounds(xpos: i32, ypos: i32, mvx: i32, mvy: i32, mb_size: i32, pitch: usize, aheight: usize, is_halfpel: bool) -> Result<(), i32> {
    let s: i32 = if is_halfpel { 1 } else { 0 };
    let dmv_x = mvx >> s;
    let dmv_y = mvy >> s;
    let cx = mvx & s;
    let cy = mvy & s;
    if xpos + dmv_x < 0 || xpos + dmv_x + mb_size + cx > pitch as i32 || ypos + dmv_y < 0 || ypos + dmv_y + mb_size + cy > aheight as i32 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(())
}

impl Indeo4Decoder {
    fn decode_band(&mut self, gb: &mut GetBitContext, pi: usize, bi: usize) -> Result<(), i32> {
        self.decode_band_hdr(gb, pi, bi)?;
        if self.planes[pi].bands[bi].is_empty {
            return Err(AVERROR_INVALIDDATA);
        }
        let rvmap_sel = self.planes[pi].bands[bi].rvmap_sel;
        let (corr, ncorr) = {
            let b = &self.planes[pi].bands[bi];
            (b.corr, b.num_corr)
        };
        let mut rvmap = self.rvmap_tabs[rvmap_sel].clone();
        for i in 0..ncorr {
            let (i1, i2) = (corr[i * 2] as usize, corr[i * 2 + 1] as usize);
            rvmap.runtab.swap(i1, i2);
            rvmap.valtab.swap(i1, i2);
            if i1 == rvmap.eob_sym as usize || i2 == rvmap.eob_sym as usize {
                rvmap.eob_sym ^= (i1 ^ i2) as u8;
            }
            if i1 == rvmap.esc_sym as usize || i2 == rvmap.esc_sym as usize {
                rvmap.esc_sym ^= (i1 ^ i2) as u8;
            }
        }
        self.rvmap_tabs[rvmap_sel] = rvmap;
        let mut pos_bits = gb.get_bits_count();
        let num_tiles = self.planes[pi].bands[bi].num_tiles;
        let mut result: Result<(), i32> = Ok(());
        for ti in 0..num_tiles {
            let tile_mb = self.planes[pi].bands[bi].tiles[ti].mb_size;
            let band_mb = self.planes[pi].bands[bi].mb_size;
            if tile_mb != band_mb || self.planes[0].bands[0].mb_size < band_mb {
                result = Err(AVERROR_INVALIDDATA);
                break;
            }
            let is_empty = gb.get_bits_le(1) != 0;
            self.planes[pi].bands[bi].tiles[ti].is_empty = is_empty;
            if is_empty {
                result = self.process_empty_tile(pi, bi, ti);
                if result.is_err() {
                    break;
                }
            } else {
                let tsize = {
                    let mut len = 0usize;
                    if gb.get_bits_le(1) != 0 {
                        len = gb.get_bits_le(8) as usize;
                        if len == 255 {
                            len = gb.get_bits_le(24) as usize;
                        }
                    }
                    gb.align_get_bits();
                    len
                };
                if tsize == 0 {
                    result = Err(AVERROR_INVALIDDATA);
                    break;
                }
                self.planes[pi].bands[bi].tiles[ti].data_size = tsize;
                result = self.decode_mb_info(gb, pi, bi, ti);
                if result.is_ok() {
                    result = self.decode_blocks(gb, pi, bi, ti);
                }
                if result.is_err() {
                    break;
                }
                if (((gb.get_bits_count() - pos_bits) >> 3) as usize) != tsize {
                    result = Err(AVERROR_INVALIDDATA);
                    break;
                }
                pos_bits += (tsize as i32) << 3;
            }
        }
        // undo corrections (reverse order)
        {
            let mut rvmap = self.rvmap_tabs[rvmap_sel].clone();
            for i in (0..ncorr).rev() {
                let (i1, i2) = (corr[i * 2] as usize, corr[i * 2 + 1] as usize);
                rvmap.runtab.swap(i1, i2);
                rvmap.valtab.swap(i1, i2);
                if i1 == rvmap.eob_sym as usize || i2 == rvmap.eob_sym as usize {
                    rvmap.eob_sym ^= (i1 ^ i2) as u8;
                }
                if i1 == rvmap.esc_sym as usize || i2 == rvmap.esc_sym as usize {
                    rvmap.esc_sym ^= (i1 ^ i2) as u8;
                }
            }
            self.rvmap_tabs[rvmap_sel] = rvmap;
        }
        gb.align_get_bits();
        result
    }

    fn switch_buffers(&mut self) {
        let is_prev_ref = matches!(self.prev_frame_type, 0 | 1 | 2);
        let is_ref = matches!(self.frame_type, 0 | 1 | 2);
        if is_prev_ref && is_ref {
            std::mem::swap(&mut self.dst_buf, &mut self.ref_buf);
        } else if is_prev_ref {
            std::mem::swap(&mut self.ref_buf, &mut self.b_ref_buf);
            std::mem::swap(&mut self.dst_buf, &mut self.ref_buf);
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        self.decode_pic_hdr(&mut gb)?;
        if self.planes[0].num_bands == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.frame_type == 6 {
            if let Some(f) = self.got_p_frame.take() {
                return Ok(Some(f));
            }
            return Ok(None);
        }
        self.switch_buffers();
        let nonnull = self.frame_type < 5;
        if nonnull {
            self.ref_tiles = self.planes.iter().map(|p| p.bands.iter().map(|b| b.tiles.iter().map(|t| t.mbs.clone()).collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>();
            for p in 0..3 {
                for b in 0..self.planes[p].num_bands {
                    self.decode_band(&mut gb, p, b)?;
                }
            }
        } else {
            if self.is_scalable {
                return Err(AVERROR_INVALIDDATA);
            }
            for p in 0..3 {
                if self.planes[p].bands[0].bufs[self.dst_buf].is_empty() {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }
        if !nonnull {
            return Ok(None);
        }
        let w = self.planes[0].width;
        let h = self.planes[0].height;
        let chw = self.planes[1].width;
        let chh = self.planes[1].height;
        let mut frame = AVFrame::new();
        frame.width = w as i32;
        frame.height = h as i32;
        frame.format = 6; // AV_PIX_FMT_YUV410P
        let mut planes_out: [Vec<u8>; 3] = [vec![0u8; w * h], vec![0u8; chw * chh], vec![0u8; chw * chh]];
        if self.is_scalable {
            self.recompose_haar(&mut planes_out[0], w);
        } else {
            self.output_plane(0, &mut planes_out[0], w);
        }
        self.output_plane(2, &mut planes_out[1], chw);
        self.output_plane(1, &mut planes_out[2], chw);
        for i in 0..3 {
            frame.buf[i] = Some(AVBuffer::from_bytes(&planes_out[i]));
            frame.linesize[i] = (if i == 0 { w } else { chw }) as i32;
        }
        if self.frame_type == 0 {
            while gb.get_bits_le(8) != 0 {
                if gb.bits_left() < 8 {
                    let _ = gb;
                    break;
                }
            }
            let left = gb.get_bits_count() & 0x18;
            gb.skip_bits_long(64 - left);
            if gb.bits_left() > 18 && gb.show_bits_le(21) == 0xB_FFF8 {
                let voff = (gb.get_bits_count() >> 3) as usize;
                if voff < data.len() {
                    let sub = &data[voff..];
                    if let Ok(Some(pf)) = self.decode_frame_inner(sub) {
                        self.got_p_frame = Some(pf);
                        self.p_frame_pending = true;
                    }
                }
            }
        }
        Ok(Some(frame))
    }
}

impl Decoder for Indeo4Decoder {
    fn open(&mut self, _par: &AVCodecParameters) -> Result<(), i32> {
        self.pic_conf = PicConfig4::default();
        self.gop_invalid = false;
        self.opened = true;
        let _ = static_vlcs();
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
                if let Some(f) = self.decode_frame_inner(pkt.data())? {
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_INDEO4
    }
    fn name(&self) -> &'static str {
        "indeo4"
    }
}
