//! VP6 decoder - port of `libavcodec/vp6.c` (plus `vp6data.h`) on the
//! shared [`crate::vp56`] core.
//!
//! VP6F accepts an optional 1-byte extradata: the upper 4 bits are the
//! difference between coded and visible width, the lower 4 bits the same
//! for the height.

#![allow(clippy::all)]

use crate::vp56::*;
use crate::vp56data::*;
use crate::vp6data::*;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_VP6, AV_CODEC_ID_VP6F};
use rustmpeg_util::AVERROR_INVALIDDATA;

const VP6_MAX_HUFF_SIZE: usize = 12;
const AC_DC_HUFF_BITS: i32 = 10;
const RUN_HUFF_BITS: i32 = 8;
const HNODE: i16 = -1;
const FF_HUFFMAN_FLAG_HNODE_FIRST: i32 = 1;

fn be16(data: &[u8], off: usize) -> i32 {
    let mut v = 0i32;
    for i in 0..2 {
        v = (v << 8) | i32::from(data.get(off + i).copied().unwrap_or(0));
    }
    v
}

pub fn parse_header(s: &mut Vp56Decoder, buf: &[u8]) -> Result<i32, i32> {
    let mut parse_filter_info = 0;
    let mut coeff_offset = 0i32;
    let mut vrt_shift = 0i32;
    let mut res = 0i32;
    let b0 = buf.first().copied().unwrap_or(0);
    let separated_coeff = i32::from(b0 & 1);
    if b0 & 0x80 == 0 {
        s.cur_key = true;
    } else {
        s.cur_key = false;
    }
    s.init_dequant(i32::from((b0 >> 1) & 0x3F));

    let mut pos = 0usize;
    let mut buf_size = buf.len();
    if s.cur_key {
        let b1 = buf.get(1).copied().unwrap_or(0);
        let sub_version = i32::from(b1 >> 3);
        if sub_version > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        s.filter_header = i32::from(b1 & 0x06);
        s.interlaced = i32::from(b1 & 1);
        s.def_coeff_reorder = if s.interlaced != 0 {
            IL_COEFF_REORDER
        } else {
            DEF_COEFF_REORDER
        };
        if separated_coeff != 0 || s.filter_header == 0 {
            coeff_offset = be16(buf, 2) - 2;
            pos += 2;
            buf_size = buf_size.saturating_sub(2);
        }
        let rows = i32::from(buf.get(pos + 2).copied().unwrap_or(0));
        let cols = i32::from(buf.get(pos + 3).copied().unwrap_or(0));
        if rows == 0 || cols == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if s.macroblocks.is_empty()
            || 16 * cols != s.coded_width
            || 16 * rows != s.coded_height
        {
            if s.extradata.is_empty()
                && (s.width + 15) / 16 * 16 == 16 * cols
                && (s.height + 15) / 16 * 16 == 16 * rows
            {
                // Properly signalled container cropping (F4V).
                s.coded_width = 16 * cols;
                s.coded_height = 16 * rows;
            } else {
                s.set_dimensions(16 * cols, 16 * rows)?;
                if s.extradata.len() == 1 {
                    let e = s.extradata[0];
                    s.width -= i32::from(e >> 4);
                    s.height -= i32::from(e & 0x0F);
                }
            }
            res = SIZE_CHANGE;
        }

        let start = pos + 6;
        if start > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        s.c.init(&buf[start..])?;
        rac_gets(&mut s.c, 2);
        parse_filter_info = s.filter_header;
        if sub_version < 8 {
            vrt_shift = 5;
        }
        s.sub_version = sub_version;
        s.golden_frame = 0;
    } else {
        if s.sub_version == 0 || s.coded_width == 0 || s.coded_height == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if separated_coeff != 0 || s.filter_header == 0 {
            coeff_offset = be16(buf, 1) - 2;
            pos += 2;
            buf_size = buf_size.saturating_sub(2);
        }
        let start = pos + 1;
        if start > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        s.c.init(&buf[start..])?;
        s.golden_frame = s.c.get();
        if s.filter_header != 0 {
            s.deblock_filtering = s.c.get();
            if s.deblock_filtering != 0 {
                s.c.get();
            }
            if s.sub_version > 7 {
                parse_filter_info = s.c.get();
            }
        }
    }

    if parse_filter_info != 0 {
        if s.c.get() != 0 {
            s.filter_mode = 2;
            s.sample_variance_threshold = rac_gets(&mut s.c, 5) << vrt_shift;
            s.max_vector_length = 2 << rac_gets(&mut s.c, 3);
        } else if s.c.get() != 0 {
            s.filter_mode = 1;
        } else {
            s.filter_mode = 0;
        }
        if s.sub_version > 7 {
            s.filter_selection = rac_gets(&mut s.c, 4);
        } else {
            s.filter_selection = 16;
        }
    }

    s.use_huffman = s.c.get() != 0;

    if coeff_offset != 0 {
        pos = pos.wrapping_add(coeff_offset as usize);
        if pos > buf.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        buf_size = buf_size.saturating_sub(coeff_offset as usize);
        let _ = buf_size;
        if s.use_huffman {
            s.gb.init(&buf[pos..]);
        } else {
            s.cc.init(&buf[pos..])?;
            s.use_cc = true;
        }
    } else {
        s.use_cc = false;
    }
    Ok(res)
}

fn coeff_order_table_init(s: &mut Vp56Decoder) {
    let mut idx = 1usize;
    s.model.coeff_index_to_pos[0] = 0;
    for i in 0..16u8 {
        for pos in 1..64usize {
            if s.model.coeff_reorder[pos] == i {
                s.model.coeff_index_to_pos[idx] = pos as u8;
                idx += 1;
            }
        }
    }
    for idx in 0..64usize {
        let mut max = 0u8;
        for i in 0..=idx {
            let v = s.model.coeff_index_to_pos[i];
            if v > max {
                max = v;
            }
        }
        if s.sub_version > 6 {
            max += 1;
        }
        s.model.coeff_index_to_idct_selector[idx] = max;
    }
}

pub fn default_models_init(s: &mut Vp56Decoder) {
    s.model.vector_dct[0] = 0xA2;
    s.model.vector_dct[1] = 0xA4;
    s.model.vector_sig[0] = 0x80;
    s.model.vector_sig[1] = 0x80;
    s.model.mb_types_stats = DEF_MB_TYPES_STATS;
    s.model.vector_fdv = DEF_FDV_VECTOR_MODEL;
    s.model.vector_pdv = DEF_PDV_VECTOR_MODEL;
    s.model.coeff_runv = DEF_RUNV_COEFF_MODEL;
    s.model.coeff_reorder = s.def_coeff_reorder;
    coeff_order_table_init(s);
}

pub fn parse_vector_models(s: &mut Vp56Decoder) {
    for comp in 0..2usize {
        if s.c.get_prob_branchy(i32::from(SIG_DCT_PCT[comp][0])) != 0 {
            s.model.vector_dct[comp] = rac_gets_nn(&mut s.c);
        }
        if s.c.get_prob_branchy(i32::from(SIG_DCT_PCT[comp][1])) != 0 {
            s.model.vector_sig[comp] = rac_gets_nn(&mut s.c);
        }
    }
    for comp in 0..2usize {
        for node in 0..7usize {
            if s.c.get_prob_branchy(i32::from(PDV_PCT[comp][node])) != 0 {
                s.model.vector_pdv[comp][node] = rac_gets_nn(&mut s.c);
            }
        }
    }
    for comp in 0..2usize {
        for node in 0..8usize {
            if s.c.get_prob_branchy(i32::from(FDV_PCT[comp][node])) != 0 {
                s.model.vector_fdv[comp][node] = rac_gets_nn(&mut s.c);
            }
        }
    }
}

pub fn parse_vector_adjustment(s: &mut Vp56Decoder, vect: &mut Mv) {
    *vect = Mv::default();
    if s.vector_candidate_pos < 2 {
        *vect = s.vector_candidate[0];
    }
    for comp in 0..2usize {
        let mut delta = 0i32;
        if s.c.get_prob_branchy(i32::from(s.model.vector_dct[comp])) != 0 {
            const PROB_ORDER: [usize; 7] = [0, 1, 2, 7, 6, 5, 4];
            for &j in &PROB_ORDER {
                delta |= s.c.get_prob(s.model.vector_fdv[comp][j]) << j;
            }
            if delta & 0xF0 != 0 {
                delta |= s.c.get_prob(s.model.vector_fdv[comp][3]) << 3;
            } else {
                delta |= 8;
            }
        } else {
            delta = rac_get_tree(&mut s.c, &PVA_TREE, &s.model.vector_pdv[comp]);
        }
        if delta != 0 && s.c.get_prob_branchy(i32::from(s.model.vector_sig[comp])) != 0 {
            delta = -delta;
        }
        if comp == 0 {
            vect.x = vect.x.wrapping_add(delta as i16);
        } else {
            vect.y = vect.y.wrapping_add(delta as i16);
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct HuffNode {
    sym: i16,
    n0: i16,
    count: u32,
}

fn huff_cmp(a: &HuffNode, b: &HuffNode) -> std::cmp::Ordering {
    let av = a.count as i64;
    let bv = b.count as i64;
    let v = (av - bv) * 16 + (i64::from(b.sym) - i64::from(a.sym));
    v.cmp(&0)
}

fn get_tree_codes(
    lens: &mut [i8],
    xlat: &mut [u8],
    nodes: &[HuffNode],
    node: usize,
    pl: i32,
    pos: &mut usize,
    no_zero_count: bool,
) {
    let s = nodes[node].sym;
    if s != HNODE || (no_zero_count && nodes[node].count == 0) {
        if *pos < lens.len() {
            lens[*pos] = pl as i8;
            xlat[*pos] = s as u8;
            *pos += 1;
        }
    } else {
        let n0 = nodes[node].n0 as usize;
        get_tree_codes(lens, xlat, nodes, n0, pl + 1, pos, no_zero_count);
        get_tree_codes(lens, xlat, nodes, n0 + 1, pl + 1, pos, no_zero_count);
    }
}

fn huff_build_tree(
    nb_codes: usize,
    nb_bits: i32,
    nodes: &mut [HuffNode],
) -> Result<rustmpeg_bitstream::vlc::VlcTable, i32> {
    let mut sum: i64 = 0;
    for i in 0..nb_codes {
        nodes[i].sym = i as i16;
        nodes[i].n0 = -2;
        sum += i64::from(nodes[i].count);
    }
    if (sum >> 31) != 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    nodes[..nb_codes].sort_by(huff_cmp);
    let flags = FF_HUFFMAN_FLAG_HNODE_FIRST;
    let mut cur_node = nb_codes;
    nodes[nb_codes * 2 - 1].count = 0;
    let mut i = 0usize;
    while i < nb_codes * 2 - 1 {
        let cur_count = nodes[i].count.wrapping_add(nodes[i + 1].count);
        let mut j = cur_node;
        while j > i + 2 {
            if cur_count > nodes[j - 1].count
                || (cur_count == nodes[j - 1].count && (flags & FF_HUFFMAN_FLAG_HNODE_FIRST) == 0)
            {
                break;
            }
            nodes[j] = nodes[j - 1];
            j -= 1;
        }
        nodes[j].sym = HNODE;
        nodes[j].count = cur_count;
        nodes[j].n0 = i as i16;
        cur_node += 1;
        i += 2;
    }
    let mut lens = [0i8; 256];
    let mut xlat = [0u8; 256];
    let mut pos = 0usize;
    get_tree_codes(&mut lens, &mut xlat, nodes, nb_codes * 2 - 2, 0, &mut pos, true);
    if pos == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let syms: Vec<i32> = xlat[..pos].iter().map(|&v| i32::from(v)).collect();
    rustmpeg_bitstream::vlc::VlcTable::init_from_lengths(nb_bits, &lens[..pos], Some(&syms), 0)
}

fn build_huff_tree(
    coeff_model: &[u8],
    map: &[u8],
    size: usize,
    nb_bits: i32,
) -> Result<rustmpeg_bitstream::vlc::VlcTable, i32> {
    let mut nodes = [HuffNode::default(); 2 * VP6_MAX_HUFF_SIZE];
    nodes[size].count = 256;
    for i in 0..size - 1 {
        let tmp_count = nodes[size + i].count;
        let a = (tmp_count as i32 * i32::from(coeff_model[i]) >> 8) as u32;
        let b = (tmp_count as i32 * (255 - i32::from(coeff_model[i])) >> 8) as u32;
        nodes[map[2 * i] as usize].count = a + u32::from(a == 0);
        nodes[map[2 * i + 1] as usize].count = b + u32::from(b == 0);
    }
    huff_build_tree(size, nb_bits, &mut nodes)
}

pub fn parse_coeff_models(s: &mut Vp56Decoder) -> Result<(), i32> {
    let mut def_prob = [0x80u8; 11];

    for pt in 0..2usize {
        for node in 0..11usize {
            if s.c.get_prob_branchy(i32::from(DCCV_PCT[pt][node])) != 0 {
                def_prob[node] = rac_gets_nn(&mut s.c);
                s.model.coeff_dccv[pt][node] = def_prob[node];
            } else if s.cur_key {
                s.model.coeff_dccv[pt][node] = def_prob[node];
            }
        }
    }

    if s.c.get() != 0 {
        for pos in 1..64usize {
            if s.c.get_prob_branchy(i32::from(COEFF_REORDER_PCT[pos])) != 0 {
                s.model.coeff_reorder[pos] = rac_gets(&mut s.c, 4) as u8;
            }
        }
        coeff_order_table_init(s);
    }

    for cg in 0..2usize {
        for node in 0..14usize {
            if s.c.get_prob_branchy(i32::from(RUNV_PCT[cg][node])) != 0 {
                s.model.coeff_runv[cg][node] = rac_gets_nn(&mut s.c);
            }
        }
    }

    for ct in 0..3usize {
        for pt in 0..2usize {
            for cg in 0..6usize {
                for node in 0..11usize {
                    if s.c.get_prob_branchy(i32::from(RACT_PCT[ct][pt][cg][node])) != 0 {
                        def_prob[node] = rac_gets_nn(&mut s.c);
                        s.model.coeff_ract[pt][ct][cg][node] = def_prob[node];
                    } else if s.cur_key {
                        s.model.coeff_ract[pt][ct][cg][node] = def_prob[node];
                    }
                }
            }
        }
    }

    if s.use_huffman {
        for pt in 0..2usize {
            let dccv_model = s.model.coeff_dccv[pt];
            s.dccv_vlc[pt] = Some(build_huff_tree(&dccv_model, &HUFF_COEFF_MAP, 12, AC_DC_HUFF_BITS)?);
            let runv_model = s.model.coeff_runv[pt];
            s.runv_vlc[pt] = Some(build_huff_tree(&runv_model, &HUFF_RUN_MAP, 9, RUN_HUFF_BITS)?);
            for ct in 0..3usize {
                for cg in 0..4usize {
                    let ract_model = s.model.coeff_ract[pt][ct][cg];
                    s.ract_vlc[pt][ct][cg] =
                        Some(build_huff_tree(&ract_model, &HUFF_COEFF_MAP, 12, AC_DC_HUFF_BITS)?);
                }
            }
        }
        s.nb_null = [[0; 2]; 2];
    } else {
        for pt in 0..2usize {
            for ctx in 0..3usize {
                for node in 0..5usize {
                    let v = (i32::from(s.model.coeff_dccv[pt][node]) * DCCV_LC[ctx][node][0] + 128)
                        >> 8;
                    s.model.coeff_dcct[pt][ctx][node] =
                        (v + DCCV_LC[ctx][node][1]).clamp(1, 255) as u8;
                }
            }
        }
    }
    Ok(())
}

fn vp6_get_nb_null(s: &mut Vp56Decoder) -> u32 {
    let mut val = s.gb.get_bits(2);
    if val == 2 {
        val += s.gb.get_bits(2);
    } else if val == 3 {
        val = s.gb.get_bits1() << 2;
        val = 6 + val + s.gb.get_bits(2 + val as i32);
    }
    val
}

pub fn parse_coeff(s: &mut Vp56Decoder) -> Result<(), i32> {
    let mut c = if s.use_cc {
        std::mem::take(&mut s.cc)
    } else {
        std::mem::take(&mut s.c)
    };
    let res = parse_coeff_inner(s, &mut c);
    if s.use_cc {
        s.cc = c;
    } else {
        s.c = c;
    }
    res
}

fn parse_coeff_inner(s: &mut Vp56Decoder, c: &mut VpxRangeCoder) -> Result<(), i32> {
    if c.is_end() {
        return Err(AVERROR_INVALIDDATA);
    }
    let permute = s.idct_scantable;
    let mut pt = 0usize;

    for b in 0..6usize {
        let mut ct = 1i32;
        let mut run = 1usize;
        if b > 3 {
            pt = 1;
        }
        let b6 = B6TO4[b] as usize;
        let ctx = i32::from(s.left_block[b6].not_null_dc)
            + i32::from(s.above_blocks[s.above_block_idx[b]].not_null_dc);
        let mut model1 = s.model.coeff_dccv[pt];
        let dcct = s.model.coeff_dcct[pt][ctx as usize];
        let mut model2 = [0u8; 11];
        model2[..5].copy_from_slice(&dcct);

        let mut coeff_idx = 0usize;
        loop {
            let parse_coeff = if coeff_idx > 1 && ct == 0 {
                1
            } else {
                c.get_prob_branchy(i32::from(model2[0]))
            };
            if parse_coeff != 0 {
                let mut coeff;
                if c.get_prob_branchy(i32::from(model2[2])) != 0 {
                    if c.get_prob_branchy(i32::from(model2[3])) != 0 {
                        let idx = rac_get_tree(c, &PC_TREE, &model1) as usize;
                        coeff = i32::from(COEFF_BIAS[idx + 5]);
                        let mut i = i32::from(COEFF_BIT_LENGTH[idx]);
                        while i >= 0 {
                            coeff += c.get_prob(COEFF_PARSE_TABLE[idx][i as usize]) << i;
                            i -= 1;
                        }
                    } else if c.get_prob_branchy(i32::from(model2[4])) != 0 {
                        coeff = 3 + c.get_prob(model1[5]);
                    } else {
                        coeff = 2;
                    }
                    ct = 2;
                } else {
                    ct = 1;
                    coeff = 1;
                }
                let sign = c.get();
                coeff = (coeff ^ -sign) + sign;
                if coeff_idx != 0 {
                    coeff = coeff.wrapping_mul(s.dequant_ac);
                }
                let idx = s.model.coeff_index_to_pos[coeff_idx] as usize;
                s.block_coeff[b][permute[idx] as usize] = coeff as i16;
                run = 1;
            } else {
                ct = 0;
                if coeff_idx > 0 {
                    if c.get_prob_branchy(i32::from(model2[1])) == 0 {
                        break;
                    }
                    let model3 = s.model.coeff_runv[usize::from(coeff_idx >= 6)];
                    run = rac_get_tree(c, &PCR_TREE, &model3) as usize;
                    if run == 0 {
                        run = 9;
                        for i in 0..6usize {
                            run += (c.get_prob(model3[i + 8]) as usize) << i;
                        }
                    }
                }
            }
            coeff_idx += run;
            if coeff_idx >= 64 {
                break;
            }
            let cg = COEFF_GROUPS[coeff_idx] as usize;
            model1 = s.model.coeff_ract[pt][ct as usize][cg];
            model2 = model1;
        }

        let nn = u8::from(s.block_coeff[b][0] != 0);
        s.left_block[b6].not_null_dc = nn;
        s.above_blocks[s.above_block_idx[b]].not_null_dc = nn;
        s.idct_selector[b] = i32::from(s.model.coeff_index_to_idct_selector[coeff_idx.min(63)]);
    }
    Ok(())
}

fn vlc_get(
    gb: &mut BitRd,
    vl: &rustmpeg_bitstream::vlc::VlcTable,
    bits: i32,
    max_depth: i32,
) -> i32 {
    let start = gb.pos();
    let mut base = 0usize;
    let mut level_bits = bits;
    let mut lookups = 0i32;
    loop {
        lookups += 1;
        if !(1..=32).contains(&level_bits) {
            gb.set_pos(start);
            return -1;
        }
        let idx = gb.show_bits(level_bits) as usize;
        let elem = match vl.table().get(base.wrapping_add(idx)) {
            Some(e) => *e,
            None => {
                gb.set_pos(start);
                return -1;
            }
        };
        if elem.len > 0 {
            gb.skip_bits(elem.len);
            return elem.sym;
        }
        if elem.len == 0 || lookups >= max_depth {
            gb.set_pos(start);
            return -1;
        }
        gb.skip_bits(level_bits);
        base = elem.sym as usize;
        level_bits = -elem.len;
    }
}

pub fn parse_coeff_huffman(s: &mut Vp56Decoder) -> Result<(), i32> {
    let dccv = std::mem::take(&mut s.dccv_vlc);
    let runv = std::mem::take(&mut s.runv_vlc);
    let ract = std::mem::take(&mut s.ract_vlc);
    let res = parse_coeff_huffman_inner(s, &dccv, &runv, &ract);
    s.dccv_vlc = dccv;
    s.runv_vlc = runv;
    s.ract_vlc = ract;
    res
}

type VlcSlots<const N: usize> = [Option<rustmpeg_bitstream::vlc::VlcTable>; N];

fn parse_coeff_huffman_inner(
    s: &mut Vp56Decoder,
    dccv: &VlcSlots<2>,
    runv: &VlcSlots<2>,
    ract: &[[VlcSlots<4>; 3]; 2],
) -> Result<(), i32> {
    let permute = s.idct_scantable;
    let mut pt = 0usize;

    for b in 0..6usize {
        let mut ct = 0usize;
        if b > 3 {
            pt = 1;
        }
        let mut vlc_coeff = dccv[pt].as_ref().ok_or(AVERROR_INVALIDDATA)?;

        let mut coeff_idx = 0usize;
        loop {
            let mut run = 1usize;
            if coeff_idx < 2 && s.nb_null[coeff_idx][pt] != 0 {
                s.nb_null[coeff_idx][pt] -= 1;
                if coeff_idx != 0 {
                    break;
                }
            } else {
                if s.gb.bits_left() <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let coeff = vlc_get(&mut s.gb, vlc_coeff, AC_DC_HUFF_BITS, 2);
                if coeff == 0 {
                    if coeff_idx != 0 {
                        let pt2 = usize::from(coeff_idx >= 6);
                        let runv = runv[pt2].as_ref().ok_or(AVERROR_INVALIDDATA)?;
                        run += vlc_get(&mut s.gb, runv, RUN_HUFF_BITS, 1) as usize;
                        if run >= 9 {
                            run += s.gb.get_bits(6) as usize;
                        }
                    } else {
                        s.nb_null[0][pt] = vp6_get_nb_null(s);
                    }
                    ct = 0;
                } else if coeff == 11 {
                    if coeff_idx == 1 {
                        s.nb_null[1][pt] = vp6_get_nb_null(s);
                    }
                    break;
                } else {
                    let mut coeff2 = i32::from(COEFF_BIAS[coeff as usize]);
                    if coeff > 4 {
                        coeff2 += s.gb.get_bits(if coeff <= 9 { coeff - 4 } else { 11 }) as i32;
                    }
                    ct = (1 + i32::from(coeff2 > 1)) as usize;
                    let sign = s.gb.get_bits1() as i32;
                    coeff2 = (coeff2 ^ -sign) + sign;
                    if coeff_idx != 0 {
                        coeff2 = coeff2.wrapping_mul(s.dequant_ac);
                    }
                    let idx = s.model.coeff_index_to_pos[coeff_idx] as usize;
                    s.block_coeff[b][permute[idx] as usize] = coeff2 as i16;
                }
            }
            coeff_idx += run;
            if coeff_idx >= 64 {
                break;
            }
            let cg = (COEFF_GROUPS[coeff_idx] as usize).min(3);
            vlc_coeff = ract[pt][ct][cg].as_ref().ok_or(AVERROR_INVALIDDATA)?;
        }
        s.idct_selector[b] = i32::from(s.model.coeff_index_to_idct_selector[coeff_idx.min(63)]);
    }
    Ok(())
}

/// On2 VP6 decoder (`AV_CODEC_ID_VP6`, `AV_CODEC_ID_VP6F`, `AV_CODEC_ID_VP6A`).
pub struct Vp6Decoder {
    inner: Vp56Decoder,
    codec_id: i32,
}

impl Default for Vp6Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp6Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Vp56Decoder::new(Kind::Vp6),
            codec_id: AV_CODEC_ID_VP6,
        }
    }

    #[must_use]
    pub fn new_flash() -> Self {
        Self {
            inner: Vp56Decoder::new(Kind::Vp6f),
            codec_id: AV_CODEC_ID_VP6F,
        }
    }

}

impl rustmpeg_codec_core::traits::Decoder for Vp6Decoder {
    fn open(&mut self, par: &rustmpeg_codec_core::codec_par::AVCodecParameters) -> Result<(), i32> {
        self.inner.open(par)
    }

    fn send_packet(&mut self, packet: Option<&rustmpeg_util::AVPacket>) -> Result<(), i32> {
        self.inner.send_packet(packet)
    }

    fn receive_frame(&mut self) -> Result<rustmpeg_util::AVFrame, i32> {
        self.inner.receive_frame()
    }

    fn flush(&mut self) {
        self.inner.flush();
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        "vp6"
    }
}




