//! VP5 decoder - port of `libavcodec/vp5.c` (plus its tables from
//! `libavcodec/vp5data.h`) on the shared [`crate::vp56`] core.

#![allow(clippy::all)]

use crate::vp5data::*;
use crate::vp56::*;
use crate::vp56data::*;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP5;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_INVALIDDATA};

pub fn parse_header(s: &mut Vp56Decoder, buf: &[u8]) -> Result<i32, i32> {
    s.c.init(buf)?;
    if s.c.get() == 0 {
        s.cur_key = true;
    } else {
        s.cur_key = false;
    }
    s.c.get();
    let q = rac_gets(&mut s.c, 6);
    s.init_dequant(q);
    if s.cur_key {
        rac_gets(&mut s.c, 8);
        if rac_gets(&mut s.c, 5) > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        rac_gets(&mut s.c, 2);
        s.interlaced = rac_gets(&mut s.c, 1);
        let rows = rac_gets(&mut s.c, 8);
        let cols = rac_gets(&mut s.c, 8);
        if rows == 0 || cols == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let render_y = rac_gets(&mut s.c, 8);
        let render_x = rac_gets(&mut s.c, 8);
        if render_x == 0 || render_x > cols || render_y == 0 || render_y > rows {
            return Err(AVERROR_INVALIDDATA);
        }
        rac_gets(&mut s.c, 2);
        if s.macroblocks.is_empty()
            || 16 * cols != s.coded_width
            || 16 * rows != s.coded_height
        {
            s.set_dimensions(16 * cols, 16 * rows)?;
            return Ok(SIZE_CHANGE);
        }
    } else if s.macroblocks.is_empty() {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(0)
}

pub fn parse_vector_adjustment(s: &mut Vp56Decoder, vect: &mut Mv) {
    for comp in 0..2usize {
        let mut delta = 0i32;
        if s.c.get_prob_branchy(i32::from(s.model.vector_dct[comp])) != 0 {
            let sign = s.c.get_prob(s.model.vector_sig[comp]);
            let mut di = s.c.get_prob(s.model.vector_pdi[comp][0]);
            di |= s.c.get_prob(s.model.vector_pdi[comp][1]) << 1;
            delta = rac_get_tree(&mut s.c, &PVA_TREE, &s.model.vector_pdv[comp]);
            delta = di | (delta << 2);
            delta = (delta ^ -sign) + sign;
        }
        if comp == 0 {
            vect.x = delta as i16;
        } else {
            vect.y = delta as i16;
        }
    }
}

pub fn parse_vector_models(s: &mut Vp56Decoder) {
    for comp in 0..2usize {
        for node in 0..4usize {
            if s.c.get_prob_branchy(i32::from(VMC_PCT[comp][node])) != 0 {
                let v = rac_gets_nn(&mut s.c);
                match node {
                    0 => s.model.vector_dct[comp] = v,
                    1 => s.model.vector_sig[comp] = v,
                    2 => s.model.vector_pdi[comp][0] = v,
                    _ => s.model.vector_pdi[comp][1] = v,
                }
            }
        }
    }
    for comp in 0..2usize {
        for node in 0..7usize {
            if s.c.get_prob_branchy(i32::from(VMC_PCT[comp][4 + node])) != 0 {
                s.model.vector_pdv[comp][node] = rac_gets_nn(&mut s.c);
            }
        }
    }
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

    for pt in 0..2usize {
        for ctx in 0..36usize {
            for node in 0..5usize {
                let v = (i32::from(s.model.coeff_dccv[pt][node]) * i32::from(DCCV_LC[node][ctx][0])
                    + 128)
                    >> 8;
                s.model.coeff_dcct[pt][ctx][node] =
                    (v + i32::from(DCCV_LC[node][ctx][1])).clamp(1, 254) as u8;
            }
        }
    }

    for ct in 0..3usize {
        for pt in 0..2usize {
            for cg in 0..3usize {
                for ctx in 0..6usize {
                    for node in 0..5usize {
                        let v = (i32::from(s.model.coeff_ract[pt][ct][cg][node])
                            * i32::from(RACT_LC[ct][cg][node][ctx][0])
                            + 128)
                            >> 8;
                        s.model.coeff_acct[pt][ct][cg][ctx][node] =
                            (v + i32::from(RACT_LC[ct][cg][node][ctx][1])).clamp(1, 254) as u8;
                    }
                }
            }
        }
    }
    Ok(())
}

pub fn parse_coeff(s: &mut Vp56Decoder) -> Result<(), i32> {
    if s.c.is_end() {
        return Err(AVERROR_INVALIDDATA);
    }
    let permute = s.idct_scantable;
    let mut pt = 0usize;

    for b in 0..6usize {
        let mut ct = 1i32;
        if b > 3 {
            pt = 1;
        }
        let b6 = B6TO4[b] as usize;
        let ctx = 6 * i32::from(s.coeff_ctx[b6][0])
            + i32::from(s.above_blocks[s.above_block_idx[b]].not_null_dc);
        let mut model1 = s.model.coeff_dccv[pt];
        let dcct = s.model.coeff_dcct[pt][ctx as usize];
        let mut model2 = [0u8; 11];
        model2[..5].copy_from_slice(&dcct);

        let mut coeff_idx = 0usize;
        loop {
            if s.c.get_prob_branchy(i32::from(model2[0])) != 0 {
                let mut coeff;
                let sign;
                if s.c.get_prob_branchy(i32::from(model2[2])) != 0 {
                    if s.c.get_prob_branchy(i32::from(model2[3])) != 0 {
                        s.coeff_ctx[b6][coeff_idx] = 4;
                        let idx = rac_get_tree(&mut s.c, &PC_TREE, &model1) as usize;
                        sign = s.c.get();
                        coeff = i32::from(COEFF_BIAS[idx + 5]);
                        let mut i = i32::from(COEFF_BIT_LENGTH[idx]);
                        while i >= 0 {
                            coeff += s.c.get_prob(COEFF_PARSE_TABLE[idx][i as usize]) << i;
                            i -= 1;
                        }
                    } else {
                        if s.c.get_prob_branchy(i32::from(model2[4])) != 0 {
                            coeff = 3 + s.c.get_prob(model1[5]);
                            s.coeff_ctx[b6][coeff_idx] = 3;
                        } else {
                            coeff = 2;
                            s.coeff_ctx[b6][coeff_idx] = 2;
                        }
                        sign = s.c.get();
                    }
                    ct = 2;
                } else {
                    ct = 1;
                    s.coeff_ctx[b6][coeff_idx] = 1;
                    sign = s.c.get();
                    coeff = 1;
                }
                coeff = (coeff ^ -sign) + sign;
                if coeff_idx != 0 {
                    coeff *= s.dequant_ac;
                }
                s.block_coeff[b][permute[coeff_idx] as usize] = coeff as i16;
            } else {
                if ct != 0 {
                    let br = s.c.get_prob_branchy(i32::from(model2[1]));
                    if br == 0 {
                        break;
                    }
                }
                ct = 0;
                s.coeff_ctx[b6][coeff_idx] = 0;
            }
            coeff_idx += 1;
            if coeff_idx >= 64 {
                break;
            }
            let cg = if COEFF_GROUPS[coeff_idx] < 0 {
                0
            } else {
                COEFF_GROUPS[coeff_idx] as usize
            };
            let ctx = s.coeff_ctx[b6][coeff_idx] as usize;
            model1 = s.model.coeff_ract[pt][ct as usize][cg];
            if cg > 2 {
                model2 = model1;
            } else {
                let acct = s.model.coeff_acct[pt][ct as usize][cg][ctx];
                model2[..5].copy_from_slice(&acct);
            }
        }

        let ctx_last = i32::from(s.coeff_ctx_last[b6]).min(24);
        s.coeff_ctx_last[b6] = coeff_idx as u8;
        if (coeff_idx as i32) < ctx_last {
            for i in coeff_idx..=ctx_last as usize {
                s.coeff_ctx[b6][i] = 5;
            }
        }
        s.above_blocks[s.above_block_idx[b]].not_null_dc = s.coeff_ctx[b6][0];
        s.idct_selector[b] = 63;
    }
    Ok(())
}

pub fn default_models_init(s: &mut Vp56Decoder) {
    for i in 0..2usize {
        s.model.vector_sig[i] = 0x80;
        s.model.vector_dct[i] = 0x80;
        s.model.vector_pdi[i][0] = 0x55;
        s.model.vector_pdi[i][1] = 0x80;
    }
    s.model.mb_types_stats = DEF_MB_TYPES_STATS;
    s.model.vector_pdv = [[0x80; 7]; 2];
}

/// On2 VP5 decoder.
pub struct Vp5Decoder {
    inner: Vp56Decoder,
}

impl Default for Vp5Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Vp5Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Vp56Decoder::new(Kind::Vp5),
        }
    }
}

impl Decoder for Vp5Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.inner.open(par)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        self.inner.send_packet(packet)
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        self.inner.receive_frame()
    }

    fn flush(&mut self) {
        self.inner.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VP5
    }

    fn name(&self) -> &'static str {
        "vp5"
    }
}

