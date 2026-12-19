//! `dts2pts` bitstream filter (`libavcodec/bsf/dts2pts.c`, release/9.1).
//!
//! Derives presentation timestamps by reordering DTS from supported streams:
//! H.264 and HEVC access units are parsed (POC, MMCO, DPB) and every packet's
//! POC is matched against a tree of decode timestamps to reconstruct PTS.
//!
//! The port follows the C code literally: the same POC bookkeeping
//! (`ff_h264_init_poc` from `libavcodec/h264_parse.c` and
//! `ff_hevc_compute_poc2` from `libavcodec/hevc/ps.c`), the same
//! `AVTreeNode` keyed by `(poc, gop)` (here a [`BTreeMap`]), the same
//! `AVFifo` of pending frames (capacity `H264_MAX_DPB_FRAMES * 2 * 2` = 64 for
//! H.264, `HEVC_MAX_DPB_SIZE * 2` = 32 for HEVC), the same eviction of stale
//! nodes after `MAX_DAMAGED_FRAMES` misses, and the same EOF timestamp
//! regeneration from the previous POC.
//!
//! Interface mapping: the C filter pulls packets (`ff_bsf_get_packet`) in a
//! loop until the FIFO is full and then emits one frame. Here [`filter`] is
//! push based: it processes one packet and, once the FIFO is full, emits one
//! frame. End of stream is signalled by calling [`Dts2PtsBsf::drain`]
//! repeatedly (the C `AVERROR_EOF` iterations, with `s->eof` set), until it
//! returns `Ok(None)`.
//!
//! Supported codecs: H.264 and HEVC (`AV_CODEC_ID_H264`, `AV_CODEC_ID_HEVC`);
//! any other codec returns `AVERROR(EINVAL)` from `init` (the codec list check
//! of `av_bsf_init`; the `AVERROR_BUG` arm of `dts2pts_init` is unreachable
//! through the public API).
//!
//! Limits (documented, not tested against the oracle): H.264 field pictures
//! (`picture_structure != 3`) follow the C code but no available encoder
//! produced PAFF streams for fixtures; HEVC multilayer (`nuh_layer_id > 0`)
//! streams are not supported by the local CBS subset (single-layer VPS
//! extensions only); `AVERROR(ENOMEM)` paths cannot fail in safe Rust, so
//! they are infallible here.

use std::collections::{BTreeMap, VecDeque};

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H264, AV_CODEC_ID_HEVC};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::error::{averror, AVERROR_INVALIDDATA, AV_NOPTS_VALUE};
use rustmpeg_util::AVPacket;

use crate::filter_units::{h2645_packet_split, split_avcc_extradata, NalUnit};
use crate::h264_cbs::{
    self, CbsReader, H264RawPps, H264RawSliceHeader, H264RawSps, H264_MAX_MMCO_COUNT,
};
use crate::h265_cbs::{
    self, H265Cbs, HEVC_NAL_BLA_W_LP, HEVC_NAL_CRA_NUT, HEVC_NAL_IDR_N_LP, HEVC_NAL_IDR_W_RADL,
};

/// `H264_MAX_DPB_FRAMES` (libavcodec/h264.h).
const H264_MAX_DPB_FRAMES: i32 = 16;
/// `HEVC_MAX_DPB_SIZE` (libavcodec/hevc/hevc.h).
const HEVC_MAX_DPB_SIZE: i32 = 16;

/// Damaged frames leave their up to 2 timestamp nodes behind unconsumed.
/// This many damaged frames are tolerated before the oldest leftovers are
/// evicted; no timestamp of a valid frame is lost below this.
const MAX_DAMAGED_FRAMES: i32 = 32;

/// `INT_MIN`/`INT_MAX` of the C code.
const INT_MIN: i32 = i32::MIN;
const INT_MAX: i32 = i32::MAX;

/// `PICT_FRAME`/`PICT_TOP_FIELD`/`PICT_BOTTOM_FIELD` (libavcodec/mpegutils.h).
const PICT_TOP_FIELD: i32 = 1;
const PICT_BOTTOM_FIELD: i32 = 2;
const PICT_FRAME: i32 = 3;

// HEVC NAL unit types used by the slice classification.
const HEVC_NAL_TSA_N: u32 = 2;
const HEVC_NAL_STSA_N: u32 = 4;
const HEVC_NAL_RADL_N: u32 = 6;
const HEVC_NAL_RADL_R: u32 = 7;
const HEVC_NAL_RASL_N: u32 = 8;
const HEVC_NAL_RASL_R: u32 = 9;

// ---------------------------------------------------------------------------
// Timestamp nodes and pending frames
// ---------------------------------------------------------------------------

/// `DTS2PTSNode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Dts2PtsNode {
    dts: i64,
    duration: i64,
    poc: i32,
    gop: i32,
    /// Insertion order, evicting the stalest node first.
    serial: i64,
}

/// `DTS2PTSFrame`.
#[derive(Clone, Debug)]
struct Dts2PtsFrame {
    pkt: AVPacket,
    poc: i32,
    poc_diff: i32,
    gop: i32,
}

/// `cmp_insert`/`cmp_find` order: POC first, then GOP. The C tree stores
/// elements in this order; a [`BTreeMap`] keyed by `(poc, gop)` is the exact
/// equivalent (the C code never relies on the tree's layout, only on ordered
/// lookup, so the AVL balancing is unobservable).
type TreeKey = (i32, i32);

// ---------------------------------------------------------------------------
// Shared state (DTS2PTSContext minus the codec-specific union)
// ---------------------------------------------------------------------------

struct Common {
    root: BTreeMap<TreeKey, Dts2PtsNode>,
    fifo: VecDeque<Dts2PtsFrame>,
    fifo_size: i32,
    nb_nodes: i32,
    nb_pending: i32,
    serial: i64,
    nb_frame: i32,
    gop: i32,
    eof: bool,
}

impl Common {
    fn new() -> Self {
        Self {
            root: BTreeMap::new(),
            fifo: VecDeque::new(),
            fifo_size: 0,
            nb_nodes: 0,
            nb_pending: 0,
            serial: 0,
            nb_frame: 0,
            gop: 0,
            eof: false,
        }
    }

    /// `dec_poc` callback: every node's POC is shifted by `dec`. A uniform
    /// shift preserves the ordering, so rebuilding the map is exact.
    fn dec_poc(&mut self, dec: i32) {
        let old = std::mem::take(&mut self.root);
        for (_, mut node) in old {
            node.poc = node.poc.wrapping_sub(dec);
            self.root.insert((node.poc, node.gop), node);
        }
    }

    /// `alloc_and_insert_node`: inserts `poc_diff` consecutive POC entries.
    /// Duplicate keys overwrite the existing node content (the C code
    /// replaces `*ret = *poc_node` and keeps `nb_nodes`).
    fn alloc_and_insert_node(
        &mut self,
        mut ts: i64,
        duration: i64,
        mut poc: i32,
        poc_diff: i32,
        gop: i32,
    ) {
        for i in 0..poc_diff {
            if i > 0 && ts != AV_NOPTS_VALUE {
                ts = ts.wrapping_add(duration / i64::from(poc_diff));
            }
            let node = Dts2PtsNode {
                dts: ts,
                duration,
                poc,
                gop,
                serial: self.serial,
            };
            self.serial = self.serial.wrapping_add(1);
            if self.root.insert((poc, gop), node).is_none() {
                self.nb_nodes += 1;
            }
            poc = poc.wrapping_add(1);
        }
    }

    /// `av_tree_find(root, &frame, cmp_find, next)` followed by the fallback
    /// selection of `dts2pts_filter`.
    fn find_for_frame(&self, frame: &Dts2PtsFrame) -> Option<Dts2PtsNode> {
        let key = (frame.poc, frame.gop);
        if let Some(node) = self.root.get(&key) {
            return Some(*node);
        }
        // next[1] = first element greater than the key.
        let next1 = self
            .root
            .range((std::ops::Bound::Excluded(key), std::ops::Bound::Unbounded))
            .next()
            .map(|(_, n)| *n);
        // next[0] = last element smaller than the key.
        let next0 = self
            .root
            .range((std::ops::Bound::Unbounded, std::ops::Bound::Excluded(key)))
            .next_back()
            .map(|(_, n)| *n);

        let mut candidate = next1;
        if candidate.is_none_or(|n| n.poc != frame.poc) {
            candidate = next0;
        }
        candidate.filter(|n| n.poc == frame.poc)
    }

    /// `dts2pts_filter` after the FIFO read: reconstruct the PTS of one frame.
    fn output_frame(&mut self) -> AVPacket {
        let frame = self.fifo.pop_front().expect("FIFO is non-empty");
        self.nb_pending = self.nb_pending.wrapping_sub(frame.poc_diff);
        let (frame_poc, frame_poc_diff, frame_gop) = (frame.poc, frame.poc_diff, frame.gop);

        let mut poc_node = self.find_for_frame(&frame);
        let mut out = frame.pkt;

        if poc_node.is_some() {
            let node = poc_node.expect("checked");
            out.pts = node.dts;
            if !self.eof {
                let mut dup_poc = frame_poc.wrapping_add(1);
                let mut dup_diff = frame_poc_diff;
                let mut dts = out.pts;
                while dup_diff > 0 {
                    if let Some(cur) = poc_node {
                        if cur.dts == dts {
                            if dts != AV_NOPTS_VALUE {
                                let step = if frame_poc_diff != 0 {
                                    cur.duration / i64::from(frame_poc_diff)
                                } else {
                                    0
                                };
                                dts = dts.wrapping_add(step);
                            }
                            self.root.remove(&(cur.poc, cur.gop));
                            self.nb_nodes = self.nb_nodes.wrapping_sub(1);
                            poc_node = self.root.get(&(dup_poc, frame_gop)).copied();
                        }
                    }
                    dup_poc = dup_poc.wrapping_add(1);
                    dup_diff = dup_diff.wrapping_sub(1);
                }
            }
        } else if self.eof && frame_poc > INT_MIN {
            let dup_key = (frame_poc.wrapping_sub(1), frame_gop);
            let node = self.root.get(&dup_key).copied();
            if let Some(node) = node {
                if node.poc == dup_key.0 {
                    out.pts = node.dts;
                    if out.pts != AV_NOPTS_VALUE {
                        out.pts = out.pts.wrapping_add(node.duration);
                    }
                    // Queueing frame for POC ... generated from POC ...
                    self.alloc_and_insert_node(
                        out.pts,
                        out.duration,
                        frame_poc,
                        frame_poc_diff,
                        frame_gop,
                    );
                }
            }
        }
        // else: "No timestamp for POC %d in tree" (warning only).

        // Keep the leftovers of up to MAX_DAMAGED_FRAMES frames, then evict
        // the nodes unconsumed the longest. At EOF nodes are deliberately
        // kept to regenerate timestamps from.
        while !self.eof
            && self.nb_nodes > self.nb_pending.wrapping_add(2 * MAX_DAMAGED_FRAMES)
        {
            let Some(stale_key) = self
                .root
                .iter()
                .min_by_key(|(_, n)| n.serial)
                .map(|(k, _)| *k)
            else {
                break;
            };
            self.root.remove(&stale_key);
            self.nb_nodes = self.nb_nodes.wrapping_sub(1);
        }

        out
    }

    /// `dts2pts_flush` bookkeeping (the FIFO packets are dropped by the
    /// caller through `AVPacket` ownership).
    fn flush(&mut self) {
        self.fifo.clear();
        self.root.clear();
        self.nb_nodes = 0;
        self.nb_pending = 0;
        self.eof = false;
        self.gop = 0;
    }
}

// ---------------------------------------------------------------------------
// H.264
// ---------------------------------------------------------------------------

/// `H264POCContext` (libavcodec/h264_parse.h).
#[derive(Clone, Debug, Default)]
struct H264PocContext {
    poc_lsb: i32,
    poc_msb: i32,
    delta_poc_bottom: i32,
    delta_poc: [i32; 2],
    frame_num: i32,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    frame_num_offset: i32,
    prev_frame_num_offset: i32,
    prev_frame_num: i32,
}

/// The subset of `SPS` (libavcodec/h264_ps.h) that `ff_h264_init_poc` reads,
/// filled from the active CBS SPS exactly like `h264_filter` does.
#[derive(Clone, Debug)]
struct PocSps {
    frame_mbs_only_flag: u8,
    log2_max_frame_num: i32,
    poc_type: i32,
    log2_max_poc_lsb: i32,
    offset_for_non_ref_pic: i32,
    offset_for_top_to_bottom_field: i32,
    poc_cycle_length: i32,
    offset_for_ref_frame: [i32; 256],
}

impl Default for PocSps {
    fn default() -> Self {
        Self {
            frame_mbs_only_flag: 0,
            log2_max_frame_num: 0,
            poc_type: 0,
            log2_max_poc_lsb: 0,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            poc_cycle_length: 0,
            offset_for_ref_frame: [0; 256],
        }
    }
}

impl PocSps {
    fn from_sps(sps: &H264RawSps) -> Self {
        let mut out = Self::default();
        out.frame_mbs_only_flag = sps.frame_mbs_only_flag;
        out.log2_max_frame_num = i32::from(sps.log2_max_frame_num_minus4) + 4;
        out.poc_type = i32::from(sps.pic_order_cnt_type);
        out.log2_max_poc_lsb = i32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
        out.offset_for_non_ref_pic = sps.offset_for_non_ref_pic;
        out.offset_for_top_to_bottom_field = sps.offset_for_top_to_bottom_field;
        out.poc_cycle_length = i32::from(sps.num_ref_frames_in_pic_order_cnt_cycle);
        for j in 0..out.poc_cycle_length as usize {
            out.offset_for_ref_frame[j] = sps.offset_for_ref_frame[j];
        }
        out
    }
}

/// `ff_h264_init_poc` (libavcodec/h264_parse.c).
fn h264_init_poc(
    pic_field_poc: &mut [i32; 2],
    pic_poc: &mut i32,
    sps: &PocSps,
    pc: &mut H264PocContext,
    picture_structure: i32,
    nal_ref_idc: i32,
) -> Result<(), i32> {
    let max_frame_num = 1i32 << sps.log2_max_frame_num;
    let mut field_poc: [i64; 2];

    pc.frame_num_offset = pc.prev_frame_num_offset;
    if pc.frame_num < pc.prev_frame_num {
        pc.frame_num_offset = pc.frame_num_offset.wrapping_add(max_frame_num);
    }

    if sps.poc_type == 0 {
        let max_poc_lsb = 1i32 << sps.log2_max_poc_lsb;
        if pc.prev_poc_lsb < 0 {
            pc.prev_poc_lsb = pc.poc_lsb;
        }

        if pc.poc_lsb < pc.prev_poc_lsb && pc.prev_poc_lsb.wrapping_sub(pc.poc_lsb) >= max_poc_lsb / 2 {
            pc.poc_msb = pc.prev_poc_msb.wrapping_add(max_poc_lsb);
        } else if pc.poc_lsb > pc.prev_poc_lsb && pc.prev_poc_lsb.wrapping_sub(pc.poc_lsb) < -max_poc_lsb / 2 {
            pc.poc_msb = pc.prev_poc_msb.wrapping_sub(max_poc_lsb);
        } else {
            pc.poc_msb = pc.prev_poc_msb;
        }
        let f = pc.poc_msb.wrapping_add(pc.poc_lsb);
        field_poc = [i64::from(f), i64::from(f)];
        if picture_structure == PICT_FRAME {
            field_poc[1] = field_poc[1].wrapping_add(i64::from(pc.delta_poc_bottom));
        }
    } else if sps.poc_type == 1 {
        let abs_frame_num;
        if sps.poc_cycle_length != 0 {
            abs_frame_num = pc.frame_num_offset.wrapping_add(pc.frame_num);
        } else {
            abs_frame_num = 0;
        }
        let abs_frame_num = if nal_ref_idc == 0 && abs_frame_num > 0 {
            abs_frame_num - 1
        } else {
            abs_frame_num
        };

        let mut expected_delta_per_poc_cycle: i64 = 0;
        for i in 0..sps.poc_cycle_length as usize {
            expected_delta_per_poc_cycle = expected_delta_per_poc_cycle.wrapping_add(i64::from(sps.offset_for_ref_frame[i]));
        }

        let expectedpoc: i64;
        if abs_frame_num > 0 {
            let poc_cycle_cnt = (abs_frame_num - 1) / sps.poc_cycle_length;
            let frame_num_in_poc_cycle = (abs_frame_num - 1) % sps.poc_cycle_length;

            let mut e = i64::from(poc_cycle_cnt).wrapping_mul(expected_delta_per_poc_cycle);
            for i in 0..=frame_num_in_poc_cycle as usize {
                e = e.wrapping_add(i64::from(sps.offset_for_ref_frame[i]));
            }
            expectedpoc = e;
        } else {
            expectedpoc = 0;
        }

        let expectedpoc = if nal_ref_idc == 0 {
            expectedpoc.wrapping_add(i64::from(sps.offset_for_non_ref_pic))
        } else {
            expectedpoc
        };

        field_poc = [0; 2];
        field_poc[0] = expectedpoc.wrapping_add(i64::from(pc.delta_poc[0]));
        field_poc[1] = field_poc[0].wrapping_add(i64::from(sps.offset_for_top_to_bottom_field));

        if picture_structure == PICT_FRAME {
            field_poc[1] = field_poc[1].wrapping_add(i64::from(pc.delta_poc[1]));
        }
    } else {
        let mut poc = 2i32.wrapping_mul(pc.frame_num_offset.wrapping_add(pc.frame_num));
        if nal_ref_idc == 0 {
            poc = poc.wrapping_sub(1);
        }
        field_poc = [i64::from(poc), i64::from(poc)];
    }

    if field_poc[0] != i64::from(field_poc[0] as i32)
        || field_poc[1] != i64::from(field_poc[1] as i32)
    {
        return Err(AVERROR_INVALIDDATA);
    }

    if picture_structure != PICT_BOTTOM_FIELD {
        pic_field_poc[0] = field_poc[0] as i32;
    }
    if picture_structure != PICT_TOP_FIELD {
        pic_field_poc[1] = field_poc[1] as i32;
    }
    *pic_poc = pic_field_poc[0].min(pic_field_poc[1]);

    Ok(())
}

/// One decomposed H.264 unit of an access unit: only units of the
/// `decompose_unit_types` list carry a parsed header.
struct H264ParsedUnit {
    type_: u32,
    header: Option<H264RawSliceHeader>,
}

/// `CodedBitstreamH264Context` state kept between packets.
struct H264DtsState {
    poc: H264PocContext,
    sps: PocSps,
    poc_diff: i32,
    last_poc: i32,
    highest_poc: i32,
    picture_structure: i32,

    cbs_sps: Vec<Option<H264RawSps>>,
    cbs_pps: Vec<Option<H264RawPps>>,
    active_sps: Option<usize>,
    last_slice_nal_unit_type: u32,
    mp4: bool,
    nal_length_size: usize,
}

impl H264DtsState {
    fn new() -> Self {
        Self {
            poc: H264PocContext::default(),
            sps: PocSps::default(),
            poc_diff: 0,
            last_poc: INT_MIN,
            highest_poc: INT_MIN,
            picture_structure: 0,
            cbs_sps: vec![None; 32],
            cbs_pps: vec![None; 256],
            active_sps: None,
            last_slice_nal_unit_type: 0,
            mp4: false,
            nal_length_size: 0,
        }
    }

    /// `h264_init` codec-specific part (the shared `nb_frame` lives in
    /// [`Common`]).
    fn init(&mut self) {
        self.last_poc = INT_MIN;
        self.highest_poc = INT_MIN;
    }

    /// `h264_flush`: note `poc_diff` is *not* reset, exactly like C.
    fn flush(&mut self) {
        self.sps = PocSps::default();
        self.poc = H264PocContext::default();
        self.last_poc = INT_MIN;
        self.highest_poc = INT_MIN;
    }

    /// `cbs_h264_split_fragment` + `cbs_read_fragment_content` for extradata.
    fn read_extradata(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.is_empty() {
            return Ok(());
        }
        let nals = if data[0] != 0 {
            self.mp4 = true;
            let mut nal_length_size = 0usize;
            let nals = split_avcc_extradata(data, &mut nal_length_size)?;
            self.nal_length_size = nal_length_size;
            nals
        } else {
            h2645_packet_split(data, self.nal_length_size, self.mp4)?
        };
        self.decompose(nals).map(|_| ())
    }

    /// `ff_cbs_read_packet` for H.264: split then decompose the units of
    /// `decompose_unit_types` (SPS, PPS, IDR slice, slice).
    fn read_packet(&mut self, data: &[u8]) -> Result<Vec<H264ParsedUnit>, i32> {
        let nals = h2645_packet_split(data, self.nal_length_size, self.mp4)?;
        self.decompose(nals)
    }

    fn decompose(&mut self, nals: Vec<NalUnit>) -> Result<Vec<H264ParsedUnit>, i32> {
        let mut units = Vec::with_capacity(nals.len());
        for nal in nals {
            let mut unit = H264ParsedUnit {
                type_: nal.type_,
                header: None,
            };
            match unit.type_ {
                h264_cbs::H264_NAL_SPS => {
                    let mut r = CbsReader::new(&nal.data);
                    let sps = h264_cbs::read_sps(&mut r)?;
                    let id = sps.seq_parameter_set_id as usize;
                    if id >= self.cbs_sps.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.cbs_sps[id] = Some(sps);
                }
                h264_cbs::H264_NAL_PPS => {
                    let mut r = CbsReader::new(&nal.data);
                    let pps = h264_cbs::read_pps(&mut r, &self.cbs_sps)?;
                    let id = pps.pic_parameter_set_id as usize;
                    if id >= self.cbs_pps.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.cbs_pps[id] = Some(pps);
                }
                h264_cbs::H264_NAL_SLICE
                | h264_cbs::H264_NAL_IDR_SLICE
                | h264_cbs::H264_NAL_AUXILIARY_SLICE => {
                    let mut r = CbsReader::new(&nal.data);
                    let header = h264_cbs::read_slice_header(
                        &mut r,
                        &self.cbs_sps,
                        &self.cbs_pps,
                        &mut self.last_slice_nal_unit_type,
                    )?;
                    self.active_sps = Some(header.active_sps_id as usize);
                    unit.header = Some(header);
                }
                _ => {}
            }
            units.push(unit);
        }
        Ok(units)
    }
}

/// `get_mmco_reset`.
fn get_mmco_reset(header: &H264RawSliceHeader) -> bool {
    if header.nal_unit_header.nal_ref_idc == 0 || header.adaptive_ref_pic_marking_mode_flag == 0 {
        return false;
    }

    for i in 0..H264_MAX_MMCO_COUNT {
        let mmco = header.mmco[i].memory_management_control_operation;
        if mmco == 0 {
            return false;
        } else if mmco == 5 {
            return true;
        }
    }

    false
}

/// `h264_queue_frame`.
fn h264_queue_frame(
    common: &mut Common,
    st: &mut H264DtsState,
    pkt: &AVPacket,
    poc: i32,
    queued: &mut bool,
) {
    let mut poc_diff = i32::from(st.picture_structure == PICT_FRAME) + 1;
    if st.sps.frame_mbs_only_flag != 0 && st.poc_diff != 0 {
        poc_diff = poc_diff.min(st.poc_diff);
    }
    if poc < 0 {
        common.dec_poc(poc_diff);
        common.nb_frame = common.nb_frame.wrapping_sub(poc_diff);
    }
    // Check if there was a POC reset (like an IDR slice).
    if common.nb_frame > st.highest_poc {
        common.nb_frame = 0;
        common.gop = (common.gop.wrapping_add(1)).rem_euclid(common.fifo_size);
        st.highest_poc = st.last_poc;
    }

    common.alloc_and_insert_node(pkt.dts, pkt.duration, common.nb_frame, poc_diff, common.gop);
    common.nb_frame = common.nb_frame.wrapping_add(poc_diff);

    // Add frame to output FIFO only once.
    if *queued {
        return;
    }

    common.fifo.push_back(Dts2PtsFrame {
        pkt: pkt.clone(),
        poc,
        poc_diff,
        gop: common.gop,
    });
    common.nb_pending = common.nb_pending.wrapping_add(poc_diff);
    *queued = true;
}

/// `h264_filter`: parse one access unit and queue its picture(s).
fn h264_process_units(
    common: &mut Common,
    st: &mut H264DtsState,
    units: &[H264ParsedUnit],
    pkt: &AVPacket,
) -> Result<(), i32> {
    let mut output_picture_number = INT_MIN;
    let mut field_poc = [INT_MAX, INT_MAX];
    let mut queued = false;
    let mut nb_pictures = 0i32;

    for unit in units {
        match unit.type_ {
            h264_cbs::H264_NAL_IDR_SLICE | h264_cbs::H264_NAL_SLICE => {
                if unit.type_ == h264_cbs::H264_NAL_IDR_SLICE {
                    st.poc.prev_frame_num = 0;
                    st.poc.prev_frame_num_offset = 0;
                    st.poc.prev_poc_msb = 0;
                    st.poc.prev_poc_lsb = 0;
                }
                let Some(header) = unit.header.as_ref() else {
                    continue;
                };
                let Some(active_sps) = st.active_sps.and_then(|id| st.cbs_sps.get(id)) else {
                    // "No active SPS for a slice"
                    return Err(AVERROR_INVALIDDATA);
                };
                let Some(active_sps) = active_sps.as_ref() else {
                    return Err(AVERROR_INVALIDDATA);
                };
                st.sps = PocSps::from_sps(active_sps);

                st.picture_structure = if st.sps.frame_mbs_only_flag != 0 {
                    PICT_FRAME
                } else if header.field_pic_flag != 0 {
                    i32::from(header.field_pic_flag) + i32::from(header.bottom_field_flag)
                } else {
                    PICT_FRAME
                };

                st.poc.frame_num = i32::from(header.frame_num);
                st.poc.poc_lsb = i32::from(header.pic_order_cnt_lsb);
                st.poc.delta_poc_bottom = header.delta_pic_order_cnt_bottom;
                st.poc.delta_poc[0] = header.delta_pic_order_cnt[0];
                st.poc.delta_poc[1] = header.delta_pic_order_cnt[1];

                field_poc[0] = INT_MAX;
                field_poc[1] = INT_MAX;
                h264_init_poc(
                    &mut field_poc,
                    &mut output_picture_number,
                    &st.sps,
                    &mut st.poc,
                    st.picture_structure,
                    i32::from(header.nal_unit_header.nal_ref_idc),
                )?;

                let got_reset = get_mmco_reset(header);
                st.poc.prev_frame_num = if got_reset { 0 } else { st.poc.frame_num };
                st.poc.prev_frame_num_offset = if got_reset {
                    0
                } else {
                    st.poc.frame_num_offset
                };
                if header.nal_unit_header.nal_ref_idc != 0 {
                    st.poc.prev_poc_msb = if got_reset { 0 } else { st.poc.poc_msb };
                    if got_reset {
                        st.poc.prev_poc_lsb = if st.picture_structure == PICT_BOTTOM_FIELD {
                            0
                        } else {
                            field_poc[0]
                        };
                    } else {
                        st.poc.prev_poc_lsb = st.poc.poc_lsb;
                    }
                }

                if output_picture_number != st.last_poc {
                    nb_pictures += 1;
                    if nb_pictures > 2 {
                        // "More than two pictures in a packet"
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if st.last_poc != INT_MIN {
                        let mut diff =
                            (i64::from(st.last_poc) - i64::from(output_picture_number)).abs();

                        if output_picture_number < 0 && st.last_poc == 0 {
                            st.poc_diff = 0;
                        } else if (i64::from(output_picture_number)).abs() < i64::from(st.poc_diff)
                        {
                            diff = i64::from(output_picture_number).abs();
                            st.poc_diff = 0;
                        }
                        if (st.poc_diff == 0 || i64::from(st.poc_diff) > diff)
                            && diff <= i64::from(INT_MAX)
                        {
                            st.poc_diff = diff as i32;
                            if st.poc_diff == 1 && st.sps.frame_mbs_only_flag != 0 {
                                common.dec_poc(st.poc_diff);
                                common.nb_frame = common.nb_frame.wrapping_sub(2);
                            }
                        }
                    }
                    st.last_poc = output_picture_number;
                    st.highest_poc = st.highest_poc.max(output_picture_number);

                    h264_queue_frame(common, st, pkt, output_picture_number, &mut queued);
                }
            }
            _ => {}
        }
    }

    if output_picture_number == INT_MIN {
        // "No slices in access unit"
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// HEVC
// ---------------------------------------------------------------------------

/// `ff_hevc_compute_poc2` (libavcodec/hevc/ps.c).
fn hevc_compute_poc2(
    log2_max_poc_lsb: u32,
    poc_tid0: i32,
    poc_lsb: i32,
    nal_unit_type: i32,
) -> i32 {
    let max_poc_lsb = 1i32 << log2_max_poc_lsb;
    let prev_poc_lsb = poc_tid0 % max_poc_lsb;
    let prev_poc_msb = poc_tid0 - prev_poc_lsb;
    let mut poc_msb;

    if poc_lsb < prev_poc_lsb && prev_poc_lsb - poc_lsb >= max_poc_lsb / 2 {
        poc_msb = prev_poc_msb.wrapping_add(max_poc_lsb);
    } else if poc_lsb > prev_poc_lsb && poc_lsb - prev_poc_lsb > max_poc_lsb / 2 {
        poc_msb = prev_poc_msb.wrapping_sub(max_poc_lsb);
    } else {
        poc_msb = prev_poc_msb;
    }

    // For BLA picture types, POCmsb is set to 0.
    if nal_unit_type == HEVC_NAL_BLA_W_LP as i32
        || nal_unit_type == 17 // HEVC_NAL_BLA_W_RADL
        || nal_unit_type == 18
    // HEVC_NAL_BLA_N_LP
    {
        poc_msb = 0;
    }

    poc_msb.wrapping_add(poc_lsb)
}

/// HEVC codec-specific state of the filter.
struct HevcDtsState {
    gop: i32,
    poc_tid0: i32,
    highest_poc: i32,
    cbs: H265Cbs,
}

impl HevcDtsState {
    fn new() -> Self {
        Self {
            gop: -1,
            poc_tid0: 0,
            highest_poc: INT_MIN,
            cbs: H265Cbs::default(),
        }
    }

    /// `hevc_init` codec-specific part.
    fn init(&mut self) {
        self.gop = -1;
        self.poc_tid0 = 0;
        self.highest_poc = INT_MIN;
    }

    /// `hevc_init_nb_frame`.
    fn init_nb_frame(&self, common: &mut Common, poc: i32, sps_id: u8) -> Result<(), i32> {
        // C reads `cbc->priv_data.active_vps`, set when the SPS is parsed.
        // The SPS keeps its VPS id, so the lookup is equivalent.
        let Some(sps) = self.cbs.sps.get(&sps_id).copied() else {
            return Err(AVERROR_INVALIDDATA);
        };
        let Some(vps) = self.cbs.vps.get(&sps.vps_id).copied() else {
            return Err(AVERROR_INVALIDDATA);
        };

        let mut latency = i32::from(vps.max_num_reorder_pics);
        if vps.max_latency_increase_plus1 != 0 {
            latency = latency.wrapping_add(vps.max_latency_increase_plus1.wrapping_sub(1) as i32);
        }

        common.nb_frame = poc.wrapping_sub(latency);
        Ok(())
    }
}

/// `hevc_queue_frame`.
fn hevc_queue_frame(
    common: &mut Common,
    st: &mut HevcDtsState,
    pkt: &AVPacket,
    poc: i32,
    sps_id: u8,
    queued: &mut bool,
) -> Result<(), i32> {
    if st.gop == -1 {
        st.init_nb_frame(common, poc, sps_id)?;
        st.gop = common.gop;
    }

    st.highest_poc = st.highest_poc.max(poc);
    if common.nb_frame > st.highest_poc {
        common.nb_frame = 0;
        common.gop = (common.gop.wrapping_add(1)).rem_euclid(common.fifo_size);
        st.highest_poc = poc;
    }

    if poc < common.nb_frame && st.gop == common.gop {
        let dec = common.nb_frame - poc;
        common.nb_frame = common.nb_frame.wrapping_sub(dec);

        // Crafted streams can exceed any DPB-based estimate of the node
        // count. The chain is in ascending POC order; processing it in this
        // order keeps the new keys collision free (a uniform shift preserves
        // the order), so the C collision branch is unreachable by argument
        // and the simple remove/re-key/insert sequence is exact.
        let collected: Vec<TreeKey> = common
            .root
            .iter()
            .filter(|(_, n)| n.gop == common.gop)
            .map(|(k, _)| *k)
            .collect();
        for key in collected {
            let Some(mut node) = common.root.remove(&key) else {
                continue;
            };
            node.poc = node.poc.wrapping_sub(dec);
            let new_key = (node.poc, node.gop);
            if common.root.insert(new_key, node).is_some() {
                common.nb_nodes = common.nb_nodes.wrapping_sub(1);
            }
        }
    }

    common.alloc_and_insert_node(pkt.dts, pkt.duration, common.nb_frame, 1, common.gop);
    common.nb_frame = common.nb_frame.wrapping_add(1);

    common.fifo.push_back(Dts2PtsFrame {
        pkt: pkt.clone(),
        poc,
        poc_diff: 1,
        gop: common.gop,
    });
    common.nb_pending = common.nb_pending.wrapping_add(1);

    *queued = true;

    Ok(())
}

/// `hevc_filter`: parse one access unit and queue the first picture.
fn hevc_process_units(
    common: &mut Common,
    st: &mut HevcDtsState,
    units: &[h265_cbs::H265Unit],
    pkt: &AVPacket,
) -> Result<(), i32> {
    let mut queued = false;

    for unit in units {
        let type_ = unit.type_;
        let is_slice =
            type_ <= HEVC_NAL_RASL_R || (HEVC_NAL_BLA_W_LP..=HEVC_NAL_CRA_NUT).contains(&type_);
        if !is_slice {
            continue;
        }

        let mut r = CbsReader::new(&unit.data);
        let hdr = h265_cbs::read_slice_header_poc(&mut r, &st.cbs)?;
        if hdr.first_slice_segment_in_pic_flag == 0 {
            continue;
        }

        let poc;
        if type_ == HEVC_NAL_IDR_W_RADL || type_ == HEVC_NAL_IDR_N_LP {
            poc = 0;
            st.gop = (st.gop.wrapping_add(1)).rem_euclid(common.fifo_size);
        } else {
            let Some(sps) = st.cbs.sps.get(&hdr.sps_id).copied() else {
                // "No active SPS for a slice"
                return Err(AVERROR_INVALIDDATA);
            };
            let log2_max_poc_lsb = u32::from(sps.log2_max_pic_order_cnt_lsb_minus4) + 4;
            poc = hevc_compute_poc2(
                log2_max_poc_lsb,
                st.poc_tid0,
                hdr.slice_pic_order_cnt_lsb as i32,
                type_ as i32,
            );
        }

        let tid = hdr.nal_unit_header.nuh_temporal_id_plus1;
        if tid == 1
            && !matches!(
                type_,
                h265_cbs::HEVC_NAL_TRAIL_N
                    | HEVC_NAL_TSA_N
                    | HEVC_NAL_STSA_N
                    | HEVC_NAL_RADL_N
                    | HEVC_NAL_RASL_N
                    | HEVC_NAL_RADL_R
                    | HEVC_NAL_RASL_R
            )
        {
            st.poc_tid0 = poc;
        }

        hevc_queue_frame(common, st, pkt, poc, hdr.sps_id, &mut queued)?;
        break;
    }

    if !queued {
        // "No slices in access unit"
        return Err(AVERROR_INVALIDDATA);
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------

enum CodecState {
    H264(H264DtsState),
    Hevc(HevcDtsState),
}

/// The `dts2pts` bitstream filter.
pub struct Dts2PtsBsf {
    common: Common,
    u: Option<CodecState>,
    video_delay: i32,
}

impl Default for Dts2PtsBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl Dts2PtsBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            common: Common::new(),
            u: None,
            video_delay: 0,
        }
    }

    /// `dts2pts_filter`: fills the FIFO from one packet, then returns the
    /// oldest pending frame once the FIFO is full (always at EOF).
    fn filter_packet(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        if self.common.eof {
            // A packet sent after EOF: the bsf API rejects it with EINVAL.
            return Err(averror(22));
        }

        match self.u.as_mut() {
            Some(CodecState::H264(st)) => {
                let units = st.read_packet(packet.data())?;
                h264_process_units(&mut self.common, st, &units, packet)?;
            }
            Some(CodecState::Hevc(st)) => {
                let frag = st.cbs.read_packet(packet.data())?;
                let units = frag.units;
                hevc_process_units(&mut self.common, st, &units, packet)?;
            }
            None => return Err(averror(22)),
        }

        if self.common.fifo.len() as i32 == self.common.fifo_size {
            Ok(Some(self.common.output_frame()))
        } else {
            Ok(None)
        }
    }

    /// End-of-stream drain: sets `s->eof` and emits one queued frame per
    /// call (the C `AVERROR_EOF` iterations of `dts2pts_filter`). Returns
    /// `Ok(None)` once the FIFO is empty.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        self.common.eof = true;
        if self.common.fifo.is_empty() {
            return Ok(None);
        }
        Ok(Some(self.common.output_frame()))
    }
}

impl BitstreamFilter for Dts2PtsBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.video_delay = par.video_delay;
        self.common = Common::new();

        match par.codec_id {
            AV_CODEC_ID_H264 => {
                self.common.fifo_size = H264_MAX_DPB_FRAMES * 2 * 2;
                let mut st = H264DtsState::new();
                // h264_init: nb_frame = -(video_delay << 1)
                self.common.nb_frame = par.video_delay.wrapping_shl(1).wrapping_neg();
                st.init();
                if !par.extradata.is_empty() {
                    // ff_cbs_read_extradata: a parse failure is only a warning.
                    let _ = st.read_extradata(&par.extradata);
                }
                self.u = Some(CodecState::H264(st));
            }
            AV_CODEC_ID_HEVC => {
                self.common.fifo_size = HEVC_MAX_DPB_SIZE * 2;
                let mut st = HevcDtsState::new();
                // hevc_init: nb_frame = -video_delay
                self.common.nb_frame = par.video_delay.wrapping_neg();
                st.init();
                if !par.extradata.is_empty() {
                    let _ = st.cbs.read_extradata(&par.extradata);
                }
                self.u = Some(CodecState::Hevc(st));
            }
            _ => return Err(averror(22)),
        }

        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.filter_packet(packet)
    }

    fn flush(&mut self) {
        if let Some(CodecState::H264(st)) = self.u.as_mut() {
            st.flush();
            self.common.nb_frame = self.video_delay.wrapping_shl(1).wrapping_neg();
        } else if let Some(CodecState::Hevc(st)) = self.u.as_mut() {
            st.init();
            self.common.nb_frame = self.video_delay.wrapping_neg();
        }
        self.common.flush();
    }

    fn name(&self) -> &'static str {
        "dts2pts"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmco_reset_detection() {
        let mut h = H264RawSliceHeader::default();
        assert!(!get_mmco_reset(&h));
        h.nal_unit_header.nal_ref_idc = 3;
        h.adaptive_ref_pic_marking_mode_flag = 1;
        h.mmco[0].memory_management_control_operation = 1;
        h.mmco[1].memory_management_control_operation = 0;
        assert!(!get_mmco_reset(&h));
        h.mmco[1].memory_management_control_operation = 5;
        h.mmco[2].memory_management_control_operation = 0;
        assert!(get_mmco_reset(&h));
        h.nal_unit_header.nal_ref_idc = 0;
        assert!(!get_mmco_reset(&h));
    }

    #[test]
    fn poc_type2_matches_c() {
        let sps = PocSps {
            poc_type: 2,
            ..PocSps::default()
        };
        let mut pc = H264PocContext {
            frame_num: 3,
            prev_frame_num: 2,
            prev_frame_num_offset: 0,
            ..Default::default()
        };
        let mut field = [INT_MAX, INT_MAX];
        let mut poc = 0;
        h264_init_poc(&mut field, &mut poc, &sps, &mut pc, PICT_FRAME, 1).unwrap();
        // poc = 2 * (0 + 3) = 6
        assert_eq!(poc, 6);
        assert_eq!(pc.frame_num_offset, 0);
    }

    #[test]
    fn hevc_poc_wrap() {
        // 8-bit POC LSB, previous POC 250: 4 wraps to 260.
        assert_eq!(hevc_compute_poc2(8, 250, 4, 1), 260);
        // BLA resets the MSB.
        assert_eq!(hevc_compute_poc2(8, 250, 4, HEVC_NAL_BLA_W_LP as i32), 4);
    }

    #[test]
    fn unsupported_codec_is_einval() {
        let par = AVCodecParameters::new(0, 0);
        assert_eq!(Dts2PtsBsf::new().init(&par), Err(averror(22)));
    }

    #[test]
    fn empty_packet_is_invalid() {
        let mut par = AVCodecParameters::new(0, AV_CODEC_ID_H264);
        par.video_delay = 0;
        let mut bsf = Dts2PtsBsf::new();
        bsf.init(&par).unwrap();
        let pkt = AVPacket::new(&[]);
        assert_eq!(bsf.filter(&pkt).err(), Some(AVERROR_INVALIDDATA));
    }

    #[test]
    fn garbage_is_invalid() {
        let par = AVCodecParameters::new(0, AV_CODEC_ID_H264);
        let mut bsf = Dts2PtsBsf::new();
        bsf.init(&par).unwrap();
        let pkt = AVPacket::new(&[0u8; 16]);
        assert_eq!(bsf.filter(&pkt).err(), Some(AVERROR_INVALIDDATA));
    }
}

