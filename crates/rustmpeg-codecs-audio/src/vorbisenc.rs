//! Native Vorbis encoder - clean-room 1:1 Rust port of FFmpeg release/9.1
//! `libavcodec/vorbisenc.c` (with the data tables from `vorbis_enc_data.h`
//! and `vorbis_data.c` in [`crate::vorbisenc_tables`]).
//!
//! Like the C encoder this implementation:
//! - accepts exactly two channels (`vorbis_encode_init` rejects everything
//!   else with -1);
//! - uses 2048/2048 sample blocks (`log2_blocksize = { 11, 11 }`), one floor,
//!   one residue and one mapping, with square-polar coupling for stereo;
//! - generates the three Vorbis header packets and one audio packet per
//!   1024-sample frame, plus the delayed flush packet;
//! - uses the same fixed codebooks, floor list, residue classes and
//!   psychoacoustic floor fit / nearest-neighbour VQ as the C encoder.
//!
//! The forward MDCT is the bit-exact `AV_TX_FLOAT_MDCT` port in
//! [`crate::aacenc_mdct`].  The generic encoder wrapper's final-frame padding
//! (`libavcodec/encode.c`: pad a short last audio frame to `frame_size` and
//! mark the real duration) is mirrored by [`VorbisEncoder::send_planar`] so
//! packet bytes match the FFmpeg CLI pipeline.
//!
//! Documented limits: the fixed upstream encoder only supports stereo and
//! only the long block mode; that is reproduced here rather than extended.

use crate::aacenc_mdct::Mdct;
use crate::vorbisenc_tables as tables;
use rustmpeg_bitstream::writer::PutBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VORBIS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_FLTP, AVERROR_BUG, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

const AVERROR_EINVAL: i32 = -22;

const MAX_CHANNELS: usize = 2;
const MAX_CODEBOOK_DIM: usize = 8;
const MAX_FLOOR_CLASS_DIM: usize = 4;
const NUM_FLOOR_PARTITIONS: usize = 8;
const MAX_FLOOR_VALUES: usize = MAX_FLOOR_CLASS_DIM * NUM_FLOOR_PARTITIONS + 2;
const RESIDUE_SIZE: usize = 1600;
const RESIDUE_PART_SIZE: usize = 32;
const NUM_RESIDUE_PARTITIONS: usize = RESIDUE_SIZE / RESIDUE_PART_SIZE;

/// `avctx->frame_size` for the native encoder.
pub const VORBIS_FRAME_SIZE: usize = 1024;
/// Packet buffer allocated by `ff_alloc_packet(avctx, avpkt, 8192)`.
const VORBIS_PACKET_SIZE: usize = 8192;
const LOG2_BLOCKSIZE: usize = 11;
/// `AV_PKT_DATA_SKIP_SAMPLES` in the 9.1 `AVPacketSideDataType` enum.
const AV_PKT_DATA_SKIP_SAMPLES: i32 = 11;

#[inline]
fn av_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

/// `ilog(i)` = `av_log2(2*i)` (vorbis.h).
#[inline]
fn ilog(i: u32) -> i32 {
    av_log2(i.wrapping_mul(2)) as i32
}

#[inline]
fn av_clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

/// `ff_vorbis_nth_root`: x^(1/n) by the C trial-multiplication loop.
fn vorbis_nth_root(x: u32, n: u32) -> u32 {
    let mut ret: u32 = 0;
    loop {
        ret = ret.wrapping_add(1);
        let mut j = ret;
        for _ in 0..n.saturating_sub(1) {
            j = j.wrapping_mul(ret);
        }
        if j > x {
            break;
        }
    }
    ret - 1
}

/// `ff_vorbis_len2vlc` (vorbis.c): canonical Vorbis code lengths to codes.
fn vorbis_len2vlc(bits: &[u8], codes: &mut [u32], num: usize) -> Result<(), i32> {
    let mut exit_at_level = [0u32; 33];
    let mut p = 0usize;
    while p < num && bits[p] == 0 {
        p += 1;
    }
    if p == num {
        return Ok(());
    }
    codes[p] = 0;
    if bits[p] > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in 0..bits[p] as usize {
        exit_at_level[i + 1] = 1u32 << i;
    }
    p += 1;
    let mut i = p;
    while i < num && bits[i] == 0 {
        i += 1;
    }
    if i == num {
        return Ok(());
    }
    while p < num {
        if bits[p] > 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bits[p] == 0 {
            p += 1;
            continue;
        }
        let mut i = bits[p] as i32;
        while i > 0 {
            if exit_at_level[i as usize] != 0 {
                break;
            }
            i -= 1;
        }
        if i == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let code = exit_at_level[i as usize];
        exit_at_level[i as usize] = 0;
        let mut j = i + 1;
        while j <= bits[p] as i32 {
            exit_at_level[j as usize] = code.wrapping_add(1u32 << (j - 1));
            j += 1;
        }
        codes[p] = code;
        p += 1;
    }
    for p in 1..33 {
        if exit_at_level[p] != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Floor1Entry {
    x: u16,
    sort: u16,
    low: u16,
    high: u16,
}

/// `ff_vorbis_ready_floor1_list` (vorbis.c).
fn ready_floor1_list(list: &mut [Floor1Entry]) -> Result<(), i32> {
    let values = list.len();
    if values < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    list[0].sort = 0;
    list[1].sort = 1;
    for i in 2..values {
        list[i].low = 0;
        list[i].high = 1;
        list[i].sort = i as u16;
        for j in 2..i {
            let tmp = list[j].x;
            if tmp < list[i].x {
                if tmp > list[list[i].low as usize].x {
                    list[i].low = j as u16;
                }
            } else if tmp < list[list[i].high as usize].x {
                list[i].high = j as u16;
            }
        }
    }
    for i in 0..values - 1 {
        for j in i + 1..values {
            if list[i].x == list[j].x {
                return Err(AVERROR_INVALIDDATA);
            }
            if list[list[i].sort as usize].x > list[list[j].sort as usize].x {
                let tmp = list[i].sort;
                list[i].sort = list[j].sort;
                list[j].sort = tmp;
            }
        }
    }
    Ok(())
}

/// `render_line_unrolled` with the C pointer arithmetic modelled by a base
/// offset; out-of-range writes are skipped instead of touching memory.
fn render_line_unrolled(x0: i32, y0: i32, x1: i32, sy: i32, ady: i32, adx: i32, buf: &mut [f32]) {
    let mut err = -adx;
    let mut x = x0 - (x1 - 1);
    let base = (x1 - 1) as isize;
    let mut y = y0;
    loop {
        x += 1;
        if x >= 0 {
            break;
        }
        err += ady;
        let mut xx = x;
        if err >= 0 {
            err += ady - adx;
            y += sy;
            let idx = base + xx as isize;
            if idx >= 0 {
                if let Some(slot) = buf.get_mut(idx as usize) {
                    *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
                }
            }
            xx += 1;
        }
        let idx = base + xx as isize;
        if idx >= 0 {
            if let Some(slot) = buf.get_mut(idx as usize) {
                *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
            }
        }
        x = xx;
    }
    if x <= 0 {
        if err + ady >= 0 {
            y += sy;
        }
        let idx = base + x as isize;
        if idx >= 0 {
            if let Some(slot) = buf.get_mut(idx as usize) {
                *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
            }
        }
    }
}

/// `render_line` (vorbis.c).
fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, buf: &mut [f32]) {
    let dy = y1 - y0;
    let adx = x1 - x0;
    if adx <= 0 {
        if x0 >= 0 {
            if let Some(slot) = buf.get_mut(x0 as usize) {
                *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y0) as usize];
            }
        }
        return;
    }
    let ady = dy.abs();
    let sy = if dy < 0 { -1 } else { 1 };
    if let Some(slot) = buf.get_mut(x0 as usize) {
        *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y0) as usize];
    }
    if ady * 2 <= adx {
        render_line_unrolled(x0, y0, x1, sy, ady, adx, buf);
    } else {
        let base = dy / adx;
        let mut x = x0;
        let mut y = y0;
        let mut err = -adx;
        let ady = ady - base.abs() * adx;
        loop {
            x += 1;
            if x >= x1 {
                break;
            }
            y += base;
            err += ady;
            if err >= 0 {
                err -= adx;
                y += sy;
            }
            if x >= 0 {
                if let Some(slot) = buf.get_mut(x as usize) {
                    *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
                }
            }
        }
    }
}

/// `ff_vorbis_floor1_render_list` (vorbis.c).
fn render_floor1_list(
    list: &[Floor1Entry],
    values: usize,
    y_list: &[u16],
    flag: &[i32],
    multiplier: i32,
    out: &mut [f32],
    samples: usize,
) {
    if values == 0 {
        return;
    }
    let mut lx = 0i32;
    let mut ly = y_list[0] as i32 * multiplier;
    for i in 1..values {
        let pos = list[i].sort as usize;
        if pos < flag.len() && flag[pos] != 0 {
            let x1 = list[pos].x as i32;
            let y1 = y_list[pos] as i32 * multiplier;
            if lx < samples as i32 {
                render_line(lx, ly, x1.min(samples as i32), y1, out);
            }
            lx = x1;
            ly = y1;
        }
        if lx >= samples as i32 {
            break;
        }
    }
    if lx < samples as i32 {
        render_line(lx, ly, samples as i32, ly, out);
    }
}

// ---------------------------------------------------------------------------
// encoder context structures (vorbisenc.c)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Codebook {
    nentries: usize,
    lens: Vec<u8>,
    codewords: Vec<u32>,
    ndimensions: usize,
    min: f32,
    delta: f32,
    seq_p: i32,
    lookup: i32,
    quantlist: Vec<i32>,
    dimensions: Vec<f32>,
    pow2: Vec<f32>,
}

struct FloorClass {
    dim: usize,
    subclass: usize,
    masterbook: i32,
    books: Vec<i32>,
}

struct Floor {
    partitions: usize,
    partition_to_class: Vec<usize>,
    nclasses: usize,
    classes: Vec<FloorClass>,
    multiplier: i32,
    rangebits: i32,
    values: usize,
    list: Vec<Floor1Entry>,
}

struct Residue {
    type_: i32,
    begin: i32,
    end: i32,
    partition_size: i32,
    classifications: i32,
    classbook: i32,
    books: Vec<[i8; 8]>,
    maxes: Vec<[f32; 2]>,
}

struct Mapping {
    submaps: i32,
    mux: Vec<usize>,
    floor: Vec<usize>,
    residue: Vec<usize>,
    coupling_steps: i32,
    magnitude: Vec<usize>,
    angle: Vec<usize>,
}

#[derive(Clone, Copy)]
struct Mode {
    blockflag: i32,
    mapping: usize,
}

fn cb_lookup_vals(lookup: i32, dimensions: usize, entries: usize) -> usize {
    if lookup == 1 {
        vorbis_nth_root(entries as u32, dimensions as u32) as usize
    } else if lookup == 2 {
        dimensions * entries
    } else {
        0
    }
}

fn ready_codebook(cb: &mut Codebook) {
    let _ = vorbis_len2vlc(&cb.lens, &mut cb.codewords, cb.nentries);
    if cb.lookup == 0 {
        cb.dimensions.clear();
        cb.pow2.clear();
        return;
    }
    let vals = cb_lookup_vals(cb.lookup, cb.ndimensions, cb.nentries);
    cb.dimensions = vec![0.0; cb.nentries * cb.ndimensions];
    cb.pow2 = vec![0.0; cb.nentries];
    for i in 0..cb.nentries {
        let mut last = 0.0f32;
        let mut div = 1usize;
        for j in 0..cb.ndimensions {
            let off = if cb.lookup == 1 {
                (i / div) % vals
            } else {
                i * cb.ndimensions + j
            };
            let v = last + cb.min + cb.quantlist[off] as f32 * cb.delta;
            cb.dimensions[i * cb.ndimensions + j] = v;
            if cb.seq_p != 0 {
                last = v;
            }
            cb.pow2[i] += v * v;
            div *= vals;
        }
        cb.pow2[i] /= 2.0;
    }
}

fn ready_residue(rc: &mut Residue, codebooks: &[Codebook]) {
    rc.maxes = vec![[0.0f32; 2]; rc.classifications as usize];
    for i in 0..rc.classifications as usize {
        let mut j = 0usize;
        while j < 8 {
            if rc.books[i][j] != -1 {
                break;
            }
            j += 1;
        }
        if j == 8 {
            continue;
        }
        let cb = &codebooks[rc.books[i][j] as usize];
        debug_assert!(cb.ndimensions >= 2);
        debug_assert!(cb.lookup != 0);
        for j in 0..cb.nentries {
            if cb.lens[j] == 0 {
                continue;
            }
            let a = cb.dimensions[j * cb.ndimensions].abs();
            if a > rc.maxes[i][0] {
                rc.maxes[i][0] = a;
            }
            let a = cb.dimensions[j * cb.ndimensions + 1].abs();
            if a > rc.maxes[i][1] {
                rc.maxes[i][1] = a;
            }
        }
    }
    for m in &mut rc.maxes {
        m[0] += 0.8;
        m[1] += 0.8;
    }
}

// ---------------------------------------------------------------------------
// audio frame queue (libavcodec/audio_frame_queue.c) - duration bookkeeping
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct AfFrame {
    pts: i64,
    duration: i32,
}

struct AudioFrameQueue {
    output_delay: i32,
    remaining_delay: i32,
    remaining_samples: i32,
    frames: VecDeque<AfFrame>,
}

impl AudioFrameQueue {
    fn init(initial_padding: i32) -> Self {
        Self {
            output_delay: initial_padding,
            remaining_delay: initial_padding,
            remaining_samples: initial_padding,
            frames: VecDeque::new(),
        }
    }

    fn add(&mut self, nb_samples: i32, pts: i64, discard_padding: i32) {
        let mut n = nb_samples;
        if discard_padding > 0 && discard_padding < n {
            n -= discard_padding;
        }
        let duration = n + self.remaining_delay;
        self.remaining_delay = 0;
        self.frames.push_back(AfFrame { pts, duration });
        self.remaining_samples += n;
    }

    /// Remove up to `nb_samples`; returns
    /// `(removed_samples, discard_padding, skip_samples)`.
    fn remove(&mut self, nb_samples: i32) -> (i32, i32, i32) {
        let mut need = nb_samples;
        let mut removed = 0;
        while need > 0 {
            let Some(front) = self.frames.front_mut() else {
                break;
            };
            if front.duration <= 0 {
                self.frames.pop_front();
                continue;
            }
            let n = front.duration.min(need);
            front.duration -= n;
            need -= n;
            removed += n;
            front.pts += n as i64;
            if front.duration == 0 {
                self.frames.pop_front();
            }
        }
        self.remaining_samples -= removed;
        let mut skip_samples = 0;
        if self.output_delay > 0 {
            skip_samples = self.output_delay.min(removed);
            self.output_delay -= removed;
            self.output_delay = self.output_delay.max(0);
        }
        (removed, nb_samples - removed, skip_samples)
    }
}

// ---------------------------------------------------------------------------
// public encoder
// ---------------------------------------------------------------------------

struct QueuedFrame {
    planes: Vec<Vec<f32>>,
}

/// Native FFmpeg-style Vorbis encoder (`ff_vorbis_encoder`).
pub struct VorbisEncoder {
    /// Quality as passed to `-q:a` (global_quality / FF_QP2LAMBDA).
    quality_q: f32,
    /// `venc->quality` = quality_q squared.
    quality: f32,
    sample_rate: i32,
    channels: i32,
    opened: bool,
    extradata: Vec<u8>,

    codebooks: Vec<Codebook>,
    floors: Vec<Floor>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,

    have_saved: bool,
    saved: Vec<f32>,
    samples: Vec<f32>,
    floor_buf: Vec<f32>,
    coeffs: Vec<f32>,
    mdct: Mdct,

    afq: AudioFrameQueue,
    frame_queue: VecDeque<QueuedFrame>,
    pkt_queue: VecDeque<AVPacket>,
    draining: bool,
    draining_done: bool,
    last_audio_frame: bool,
}

impl Default for VorbisEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl VorbisEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            quality_q: 8.0,
            quality: 64.0,
            sample_rate: 0,
            channels: 0,
            opened: false,
            extradata: Vec::new(),
            codebooks: Vec::new(),
            floors: Vec::new(),
            residues: Vec::new(),
            mappings: Vec::new(),
            modes: Vec::new(),
            have_saved: false,
            saved: Vec::new(),
            samples: Vec::new(),
            floor_buf: Vec::new(),
            coeffs: Vec::new(),
            mdct: Mdct::new(1 << (LOG2_BLOCKSIZE - 1), 1.0),
            afq: AudioFrameQueue::init(0),
            frame_queue: VecDeque::new(),
            pkt_queue: VecDeque::new(),
            draining: false,
            draining_done: false,
            last_audio_frame: false,
        }
    }

    /// Set the Vorbis quality value (`-q:a`), before or after opening.
    pub fn set_quality(&mut self, quality: f32) {
        self.quality_q = quality;
        self.quality = quality * quality;
    }

    #[must_use]
    pub fn quality(&self) -> f32 {
        self.quality_q
    }

    /// The Xiph-laced identification/comment/setup extradata.
    #[must_use]
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    #[must_use]
    pub fn sample_rate(&self) -> i32 {
        self.sample_rate
    }

    #[must_use]
    pub fn channels(&self) -> i32 {
        self.channels
    }

    /// `avctx->frame_size` (1024 samples).
    #[must_use]
    pub fn frame_size(&self) -> i32 {
        VORBIS_FRAME_SIZE as i32
    }

    /// `avctx->initial_padding` (1024 samples).
    #[must_use]
    pub fn initial_padding(&self) -> i32 {
        VORBIS_FRAME_SIZE as i32
    }

    /// `vorbis_encode_init`: configure from codec parameters.
    pub fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != 0 && par.codec_id != AV_CODEC_ID_VORBIS {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channels = par.ch_layout.nb_channels;
        self.sample_rate = par.sample_rate;
        if self.channels != MAX_CHANNELS as i32 {
            // Literal C: vorbis_encode_init returns -1 for non-stereo.
            return Err(-1);
        }

        self.create_context()?;
        self.quality = self.quality_q * self.quality_q;

        self.extradata = self.put_main_header()?;

        let ch = self.channels as usize;
        self.saved = vec![0.0; ch * VORBIS_FRAME_SIZE];
        self.samples = vec![0.0; ch * 2 * VORBIS_FRAME_SIZE];
        self.floor_buf = vec![0.0; ch * VORBIS_FRAME_SIZE];
        self.coeffs = vec![0.0; ch * VORBIS_FRAME_SIZE];
        self.have_saved = false;
        self.afq = AudioFrameQueue::init(VORBIS_FRAME_SIZE as i32);
        self.frame_queue.clear();
        self.pkt_queue.clear();
        self.draining = false;
        self.draining_done = false;
        self.last_audio_frame = false;
        self.opened = true;
        Ok(())
    }

    fn create_context(&mut self) -> Result<(), i32> {
        self.codebooks.clear();
        let mut clens = 0usize;
        let mut quant = 0usize;
        for &(dim, len, real_len, lookup, min, delta) in tables::CVECTORS.iter() {
            let mut lens = vec![0u8; real_len];
            lens[..len].copy_from_slice(&tables::CODEBOOKS[clens..clens + len]);
            clens += len;
            let mut quantlist = Vec::new();
            if lookup != 0 {
                let vals = cb_lookup_vals(lookup, dim, real_len);
                for _ in 0..vals {
                    quantlist.push(tables::QUANT_TABLES[quant] as i32);
                    quant += 1;
                }
            }
            let mut cb = Codebook {
                nentries: real_len,
                lens,
                codewords: vec![0; real_len],
                ndimensions: dim,
                min,
                delta,
                seq_p: 0,
                lookup,
                quantlist,
                dimensions: Vec::new(),
                pow2: Vec::new(),
            };
            ready_codebook(&mut cb);
            self.codebooks.push(cb);
        }
        debug_assert_eq!(clens, tables::CODEBOOKS.len());
        debug_assert_eq!(quant, tables::QUANT_TABLES.len());

        self.floors.clear();
        let partition_to_class = [0usize, 1, 2, 2, 3, 3, 4, 4];
        let nclasses = 5usize;
        let mut classes = Vec::with_capacity(nclasses);
        for &(dim, subclass, masterbook, nbooks) in tables::FLOOR_CLASSES.iter() {
            let books = 1usize << subclass;
            classes.push(FloorClass {
                dim,
                subclass,
                masterbook,
                books: nbooks[..books].to_vec(),
            });
        }
        let mut values = 2usize;
        for &c in &partition_to_class {
            values += classes[c].dim;
        }
        let mut list = vec![Floor1Entry::default(); values];
        list[0].x = 0;
        list[1].x = 1 << (LOG2_BLOCKSIZE - 1);
        const FLOOR_X: [u16; 27] = [
            93, 23, 372, 6, 46, 186, 750, 14, 33, 65, 130, 260, 556, 3, 10, 18, 28, 39, 55, 79,
            111, 158, 220, 312, 464, 650, 850,
        ];
        for i in 2..values {
            list[i].x = FLOOR_X[i - 2];
        }
        if ready_floor1_list(&mut list).is_err() {
            return Err(AVERROR_BUG);
        }
        self.floors.push(Floor {
            partitions: NUM_FLOOR_PARTITIONS,
            partition_to_class: partition_to_class.to_vec(),
            nclasses,
            classes,
            multiplier: 2,
            rangebits: (LOG2_BLOCKSIZE - 1) as i32,
            values,
            list,
        });

        self.residues.clear();
        let mut residue = Residue {
            type_: 2,
            begin: 0,
            end: RESIDUE_SIZE as i32,
            partition_size: RESIDUE_PART_SIZE as i32,
            classifications: 10,
            classbook: 15,
            books: vec![[0; 8]; 10],
            maxes: Vec::new(),
        };
        const RESIDUE_BOOKS: [[i8; 8]; 10] = [
            [-1, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, 16, -1, -1, -1, -1, -1],
            [-1, -1, 17, -1, -1, -1, -1, -1],
            [-1, -1, 18, -1, -1, -1, -1, -1],
            [-1, -1, 19, -1, -1, -1, -1, -1],
            [-1, -1, 20, -1, -1, -1, -1, -1],
            [-1, -1, 21, -1, -1, -1, -1, -1],
            [22, 23, -1, -1, -1, -1, -1, -1],
            [24, 25, -1, -1, -1, -1, -1, -1],
            [26, 27, 28, -1, -1, -1, -1, -1],
        ];
        residue.books.copy_from_slice(&RESIDUE_BOOKS);
        ready_residue(&mut residue, &self.codebooks);
        self.residues.push(residue);

        self.mappings.clear();
        self.mappings.push(Mapping {
            submaps: 1,
            mux: vec![0; self.channels as usize],
            floor: vec![0],
            residue: vec![0],
            coupling_steps: if self.channels == 2 { 1 } else { 0 },
            magnitude: if self.channels == 2 {
                vec![0]
            } else {
                Vec::new()
            },
            angle: if self.channels == 2 {
                vec![1]
            } else {
                Vec::new()
            },
        });

        self.modes = vec![
            Mode {
                blockflag: 0,
                mapping: 0,
            },
            Mode {
                blockflag: 1,
                mapping: 0,
            },
        ];
        Ok(())
    }

    fn put_main_header(&self) -> Result<Vec<u8>, i32> {
        let mut pb = PutBitContext::new_le();
        pb.put_bits(8, 1);
        for b in b"vorbis" {
            pb.put_bits(8, *b as u64);
        }
        pb.put_bits32(0);
        pb.put_bits(8, self.channels as u64);
        pb.put_bits32(self.sample_rate as u32);
        pb.put_bits32(0);
        pb.put_bits32(0);
        pb.put_bits32(0);
        pb.put_bits(4, LOG2_BLOCKSIZE as u64);
        pb.put_bits(4, LOG2_BLOCKSIZE as u64);
        pb.put_bits(1, 1);
        pb.flush_put_bits();
        let id = pb.output().to_vec();

        let mut pb = PutBitContext::new_le();
        pb.put_bits(8, 3);
        for b in b"vorbis" {
            pb.put_bits(8, *b as u64);
        }
        pb.put_bits32(0); // vendor length
        pb.put_bits32(0); // amount of comments
        pb.put_bits(1, 1); // framing
        pb.flush_put_bits();
        let comment = pb.output().to_vec();

        let mut pb = PutBitContext::new_le();
        pb.put_bits(8, 5);
        for b in b"vorbis" {
            pb.put_bits(8, *b as u64);
        }
        pb.put_bits(8, (self.codebooks.len() - 1) as u64);
        for cb in &self.codebooks {
            put_codebook_header(&mut pb, cb);
        }
        pb.put_bits(6, 0);
        pb.put_bits(16, 0);
        pb.put_bits(6, (self.floors.len() - 1) as u64);
        for fc in &self.floors {
            put_floor_header(&mut pb, fc);
        }
        pb.put_bits(6, (self.residues.len() - 1) as u64);
        for rc in &self.residues {
            put_residue_header(&mut pb, rc);
        }
        pb.put_bits(6, (self.mappings.len() - 1) as u64);
        for mc in &self.mappings {
            put_mapping_header(&mut pb, mc, self.channels);
        }
        pb.put_bits(6, (self.modes.len() - 1) as u64);
        for mode in &self.modes {
            pb.put_bits(1, mode.blockflag as u64);
            pb.put_bits(16, 0);
            pb.put_bits(16, 0);
            pb.put_bits(8, mode.mapping as u64);
        }
        pb.put_bits(1, 1);
        pb.flush_put_bits();
        let setup = pb.output().to_vec();

        let total = id.len() + comment.len() + setup.len();
        if total > 50000 {
            return Err(AVERROR_EINVAL);
        }
        let mut out = Vec::with_capacity(64 + total + total / 255);
        out.push(2);
        xiph_lacing(&mut out, id.len());
        xiph_lacing(&mut out, comment.len());
        out.extend_from_slice(&id);
        out.extend_from_slice(&comment);
        out.extend_from_slice(&setup);
        Ok(out)
    }

    /// Feed one planar FLTP frame, or `None` to flush.  A short final frame is
    /// padded with silence to 1024 samples (generic `encode.c` behaviour).
    pub fn send_planar(&mut self, frame: Option<&[Vec<f32>]>) -> Result<(), i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.draining {
            return Err(AVERROR_EOF);
        }
        if !self.pkt_queue.is_empty() {
            return Err(AVERROR_EAGAIN);
        }
        match frame {
            Some(planes) => {
                if self.last_audio_frame {
                    return Err(AVERROR_EINVAL);
                }
                if planes.len() < self.channels as usize {
                    return Err(AVERROR_EINVAL);
                }
                let n = planes[0].len();
                for p in planes.iter().take(self.channels as usize) {
                    if p.len() != n {
                        return Err(AVERROR_EINVAL);
                    }
                }
                if n > VORBIS_FRAME_SIZE {
                    return Err(AVERROR_EINVAL);
                }
                let discard = VORBIS_FRAME_SIZE - n;
                let mut padded = Vec::with_capacity(self.channels as usize);
                for p in planes.iter().take(self.channels as usize) {
                    let mut v = Vec::with_capacity(VORBIS_FRAME_SIZE);
                    v.extend_from_slice(p);
                    v.resize(VORBIS_FRAME_SIZE, 0.0);
                    padded.push(v);
                }
                self.afq.add(n as i32, i64::MIN, discard as i32);
                self.frame_queue.push_back(QueuedFrame { planes: padded });
                if discard > 0 {
                    self.last_audio_frame = true;
                }
                self.encode_one()?;
                Ok(())
            }
            None => {
                self.draining = true;
                while self.afq.remaining_samples > 0 {
                    let before = self.afq.remaining_samples;
                    self.encode_one()?;
                    if self.afq.remaining_samples == before {
                        break;
                    }
                }
                self.draining_done = true;
                Ok(())
            }
        }
    }

    /// Pull one encoded audio packet (headers are exposed separately through
    /// [`VorbisEncoder::extradata`]).
    pub fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        if let Some(p) = self.pkt_queue.pop_front() {
            return Ok(p);
        }
        if self.draining_done {
            Err(AVERROR_EOF)
        } else {
            Err(AVERROR_EAGAIN)
        }
    }

    fn move_audio(&mut self) {
        let ch = self.channels as usize;
        let fs = VORBIS_FRAME_SIZE;
        if self.have_saved {
            for c in 0..ch {
                let src = &self.saved[c * fs..(c + 1) * fs];
                self.samples[2 * c * fs..2 * c * fs + fs].copy_from_slice(src);
            }
        } else {
            for c in 0..ch {
                self.samples[2 * c * fs..2 * c * fs + fs].fill(0.0);
            }
        }
        if let Some(cur) = self.frame_queue.pop_front() {
            for c in 0..ch {
                let len = cur.planes[c].len().min(fs);
                let offset = 2 * c * fs + fs;
                self.samples[offset..offset + len].copy_from_slice(&cur.planes[c][..len]);
                self.saved[c * fs..c * fs + len].copy_from_slice(&cur.planes[c][..len]);
            }
        }
        self.have_saved = true;
    }

    fn apply_window_and_mdct(&mut self) {
        let ch = self.channels as usize;
        let win = &tables::VWIN2048;
        let n = (1usize << LOG2_BLOCKSIZE) as f32 / 4.0;
        let inv_n = 1.0f32 / n;
        for c in 0..ch {
            let base = c * 2 * VORBIS_FRAME_SIZE;
            for i in 0..VORBIS_FRAME_SIZE {
                self.samples[base + i] *= win[i];
            }
            for i in 0..VORBIS_FRAME_SIZE {
                self.samples[base + i] *= inv_n;
            }
            for i in 0..VORBIS_FRAME_SIZE {
                self.samples[base + VORBIS_FRAME_SIZE + i] *= win[VORBIS_FRAME_SIZE - 1 - i];
            }
            for i in 0..VORBIS_FRAME_SIZE {
                self.samples[base + VORBIS_FRAME_SIZE + i] *= inv_n;
            }
        }
        let samples = &self.samples;
        let coeffs = &mut self.coeffs;
        let mdct = &self.mdct;
        for c in 0..ch {
            let src = &samples[c * 2 * VORBIS_FRAME_SIZE..(c * 2 + 2) * VORBIS_FRAME_SIZE];
            let dst = &mut coeffs[c * VORBIS_FRAME_SIZE..(c + 1) * VORBIS_FRAME_SIZE];
            mdct.calc(dst, src);
        }
    }

    fn encode_one(&mut self) -> Result<bool, i32> {
        self.move_audio();
        self.apply_window_and_mdct();

        let mut pb = PutBitContext::new_le();
        pb.put_bits(1, 0); // magic bit
        pb.put_bits(ilog((self.modes.len() - 1) as u32), 1); // mode 1
        let mode = self.modes[1];
        let mapping_idx = mode.mapping;
        if mode.blockflag != 0 {
            pb.put_bits(1, 1);
            pb.put_bits(1, 1);
        }

        let ch = self.channels as usize;
        for i in 0..ch {
            let floor_idx = self.mappings[mapping_idx].floor[self.mappings[mapping_idx].mux[i]];
            let fc = &self.floors[floor_idx];
            let mut posts = [0u16; MAX_FLOOR_VALUES];
            floor_fit(
                self.quality,
                fc,
                &self.coeffs[i * VORBIS_FRAME_SIZE..(i + 1) * VORBIS_FRAME_SIZE],
                &mut posts,
            );
            floor_encode(
                &self.codebooks,
                fc,
                &mut pb,
                &posts,
                &mut self.floor_buf[i * VORBIS_FRAME_SIZE..(i + 1) * VORBIS_FRAME_SIZE],
                VORBIS_FRAME_SIZE,
            )?;
        }

        for i in 0..ch * VORBIS_FRAME_SIZE {
            self.coeffs[i] /= self.floor_buf[i];
        }

        let coupling_steps = self.mappings[mapping_idx].coupling_steps as usize;
        for i in 0..coupling_steps {
            let mag_idx = self.mappings[mapping_idx].magnitude[i];
            let ang_idx = self.mappings[mapping_idx].angle[i];
            let (mag_off, ang_off) = (mag_idx * VORBIS_FRAME_SIZE, ang_idx * VORBIS_FRAME_SIZE);
            for j in 0..VORBIS_FRAME_SIZE {
                let a = self.coeffs[ang_off + j];
                self.coeffs[ang_off + j] -= self.coeffs[mag_off + j];
                if self.coeffs[mag_off + j] > 0.0 {
                    self.coeffs[ang_off + j] = -self.coeffs[ang_off + j];
                }
                if self.coeffs[ang_off + j] < 0.0 {
                    self.coeffs[mag_off + j] = a;
                }
            }
        }

        residue_encode(
            &self.codebooks,
            &self.residues[0],
            &mut pb,
            &mut self.coeffs,
            VORBIS_FRAME_SIZE,
            ch,
        )?;

        pb.flush_put_bits();
        let data = pb.output().to_vec();
        let (removed, discard_padding, skip_samples) = self.afq.remove(VORBIS_FRAME_SIZE as i32);
        let mut pkt = AVPacket::new(&data);
        pkt.duration = removed as i64;
        if skip_samples > 0 || discard_padding > 0 {
            let mut sd = [0u8; 10];
            sd[..4].copy_from_slice(&skip_samples.to_le_bytes());
            sd[4..8].copy_from_slice(&discard_padding.to_le_bytes());
            pkt.side_data.push((AV_PKT_DATA_SKIP_SAMPLES, sd.to_vec()));
        }
        if VORBIS_FRAME_SIZE as i32 > removed {
            let mut sd = [0u8; 10];
            sd[4..8].copy_from_slice(&(VORBIS_FRAME_SIZE as i32 - removed).to_le_bytes());
            pkt.side_data.push((AV_PKT_DATA_SKIP_SAMPLES, sd.to_vec()));
        }
        self.pkt_queue.push_back(pkt);
        Ok(true)
    }
}

impl Encoder for VorbisEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        VorbisEncoder::open(self, par)
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => self.send_planar(None),
            Some(f) => {
                // -1 means "not negotiated yet"; the encoder's only supported
                // format is FLTP, so treat it as such like avcodec_open2 does.
                if f.format != AV_SAMPLE_FMT_FLTP && f.format != -1 {
                    return Err(AVERROR_EINVAL);
                }
                let channels = self.channels.max(1) as usize;
                let n = f.nb_samples.max(0) as usize;
                let mut planes = Vec::with_capacity(channels);
                for c in 0..channels {
                    let plane = f.plane(c);
                    if plane.len() < n * 4 {
                        return Err(AVERROR_EINVAL);
                    }
                    let mut v = Vec::with_capacity(n);
                    for b in plane[..n * 4].chunks_exact(4) {
                        v.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                    }
                    planes.push(v);
                }
                self.send_planar(Some(&planes))
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        VorbisEncoder::receive_packet(self)
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VORBIS
    }

    fn name(&self) -> &'static str {
        "vorbis"
    }
}

// ---------------------------------------------------------------------------
// header writers
// ---------------------------------------------------------------------------

fn xiph_lacing(out: &mut Vec<u8>, len: usize) {
    let mut v = len;
    while v >= 255 {
        out.push(255);
        v -= 255;
    }
    out.push(v as u8);
}

/// C `frexp` for a finite double: `(mantissa in [0.5,1), exponent)`.
fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32;
    let sign = bits & 0x8000_0000_0000_0000;
    if exp == 0 {
        // Subnormal: scale by 2^54 and recurse.
        let (m, e) = frexp(x * (1u64 << 54) as f64);
        return (m, e - 54);
    }
    let mant = f64::from_bits(sign | (bits & 0x000f_ffff_ffff_ffff) | 0x3fe0_0000_0000_0000);
    exp -= 1022;
    (mant, exp)
}

fn put_float(pb: &mut PutBitContext, f: f32) {
    let (m, mut exp) = frexp(f as f64);
    let mant = (m * (1u32 << 20) as f64) as i32;
    exp += 788 - 20;
    let mut res = 0u32;
    let mant = if mant < 0 {
        res |= 1u32 << 31;
        -mant
    } else {
        mant
    };
    res |= mant as u32 | ((exp as u32) << 21);
    pb.put_bits32(res);
}

fn put_codebook_header(pb: &mut PutBitContext, cb: &Codebook) {
    pb.put_bits(24, 0x56_43_42);
    pb.put_bits(16, cb.ndimensions as u64);
    pb.put_bits(24, cb.nentries as u64);

    let mut ordered = true;
    for i in 1..cb.nentries {
        if cb.lens[i] < cb.lens[i - 1] {
            ordered = false;
            break;
        }
    }
    pb.put_bits(1, ordered as u64);
    if ordered {
        let mut len = cb.lens[0];
        pb.put_bits(5, len as u64 - 1);
        let mut i = 0usize;
        while i < cb.nentries {
            let mut j = 0usize;
            while j + i < cb.nentries && cb.lens[j + i] == len {
                j += 1;
            }
            pb.put_bits(ilog((cb.nentries - i) as u32), j as u64);
            i += j;
            len += 1;
        }
    } else {
        let sparse = cb.lens.iter().any(|&l| l == 0);
        pb.put_bits(1, sparse as u64);
        for &l in &cb.lens {
            if sparse {
                pb.put_bits(1, (l != 0) as u64);
            }
            if l != 0 {
                pb.put_bits(5, l as u64 - 1);
            }
        }
    }

    pb.put_bits(4, cb.lookup as u64);
    if cb.lookup != 0 {
        let tmp = cb_lookup_vals(cb.lookup, cb.ndimensions, cb.nentries);
        let mut bits = ilog(cb.quantlist[0] as u32);
        for &q in cb.quantlist.iter().take(tmp).skip(1) {
            bits = bits.max(ilog(q as u32));
        }
        put_float(pb, cb.min);
        put_float(pb, cb.delta);
        pb.put_bits(4, bits as u64 - 1);
        pb.put_bits(1, cb.seq_p as u64);
        for &q in cb.quantlist.iter().take(tmp) {
            pb.put_bits(bits, q as u64);
        }
    }
}

fn put_floor_header(pb: &mut PutBitContext, fc: &Floor) {
    pb.put_bits(16, 1);
    pb.put_bits(5, fc.partitions as u64);
    for &c in &fc.partition_to_class {
        pb.put_bits(4, c as u64);
    }
    for i in 0..fc.nclasses {
        let c = &fc.classes[i];
        pb.put_bits(3, c.dim as u64 - 1);
        pb.put_bits(2, c.subclass as u64);
        if c.subclass != 0 {
            pb.put_bits(8, c.masterbook as u64);
        }
        let books = 1usize << c.subclass;
        for j in 0..books {
            pb.put_bits(8, (c.books[j] + 1) as u64);
        }
    }
    pb.put_bits(2, fc.multiplier as u64 - 1);
    pb.put_bits(4, fc.rangebits as u64);
    for e in fc.list.iter().take(fc.values).skip(2) {
        pb.put_bits(fc.rangebits, e.x as u64);
    }
}

fn put_residue_header(pb: &mut PutBitContext, rc: &Residue) {
    pb.put_bits(16, rc.type_ as u64);
    pb.put_bits(24, rc.begin as u64);
    pb.put_bits(24, rc.end as u64);
    pb.put_bits(24, rc.partition_size as u64 - 1);
    pb.put_bits(6, rc.classifications as u64 - 1);
    pb.put_bits(8, rc.classbook as u64);
    for row in &rc.books {
        let mut tmp = 0i32;
        for j in 0..8 {
            tmp |= ((row[j] != -1) as i32) << j;
        }
        pb.put_bits(3, (tmp & 7) as u64);
        pb.put_bits(1, (tmp > 7) as u64);
        if tmp > 7 {
            pb.put_bits(5, (tmp >> 3) as u64);
        }
    }
    for row in &rc.books {
        for &b in row {
            if b != -1 {
                pb.put_bits(8, b as u64);
            }
        }
    }
}

fn put_mapping_header(pb: &mut PutBitContext, mc: &Mapping, channels: i32) {
    pb.put_bits(16, 0);
    pb.put_bits(1, (mc.submaps > 1) as u64);
    if mc.submaps > 1 {
        pb.put_bits(4, mc.submaps as u64 - 1);
    }
    pb.put_bits(1, (mc.coupling_steps != 0) as u64);
    if mc.coupling_steps != 0 {
        pb.put_bits(8, mc.coupling_steps as u64 - 1);
        for j in 0..mc.coupling_steps as usize {
            pb.put_bits(ilog((channels - 1) as u32), mc.magnitude[j] as u64);
            pb.put_bits(ilog((channels - 1) as u32), mc.angle[j] as u64);
        }
    }
    pb.put_bits(2, 0);
    if mc.submaps > 1 {
        for j in 0..channels as usize {
            pb.put_bits(4, mc.mux[j] as u64);
        }
    }
    for j in 0..mc.submaps as usize {
        pb.put_bits(8, 0);
        pb.put_bits(8, mc.floor[j] as u64);
        pb.put_bits(8, mc.residue[j] as u64);
    }
}

// ---------------------------------------------------------------------------
// floor / residue encoding
// ---------------------------------------------------------------------------

fn get_floor_average(fc: &Floor, coeffs: &[f32], i: usize) -> f32 {
    let begin = fc.list[fc.list[i.saturating_sub(1)].sort as usize].x as usize;
    let end = fc.list[fc.list[(i + 1).min(fc.values - 1)].sort as usize].x as usize;
    let mut average = 0.0f32;
    for j in begin..end {
        average += coeffs[j].abs();
    }
    average / (end - begin) as f32
}

fn floor_fit(quality: f32, fc: &Floor, coeffs: &[f32], posts: &mut [u16]) {
    let range = 255 / fc.multiplier + 1;
    let mut tot_average = 0.0f32;
    let mut averages = [0.0f32; MAX_FLOOR_VALUES];
    for i in 0..fc.values {
        averages[i] = get_floor_average(fc, coeffs, i);
        tot_average += averages[i];
    }
    tot_average /= fc.values as f32;
    tot_average /= quality;
    for i in 0..fc.values {
        let position = fc.list[fc.list[i].sort as usize].x as i32;
        let average = averages[i];
        let tmp = tot_average * average;
        let p = position as f32 * 0.005f32;
        let average = ((tmp as f64).sqrt() * 1.25f64.powf(p as f64)) as f32;
        let mut j = 0i32;
        while j < range - 1 {
            if tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[(j * fc.multiplier) as usize] > average {
                break;
            }
            j += 1;
        }
        posts[fc.list[i].sort as usize] = j as u16;
    }
}

fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    y0 + (x - x0) * (y1 - y0) / (x1 - x0)
}

fn put_codeword(pb: &mut PutBitContext, cb: &Codebook, entry: i32) -> Result<(), i32> {
    if entry < 0 || entry as usize >= cb.nentries || cb.lens[entry as usize] == 0 {
        return Err(AVERROR_EINVAL);
    }
    let len = cb.lens[entry as usize] as i32;
    if pb.put_bits_left(VORBIS_PACKET_SIZE) < len {
        return Err(AVERROR_EINVAL);
    }
    pb.put_bits(len, cb.codewords[entry as usize] as u64);
    Ok(())
}

fn floor_encode(
    codebooks: &[Codebook],
    fc: &Floor,
    pb: &mut PutBitContext,
    posts: &[u16],
    floor: &mut [f32],
    samples: usize,
) -> Result<(), i32> {
    let range = 255 / fc.multiplier + 1;
    let mut coded = [0i32; MAX_FLOOR_VALUES];
    if pb.put_bits_left(VORBIS_PACKET_SIZE) < 1 + 2 * ilog((range - 1) as u32) {
        return Err(AVERROR_EINVAL);
    }
    pb.put_bits(1, 1);
    pb.put_bits(ilog((range - 1) as u32), posts[0] as u64);
    pb.put_bits(ilog((range - 1) as u32), posts[1] as u64);
    coded[0] = 1;
    coded[1] = 1;

    for i in 2..fc.values {
        let low = fc.list[i].low as usize;
        let high = fc.list[i].high as usize;
        let predicted = render_point(
            fc.list[low].x as i32,
            posts[low] as i32,
            fc.list[high].x as i32,
            posts[high] as i32,
            fc.list[i].x as i32,
        );
        let highroom = range - predicted;
        let lowroom = predicted;
        let room = highroom.min(lowroom);
        if predicted == posts[i] as i32 {
            coded[i] = 0;
            continue;
        } else {
            if coded[low] == 0 {
                coded[low] = -1;
            }
            if coded[high] == 0 {
                coded[high] = -1;
            }
        }
        if posts[i] as i32 > predicted {
            if posts[i] as i32 - predicted > room {
                coded[i] = posts[i] as i32 - predicted + lowroom;
            } else {
                coded[i] = (posts[i] as i32 - predicted) << 1;
            }
        } else if predicted - posts[i] as i32 > room {
            coded[i] = predicted - posts[i] as i32 + highroom - 1;
        } else {
            coded[i] = ((predicted - posts[i] as i32) << 1) - 1;
        }
    }

    let mut counter = 2usize;
    for i in 0..fc.partitions {
        let c = &fc.classes[fc.partition_to_class[i]];
        let csub = 1usize << c.subclass;
        let mut cval = 0i32;
        if c.subclass != 0 {
            let book = &codebooks[c.masterbook as usize];
            let mut cshift = 0i32;
            for k in 0..c.dim {
                let mut l = 0usize;
                while l < csub {
                    let maxval = if c.books[l] != -1 {
                        codebooks[c.books[l] as usize].nentries
                    } else {
                        1
                    };
                    if (coded[counter + k] as i64) < maxval as i64 {
                        break;
                    }
                    l += 1;
                }
                if l == csub {
                    return Err(AVERROR_EINVAL);
                }
                cval |= (l as i32) << cshift;
                cshift += c.subclass as i32;
            }
            put_codeword(pb, book, cval)?;
        }
        for _ in 0..c.dim {
            let book = c.books[(cval & (csub as i32 - 1)) as usize];
            let mut entry = coded[counter];
            counter += 1;
            cval >>= c.subclass;
            if book == -1 {
                continue;
            }
            if entry == -1 {
                entry = 0;
            }
            put_codeword(pb, &codebooks[book as usize], entry)?;
        }
    }

    render_floor1_list(
        &fc.list,
        fc.values,
        posts,
        &coded,
        fc.multiplier,
        floor,
        samples,
    );
    Ok(())
}

fn put_vector(book: &Codebook, pb: &mut PutBitContext, num: &[f32]) -> Result<usize, i32> {
    let mut entry = 0usize;
    let mut distance = f32::MAX;
    debug_assert!(!book.dimensions.is_empty());
    for i in 0..book.nentries {
        if book.lens[i] == 0 {
            continue;
        }
        let vec = &book.dimensions[i * book.ndimensions..(i + 1) * book.ndimensions];
        let mut d = book.pow2[i];
        for j in 0..book.ndimensions {
            d -= vec[j] * num[j];
        }
        if distance > d {
            entry = i;
            distance = d;
        }
    }
    put_codeword(pb, book, entry as i32)?;
    Ok(entry)
}

fn residue_encode(
    codebooks: &[Codebook],
    rc: &Residue,
    pb: &mut PutBitContext,
    coeffs: &mut [f32],
    samples: usize,
    real_ch: usize,
) -> Result<(), i32> {
    let psize = rc.partition_size as usize;
    let partitions = ((rc.end - rc.begin) as usize) / psize;
    let channels = if rc.type_ == 2 { 1 } else { real_ch };
    let mut classes = [[0i32; NUM_RESIDUE_PARTITIONS]; MAX_CHANNELS];
    let classwords = codebooks[rc.classbook as usize].ndimensions;

    debug_assert_eq!(rc.type_, 2);
    debug_assert_eq!(real_ch, 2);
    for p in 0..partitions {
        let mut max1 = 0.0f32;
        let mut max2 = 0.0f32;
        let s = rc.begin as usize + p * psize;
        let mut k = s;
        while k < s + psize {
            max1 = max1.max(coeffs[k / real_ch].abs());
            max2 = max2.max(coeffs[samples + k / real_ch].abs());
            k += 2;
        }
        let mut i = 0;
        while i < rc.classifications - 1 {
            if max1 < rc.maxes[i as usize][0] && max2 < rc.maxes[i as usize][1] {
                break;
            }
            i += 1;
        }
        classes[0][p] = i;
    }

    for pass in 0..8 {
        let mut p = 0usize;
        while p < partitions {
            if pass == 0 {
                for j in 0..channels {
                    let book = &codebooks[rc.classbook as usize];
                    let mut entry = 0i32;
                    for i in 0..classwords {
                        entry *= rc.classifications;
                        entry += classes[j][p + i];
                    }
                    put_codeword(pb, book, entry)?;
                }
            }
            let mut i = 0usize;
            while i < classwords && p < partitions {
                for j in 0..channels {
                    let nbook = rc.books[classes[j][p] as usize][pass];
                    if nbook == -1 {
                        continue;
                    }
                    let book = &codebooks[nbook as usize];
                    debug_assert!(psize % book.ndimensions == 0);
                    if rc.type_ == 0 {
                        let off = samples * j + rc.begin as usize + p * psize;
                        let mut k = 0usize;
                        while k < psize {
                            let a =
                                put_vector(book, pb, &coeffs[off + k..off + k + book.ndimensions])?;
                            for l in 0..book.ndimensions {
                                coeffs[off + k + l] -= book.dimensions[a * book.ndimensions + l];
                            }
                            k += book.ndimensions;
                        }
                    } else {
                        let s = rc.begin as usize + p * psize;
                        let mut a1 = (s % real_ch) * samples;
                        let mut b1 = s / real_ch;
                        let s_total = real_ch * samples;
                        let mut k = 0usize;
                        while k < psize {
                            let mut vec = [0.0f32; MAX_CODEBOOK_DIM];
                            let mut a2 = a1;
                            let mut b2 = b1;
                            for dim in 0..book.ndimensions {
                                vec[dim] = coeffs[a2 + b2];
                                a2 += samples;
                                if a2 == s_total {
                                    a2 = 0;
                                    b2 += 1;
                                }
                            }
                            let entry = put_vector(book, pb, &vec[..book.ndimensions])?;
                            for dim in 0..book.ndimensions {
                                coeffs[a1 + b1] -= book.dimensions[entry * book.ndimensions + dim];
                                a1 += samples;
                                if a1 == s_total {
                                    a1 = 0;
                                    b1 += 1;
                                }
                            }
                            k += book.ndimensions;
                        }
                    }
                }
                i += 1;
                p += 1;
            }
        }
    }
    Ok(())
}
