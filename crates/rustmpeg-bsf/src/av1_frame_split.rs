//! `av1_frame_split` bitstream filter
//! (`libavcodec/bsf/av1_frame_split.c`, release/9.1).
//!
//! Splits AV1 Temporal Units into packets containing one frame each, plus
//! any leading and trailing OBUs.  A Temporal Unit with a single frame is
//! passed through unchanged.  When splitting cannot be completed (unexpected
//! OBU order) the remaining bytes from the current position are passed
//! through.
//!
//! The filter never re-encodes data: it outputs slices of the input packet
//! (`out->data = units[last_frame_idx].data; out->size = size`), keeping the
//! input packet's properties; `pts` is set to `AV_NOPTS_VALUE` for hidden
//! frames (`!show_existing_frame && !show_frame`).
//!
//! Frame headers are parsed with the local `cbs_av1` read port to obtain
//! `show_existing_frame`, `show_frame` and the tile grid, exactly like C.
//!
//! Documented limits: `av_assert0(frame && cur_frame <= nb_frames)` aborts in
//! C; this port returns `AVERROR_INVALIDDATA` for malformed input instead.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{BitstreamFilter, AVERROR_EAGAIN};
use rustmpeg_util::{error::AV_NOPTS_VALUE, AVPacket};

use crate::av1_cbs::{
    split_fragment, Av1Cbs, AV1_OBU_FRAME, AV1_OBU_FRAME_HEADER, AV1_OBU_TILE_GROUP,
    AV1_OBU_TILE_LIST,
};

/// Parsed fields of one unit that the split loop consumes.
#[derive(Debug, Clone, Copy, Default)]
struct UnitInfo {
    show_existing_frame: u8,
    show_frame: u8,
    tile_cols: u16,
    tile_rows: u16,
    tg_end: u32,
}

/// A unit of the current fragment with its absolute position in the packet.
#[derive(Debug, Clone)]
struct SplitUnit {
    type_: u8,
    /// Offset of the OBU in the input packet.
    raw_start: usize,
    raw_len: usize,
    info: UnitInfo,
}

/// The `av1_frame_split` bitstream filter.
pub struct Av1FrameSplitBsf {
    /// `AV1FSplitContext.buffer_pkt`: the packet still being split.
    buffer_pkt: Option<AVPacket>,
    /// Bytes of `buffer_pkt` already consumed (`buffer_pkt->data` advance).
    buffer_offset: usize,
    cbs: Av1Cbs,
    nb_frames: i32,
    cur_frame: i32,
    cur_frame_idx: usize,
    last_frame_idx: usize,
    units: Vec<SplitUnit>,
    /// Packets sent by the caller but not pulled yet (the C input queue).
    in_queue: VecDeque<AVPacket>,
}

impl Default for Av1FrameSplitBsf {
    fn default() -> Self {
        Self::new()
    }
}

impl Av1FrameSplitBsf {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffer_pkt: None,
            buffer_offset: 0,
            cbs: Av1Cbs::default(),
            nb_frames: 0,
            cur_frame: 0,
            cur_frame_idx: 0,
            last_frame_idx: 0,
            units: Vec::new(),
            in_queue: VecDeque::new(),
        }
    }

    /// Pulls remaining split outputs after end of input; `Ok(None)` once the
    /// queue and buffer are exhausted.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        loop {
            if self.buffer_pkt.is_none() && self.in_queue.is_empty() {
                return Ok(None);
            }
            match self.process() {
                Ok(Some(o)) => return Ok(Some(o)),
                Ok(None) => return Ok(None),
                Err(e) if e == AVERROR_EAGAIN => continue,
                Err(e) => return Err(e),
            }
        }
    }

    /// `av1_frame_split_flush`.
    fn flush_state(&mut self) {
        self.buffer_pkt = None;
        self.buffer_offset = 0;
        self.units.clear();
        self.in_queue.clear();
    }

    /// Read `data` as a fragment and parse every unit (the C `ff_cbs_read_packet`).
    fn read_fragment(&mut self, data: &[u8]) -> Result<(), i32> {
        let obus = split_fragment(data, false)?;
        let mut units = Vec::with_capacity(obus.len());
        let mut pos = 0usize;
        for obu in &obus {
            self.cbs.read_unit(obu)?;
            let info = UnitInfo {
                show_existing_frame: self.cbs.frame.show_existing_frame,
                show_frame: self.cbs.frame.show_frame,
                tile_cols: self.cbs.frame.tile_cols,
                tile_rows: self.cbs.frame.tile_rows,
                tg_end: self.cbs.last_tile_group.tg_end,
            };
            units.push(SplitUnit {
                type_: obu.type_,
                raw_start: pos,
                raw_len: obu.raw.len(),
                info,
            });
            pos += obu.raw.len();
        }
        self.units = units;
        Ok(())
    }

    /// Move the remaining buffer to the output (the C `passthrough` label).
    fn passthrough(&mut self) -> Option<AVPacket> {
        let pkt = self.buffer_pkt.take()?;
        let rest = pkt.data()[self.buffer_offset..].to_vec();
        self.buffer_offset = 0;
        self.units.clear();
        Some(crate::packet_with_data(&pkt, rest))
    }

    /// One pull iteration of `av1_frame_split_filter`.
    fn process(&mut self) -> Result<Option<AVPacket>, i32> {
        let mut split = self.buffer_pkt.is_some();

        if self.buffer_pkt.is_none() {
            let Some(pkt) = self.in_queue.pop_front() else {
                return Err(AVERROR_EAGAIN);
            };
            self.buffer_pkt = Some(pkt);
            self.buffer_offset = 0;

            let data = self.buffer_pkt.as_ref().unwrap().data().to_vec();
            if self.read_fragment(&data).is_err() {
                // "Failed to parse temporal unit."
                return Ok(self.passthrough());
            }

            let mut nb_frames = 0i32;
            for unit in &self.units {
                if unit.type_ == AV1_OBU_FRAME || unit.type_ == AV1_OBU_FRAME_HEADER {
                    nb_frames += 1;
                } else if unit.type_ == AV1_OBU_TILE_LIST {
                    // "Large scale tiles are unsupported."
                    return Ok(self.passthrough());
                }
            }
            if nb_frames > 1 {
                self.cur_frame = 0;
                self.cur_frame_idx = 0;
                self.last_frame_idx = 0;
                self.nb_frames = nb_frames;
                split = true;
            }
        }

        if split {
            let mut frame: Option<UnitInfo> = None;
            let mut cur_frame_type: i32 = -1;
            let mut size = 0usize;

            let mut i = self.cur_frame_idx;
            while i < self.units.len() {
                let unit = &self.units[i];
                size += unit.raw_len;
                match unit.type_ {
                    AV1_OBU_FRAME => {
                        if frame.is_some() {
                            // "Frame OBU found when Tile data for a previous
                            // frame was expected."
                            return Ok(self.passthrough());
                        }
                        frame = Some(unit.info);
                        cur_frame_type = i32::from(unit.type_);
                        self.last_frame_idx = self.cur_frame_idx;
                        self.cur_frame_idx = i + 1;
                        self.cur_frame += 1;

                        // split here unless it's the last frame, in which
                        // case include every trailing OBU
                        if self.cur_frame < self.nb_frames {
                            break;
                        }
                    }
                    AV1_OBU_FRAME_HEADER => {
                        if frame.is_some() {
                            // "Frame Header OBU found when Tile data for a
                            // previous frame was expected."
                            return Ok(self.passthrough());
                        }
                        frame = Some(unit.info);
                        cur_frame_type = i32::from(unit.type_);
                        self.last_frame_idx = self.cur_frame_idx;
                        self.cur_frame += 1;

                        // split here if show_existing_frame unless it's the
                        // last frame, in which case include every trailing OBU
                        if unit.info.show_existing_frame != 0 && self.cur_frame < self.nb_frames {
                            self.cur_frame_idx = i + 1;
                            break;
                        }
                    }
                    AV1_OBU_TILE_GROUP => {
                        let Some(f) = frame else {
                            // "Unexpected Tile Group OBU found before a Frame
                            // Header."
                            return Ok(self.passthrough());
                        };
                        if cur_frame_type != i32::from(AV1_OBU_FRAME_HEADER) {
                            return Ok(self.passthrough());
                        }
                        let num_tiles = i32::from(f.tile_cols) * i32::from(f.tile_rows);
                        if unit.info.tg_end as i32 == num_tiles - 1
                            && self.cur_frame < self.nb_frames
                        {
                            self.cur_frame_idx = i + 1;
                            break;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }

            // C: av_assert0(frame && s->cur_frame <= s->nb_frames);
            let Some(frame) = frame else {
                return Ok(self.passthrough());
            };
            if self.cur_frame > self.nb_frames {
                return Ok(self.passthrough());
            }

            let pkt = self.buffer_pkt.as_ref().expect("buffer checked above");
            let start = self.units[self.last_frame_idx].raw_start;
            let data = pkt.data()[start..start + size].to_vec();
            let mut out = crate::packet_with_data(pkt, data);

            // Skip the frame in the buffer packet if it was split
            // successfully.
            self.buffer_offset = start + size;

            if frame.show_existing_frame == 0 && frame.show_frame == 0 {
                out.pts = AV_NOPTS_VALUE;
            }

            if self.cur_frame == self.nb_frames {
                self.buffer_pkt = None;
                self.buffer_offset = 0;
                self.units.clear();
            }

            return Ok(Some(out));
        }

        // passthrough:
        Ok(self.passthrough())
    }
}

impl BitstreamFilter for Av1FrameSplitBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_AV1 {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        if par.extradata.is_empty() {
            return Ok(());
        }
        // ff_cbs_read_extradata: a failure is only logged.
        if let Ok(obus) = split_fragment(&par.extradata, true) {
            for obu in &obus {
                if self.cbs.read_unit(obu).is_err() {
                    break;
                }
            }
        }
        // ff_cbs_fragment_reset(td);
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.in_queue.push_back(packet.clone());
        self.process()
    }

    fn flush(&mut self) {
        self.flush_state();
    }

    fn name(&self) -> &'static str {
        "av1_frame_split"
    }
}
