//! `vp9_raw_reorder` bitstream filter
//! (`libavcodec/bsf/vp9_raw_reorder.c`, release/9.1).
//!
//! Reorders VP9 frames by tracking the eight VP9 reference-frame slots and
//! the display order (`pts`) of the frames stored in them. Frames are
//! delayed until they are either displayed or overwritten; when a frame must
//! be displayed but its slot has already been replaced, a two-byte
//! `show_existing_frame` packet pointing at the still-live slot is
//! generated (exactly like upstream).
//!
//! Each input frame's prefix is parsed by
//! `vp9_raw_reorder_frame_parse` (frame marker, profile,
//! `show_existing_frame` / `frame_to_show`, frame type, show/intra-only,
//! sync code, refresh flags). Input in superframe syntax is rejected with
//! `AVERROR(ENOSYS)`.
//!
//! The C filter can emit several packets at end of stream
//! (`vp9_raw_reorder_make_output(..., NULL)`); the shared
//! [`BitstreamFilter`] trait only returns one packet per call, so the same
//! drain loop is exposed as [`Vp9RawReorderBsf::drain`].

use std::collections::VecDeque;

use rustmpeg_bitstream::{GetBitContext, PutBitContext};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, BitstreamFilter};
use rustmpeg_util::{
    AVPacket,
    error::{AVERROR_INVALIDDATA, averror},
};

use crate::vp9::MAX_INIT_BITS_SIZE;

const FRAME_SLOTS: usize = 8;
const AV_NOPTS_VALUE: i64 = i64::MIN;
const AVERROR_EOF: i32 = rustmpeg_util::error::AVERROR_EOF;

/// `VP9RawReorderFrame`.
#[derive(Debug, Clone)]
struct RawReorderFrame {
    packet: Option<AVPacket>,
    needs_output: bool,
    needs_display: bool,

    pts: i64,
    sequence: i64,
    slots: u32,

    profile: u32,

    show_existing_frame: bool,
    frame_to_show: u32,

    frame_type: u32,
    show_frame: u32,
    refresh_frame_flags: u32,
}

impl RawReorderFrame {
    fn new(packet: AVPacket) -> Self {
        Self {
            pts: packet.pts,
            packet: Some(packet),
            needs_output: false,
            needs_display: false,
            sequence: 0,
            slots: 0,
            profile: 0,
            show_existing_frame: false,
            frame_to_show: 0,
            frame_type: 0,
            show_frame: 0,
            refresh_frame_flags: 0,
        }
    }
}

/// `VP9RawReorderContext`.
#[derive(Debug, Default, Clone)]
struct RawReorderState {
    sequence: i64,
    slot: [Option<usize>; FRAME_SLOTS],
    frames: Vec<Option<RawReorderFrame>>,
    next_frame: Option<usize>,
}

/// The `vp9_raw_reorder` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct Vp9RawReorderBsf {
    state: RawReorderState,
    in_queue: VecDeque<AVPacket>,
}

impl Vp9RawReorderBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc_frame(&mut self, frame: RawReorderFrame) -> usize {
        if let Some(i) = self.state.frames.iter().position(Option::is_none) {
            self.state.frames[i] = Some(frame);
            i
        } else {
            self.state.frames.push(Some(frame));
            self.state.frames.len() - 1
        }
    }

    fn frame(&self, i: usize) -> &RawReorderFrame {
        self.state.frames[i].as_ref().expect("live frame index")
    }

    fn frame_mut(&mut self, i: usize) -> &mut RawReorderFrame {
        self.state.frames[i].as_mut().expect("live frame index")
    }

    fn free_frame(&mut self, i: usize) {
        self.state.frames[i] = None;
    }

    /// `vp9_raw_reorder_clear_slot`.
    fn clear_slot(&mut self, s: usize) {
        if let Some(i) = self.state.slot[s] {
            let slots = {
                let f = self.frame_mut(i);
                f.slots &= !(1 << s);
                f.slots
            };
            if slots == 0 {
                self.free_frame(i);
            }
            self.state.slot[s] = None;
        }
    }

    /// `vp9_raw_reorder_frame_parse`. Only the fields needed for reordering
    /// are kept; all other header bits are skipped exactly like upstream.
    fn parse_frame(&self, frame: &mut RawReorderFrame) -> Result<(), i32> {
        let packet = frame.packet.as_ref().expect("packet present");
        let data = packet.data();
        if data.len() > MAX_INIT_BITS_SIZE {
            return Err(averror(22));
        }
        let mut bc = GetBitContext::init_get_bits(data);

        let frame_marker = bc.get_bits(2);
        if frame_marker != 2 {
            // "Invalid frame marker"
            return Err(AVERROR_INVALIDDATA);
        }

        let profile_low_bit = bc.get_bits1();
        let profile_high_bit = bc.get_bits1();
        frame.profile = (profile_high_bit << 1) | profile_low_bit;
        if frame.profile == 3 {
            let reserved_zero = bc.get_bits1();
            if reserved_zero != 0 {
                // "Profile reserved_zero bit set"
                return Err(AVERROR_INVALIDDATA);
            }
        }

        frame.show_existing_frame = bc.get_bits1() != 0;
        if frame.show_existing_frame {
            frame.frame_to_show = bc.get_bits(3);
            return Ok(());
        }

        frame.frame_type = bc.get_bits1();
        frame.show_frame = bc.get_bits1();
        let error_resilient_mode = bc.get_bits1();

        if frame.frame_type == 0 {
            let frame_sync_code = bc.get_bits(24);
            if frame_sync_code != 0x49_83_42 {
                // "Invalid frame sync code"
                return Err(AVERROR_INVALIDDATA);
            }
            frame.refresh_frame_flags = 0xff;
        } else {
            let intra_only;
            if frame.show_frame == 0 {
                intra_only = bc.get_bits1();
            } else {
                intra_only = 0;
            }
            if error_resilient_mode == 0 {
                bc.skip_bits(2); // reset_frame_context
            }
            if intra_only != 0 {
                let frame_sync_code = bc.get_bits(24);
                if frame_sync_code != 0x49_83_42 {
                    // "Invalid frame sync code"
                    return Err(AVERROR_INVALIDDATA);
                }
                if frame.profile > 0 {
                    if frame.profile >= 2 {
                        bc.skip_bits(1); // ten_or_twelve_bit
                    }
                    let color_space = bc.get_bits(3);
                    if color_space != 7 {
                        // CS_RGB
                        bc.skip_bits(1); // color_range
                        if frame.profile == 1 || frame.profile == 3 {
                            bc.skip_bits(3); // subsampling
                        }
                    } else if frame.profile == 1 || frame.profile == 3 {
                        bc.skip_bits(1);
                    }
                }
                frame.refresh_frame_flags = bc.get_bits(8);
            } else {
                frame.refresh_frame_flags = bc.get_bits(8);
            }
        }

        Ok(())
    }

    /// `vp9_raw_reorder_make_output`: picks the next frame to output or
    /// display and materialises it in `out`.
    fn make_output(&mut self, last_frame: Option<usize>) -> Result<AVPacket, i32> {
        let mut next_output = last_frame;
        let mut next_display = last_frame;

        for s in 0..FRAME_SLOTS {
            let Some(i) = self.state.slot[s] else {
                continue;
            };
            let f = self.frame(i);
            if f.needs_output
                && (next_output.is_none()
                    || f.sequence < self.frame(next_output.expect("candidate")).sequence)
            {
                next_output = Some(i);
            }
            if f.needs_display
                && (next_display.is_none()
                    || f.pts < self.frame(next_display.expect("candidate")).pts)
            {
                next_display = Some(i);
            }
        }

        if next_output.is_none() && next_display.is_none() {
            return Err(AVERROR_EOF);
        }

        let frame_idx = if next_display.is_none()
            || (next_output.is_some()
                && self.frame(next_output.expect("candidate")).sequence
                    < self.frame(next_display.expect("candidate")).sequence)
        {
            next_output.expect("next_output")
        } else {
            next_display.expect("next_display")
        };

        let in_order = {
            let f = self.frame(frame_idx);
            f.needs_output && f.needs_display && next_output == next_display
        };

        if in_order {
            let f = self.frame_mut(frame_idx);
            f.needs_output = false;
            f.needs_display = false;
            Ok(f.packet.take().expect("frame packet"))
        } else if self.frame(frame_idx).needs_output {
            let mut out = {
                let f = self.frame_mut(frame_idx);
                f.needs_output = false;
                f.packet.take().expect("frame packet")
            };
            out.pts = out.dts;
            Ok(out)
        } else {
            // !needs_output && needs_display
            let slots = self.frame(frame_idx).slots;
            if slots == 0 {
                // "Attempting to display frame which is no longer
                // available?"
                self.frame_mut(frame_idx).needs_display = false;
                return Err(AVERROR_INVALIDDATA);
            }

            let s = slots.trailing_zeros();
            debug_assert!((s as usize) < FRAME_SLOTS);

            let profile = self.frame(frame_idx).profile;
            let pts = self.frame(frame_idx).pts;

            let mut pb = PutBitContext::new();
            // frame_marker
            pb.put_bits(2, 2);
            // profile_low_bit
            pb.put_bits(1, u64::from(profile & 1));
            // profile_high_bit
            pb.put_bits(1, u64::from((profile >> 1) & 1));
            if profile == 3 {
                // reserved_zero
                pb.put_bits(1, 0);
            }
            // show_existing_frame
            pb.put_bits(1, 1);
            // frame_to_show_map_idx
            pb.put_bits(3, u64::from(s));

            while pb.put_bits_count() < 16 {
                pb.put_bits(1, 0);
            }
            let data = pb.finish();

            let mut out = AVPacket::new(&data);
            out.pts = pts;
            out.dts = pts;

            self.frame_mut(frame_idx).needs_display = false;
            Ok(out)
        }
    }

    /// `vp9_raw_reorder_filter` body: advance the state machine once.
    fn next_output(&mut self) -> Result<Option<AVPacket>, i32> {
        let frame_idx = if let Some(i) = self.state.next_frame {
            i
        } else {
            let Some(in_pkt) = self.in_queue.pop_front() else {
                // No more input: drain mode is handled by `drain`.
                return Ok(None);
            };

            if in_pkt.size() == 0 {
                return Err(AVERROR_INVALIDDATA);
            }

            if (in_pkt.data()[in_pkt.size() - 1] & 0xe0) == 0xc0 {
                // "Input in superframes is not supported."
                return Err(averror(38)); // AVERROR(ENOSYS)
            }

            let mut frame = RawReorderFrame::new(in_pkt);
            frame.sequence = {
                self.state.sequence += 1;
                self.state.sequence
            };
            self.parse_frame(&mut frame)?;

            frame.needs_output = true;
            frame.needs_display = frame.pts != AV_NOPTS_VALUE;

            let i = self.alloc_frame(frame);
            self.state.next_frame = Some(i);
            i
        };

        let refresh_frame_flags = self.frame(frame_idx).refresh_frame_flags;

        let mut s = 0usize;
        while s < FRAME_SLOTS {
            if refresh_frame_flags & (1 << s) == 0 {
                s += 1;
                continue;
            }
            let overwrite_last_ref = match self.state.slot[s] {
                Some(i) => {
                    let f = self.frame(i);
                    f.needs_display && f.slots == (1 << s)
                }
                None => false,
            };
            if overwrite_last_ref {
                // We are overwriting this slot, which is last reference to
                // the frame previously present in it. In order to be a
                // valid stream, that frame must already have been displayed
                // before the pts of the current frame.
                let slot_frame = self.state.slot[s].expect("slot frame");
                match self.make_output(Some(slot_frame)) {
                    Ok(out) => return Ok(Some(out)),
                    Err(_err) => {
                        // Clear the slot anyway, so we don't end up in an
                        // infinite loop.
                        self.clear_slot(s);
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
            self.clear_slot(s);
            s += 1;
        }

        for s in 0..FRAME_SLOTS {
            if refresh_frame_flags & (1 << s) != 0 {
                self.state.slot[s] = Some(frame_idx);
            }
        }
        self.frame_mut(frame_idx).slots = refresh_frame_flags;

        if refresh_frame_flags == 0 {
            match self.make_output(Some(frame_idx)) {
                Ok(out) => {
                    if !self.frame(frame_idx).needs_display {
                        self.free_frame(frame_idx);
                        self.state.next_frame = None;
                    }
                    Ok(Some(out))
                }
                Err(_) => {
                    self.state.next_frame = None;
                    Err(AVERROR_INVALIDDATA)
                }
            }
        } else {
            self.state.next_frame = None;
            Err(AVERROR_EAGAIN)
        }
    }

    /// One `av_bsf_receive_packet` step with no new input: continues an
    /// in-progress frame, otherwise reports `AVERROR(EAGAIN)` semantics via
    /// `Ok(None)`.
    pub fn receive(&mut self) -> Result<Option<AVPacket>, i32> {
        self.next_output()
    }

    /// End-of-stream drain (`vp9_raw_reorder_make_output(ctx, out, NULL)`
    /// repeated until `AVERROR_EOF`). Returns `Ok(None)` when done.
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        match self.make_output(None) {
            Ok(out) => Ok(Some(out)),
            Err(e) if e == AVERROR_EOF => Ok(None),
            Err(e) => Err(e),
        }
    }
}

impl BitstreamFilter for Vp9RawReorderBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_VP9 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        self.in_queue.push_back(packet.clone());
        self.next_output()
    }

    fn flush(&mut self) {
        // vp9_raw_reorder_flush_close
        for s in 0..FRAME_SLOTS {
            self.clear_slot(s);
        }
        if let Some(i) = self.state.next_frame.take() {
            if self.frame(i).slots == 0 {
                self.free_frame(i);
            }
        }
        self.state.sequence = 0;
        self.in_queue.clear();
    }

    fn name(&self) -> &'static str {
        "vp9_raw_reorder"
    }
}
