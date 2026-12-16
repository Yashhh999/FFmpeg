//! `vp9_superframe_split` bitstream filter
//! (`libavcodec/bsf/vp9_superframe_split.c`, release/9.1).
//!
//! Splits a VP9 superframe into one output packet per component frame. The
//! superframe index is validated exactly like upstream:
//!
//! * the marker byte is `110[mag:2][nframes:3]` and must be repeated at the
//!   start of the index (`data[size - idx_size]`),
//! * each little-endian frame size must be positive,
//! * the running total must fit in the packet before the index.
//!
//! A packet that is not a superframe (or an empty packet) is passed through.
//! For invisible component frames the output `pts` is set to
//! `AV_NOPTS_VALUE`, matching the C code.

use std::collections::VecDeque;

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VP9;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, error::averror};

use crate::vp9::{MAX_INIT_BITS_SIZE, parse_frame_prefix};

const AV_NOPTS_VALUE: i64 = i64::MIN;

/// `VP9SFSplitContext` (the frame-size array is fixed at 8 entries).
#[derive(Debug, Default, Clone)]
struct SfState {
    nb_frames: usize,
    next_frame: usize,
    next_frame_offset: usize,
    sizes: [i32; 8],
}

/// The `vp9_superframe_split` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct Vp9SuperframeSplitBsf {
    buffer_pkt: Option<AVPacket>,
    sf: Option<SfState>,
    in_queue: VecDeque<AVPacket>,
}

impl Vp9SuperframeSplitBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pulls the remaining component frames of the buffered superframe.
    /// `Ok(None)` when the buffer is exhausted (the C framework calls the
    /// filter again until `AVERROR(EAGAIN)`).
    pub fn drain(&mut self) -> Result<Option<AVPacket>, i32> {
        self.next_output()
    }

    fn next_output(&mut self) -> Result<Option<AVPacket>, i32> {
        if self.buffer_pkt.is_none() {
            let Some(pkt) = self.in_queue.pop_front() else {
                return Ok(None);
            };
            self.buffer_pkt = Some(pkt);

            let in_pkt = self.buffer_pkt.as_ref().expect("just stored");
            if in_pkt.size() == 0 {
                // goto passthrough
                return Ok(self.buffer_pkt.take());
            }

            let data = in_pkt.data();
            let marker = data[data.len() - 1];
            if (marker & 0xe0) == 0xc0 {
                let length_size = 1 + ((marker >> 3) & 0x3) as usize;
                let nb_frames = 1 + (marker & 0x7) as usize;
                let idx_size = 2 + nb_frames * length_size;

                if data.len() >= idx_size && data[data.len() - idx_size] == marker {
                    // bytestream2_init(&bc, in->data + in->size + 1 -
                    //                  idx_size, nb_frames * length_size);
                    let bc_start = data.len() + 1 - idx_size;
                    let mut total_size: i64 = 0;
                    let mut sizes = [0i32; 8];
                    for i in 0..nb_frames {
                        let mut frame_size: i32 = 0;
                        for j in 0..length_size {
                            frame_size |=
                                i32::from(data[bc_start + i * length_size + j]) << (j * 8);
                        }
                        total_size += i64::from(frame_size);
                        if frame_size <= 0 || total_size > (data.len() - idx_size) as i64 {
                            // "Invalid frame size in a superframe"
                            self.buffer_pkt = None;
                            return Err(averror(22)); // AVERROR(EINVAL)
                        }
                        sizes[i] = frame_size;
                    }
                    self.sf = Some(SfState {
                        nb_frames,
                        next_frame: 0,
                        next_frame_offset: 0,
                        sizes,
                    });
                }
            }
        }

        if let Some(sf) = self.sf.as_mut() {
            let base = self.buffer_pkt.as_ref().expect("superframe buffer");
            let size = sf.sizes[sf.next_frame] as usize;
            let off = sf.next_frame_offset;
            let payload = base.data()[off..off + size].to_vec();

            // av_packet_ref(out, buffer_pkt): properties are inherited from
            // the superframe packet, then data/size are adjusted.
            let mut out = crate::packet_with_data(base, payload);

            sf.next_frame_offset += size;
            sf.next_frame += 1;
            if sf.next_frame >= sf.nb_frames {
                // av_packet_unref(s->buffer_pkt)
                self.buffer_pkt = None;
                self.sf = None;
            }

            if out.size() > MAX_INIT_BITS_SIZE {
                return Err(averror(22));
            }
            if parse_frame_prefix(out.data()).invisible {
                out.pts = AV_NOPTS_VALUE;
            }
            Ok(Some(out))
        } else {
            // passthrough
            Ok(self.buffer_pkt.take())
        }
    }
}

impl BitstreamFilter for Vp9SuperframeSplitBsf {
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
        self.buffer_pkt = None;
        self.sf = None;
        self.in_queue.clear();
    }

    fn name(&self) -> &'static str {
        "vp9_superframe_split"
    }
}
