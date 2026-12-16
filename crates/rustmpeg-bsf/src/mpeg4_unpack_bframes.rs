//! `mpeg4_unpack_bframes` bitstream filter
//! (`libavcodec/bsf/mpeg4_unpack_bframes.c`, release/9.1).
//!
//! Unpacks DivX-style packed B-frames in MPEG-4 Part 2 streams. A packed
//! packet contains two VOPs (for example a P frame followed by its B frame);
//! the filter stores the second VOP and emits it together with the next
//! packet, exactly like the C state machine:
//!
//! * a packet with 2+ VOPs is truncated to its first VOP, the second VOP is
//!   stored (a previously stored one is discarded with a warning);
//! * a packet with exactly 1 VOP while a VOP is stored swaps the stored data
//!   into the output (keeping the current packet's properties) and stores the
//!   current data, discarding it again when it is an N-VOP
//!   (`size <= MAX_NVOP_SIZE`);
//! * a single-VOP packet without stored data only has a trailing `p` removed
//!   from its DivX user data string (in place, `p` -> `'\0'`).
//!
//! `init` also strips the trailing `p` from the DivX user data in the
//! extradata; the result is exposed through [`Mpeg4UnpackBFramesBsf::extradata_out`]
//! (`AVBSFContext.par_out.extradata`).
//!
//! Ported helper: `avpriv_find_start_code` (libavcodec/utils.c).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MPEG4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{AVPacket, error::averror};

use crate::rb32;

/// `USER_DATA_STARTCODE` (mpeg4videodefs.h).
const USER_DATA_STARTCODE: u32 = 0x1B2;
/// `VOP_STARTCODE` (mpeg4videodefs.h).
const VOP_STARTCODE: u32 = 0x1B6;
/// `MAX_NVOP_SIZE` (mpeg4videodefs.h).
const MAX_NVOP_SIZE: usize = 19;

/// `avpriv_find_start_code` (libavcodec/utils.c): returns the index just past
/// the start code (or `end`) and updates `state` with the start code value.
fn avpriv_find_start_code(buf: &[u8], p_in: usize, end: usize, state: &mut u32) -> usize {
    let mut p = p_in;
    assert!(p <= end);
    if p >= end {
        return end;
    }

    for _ in 0..3 {
        let tmp = state.wrapping_shl(8);
        let b = buf.get(p).copied().unwrap_or(0);
        p += 1;
        *state = tmp.wrapping_add(u32::from(b));
        if tmp == 0x100 || p == end {
            return p;
        }
    }

    while p < end {
        if buf[p - 1] > 1 {
            p += 3;
        } else if buf[p - 2] != 0 {
            p += 2;
        } else if (buf[p - 3] | buf[p - 1].wrapping_sub(1)) != 0 {
            p += 1;
        } else {
            p += 1;
            break;
        }
    }

    p = p.min(end) - 4;
    *state = rb32(buf.get(p..).unwrap_or(&[]));

    p + 4
}

/// `scan_buffer`: locates the packed marker `p` in the (DivX) user data, the
/// number of VOPs and the position of the second VOP.
fn scan_buffer(
    buf: &[u8],
    pos_p: Option<&mut i32>,
    nb_vop: Option<&mut i32>,
    pos_vop2: Option<&mut i32>,
) {
    let end = buf.len();
    let mut pos = 0usize;
    let mut pos_p = pos_p;
    let mut nb_vop = nb_vop;
    let mut pos_vop2 = pos_vop2;

    while pos < end {
        let mut startcode: u32 = u32::MAX;
        pos = avpriv_find_start_code(buf, pos, end, &mut startcode);

        if startcode == USER_DATA_STARTCODE {
            if let Some(pos_p) = pos_p.as_deref_mut() {
                // check if the (DivX) userdata string ends with 'p' (packed)
                let mut i = 0usize;
                while i < 255 && pos + i + 1 < end {
                    if buf[pos + i] == b'p' && buf[pos + i + 1] == 0 {
                        *pos_p = (pos + i) as i32;
                        break;
                    }
                    i += 1;
                }
            }
        } else if startcode == VOP_STARTCODE {
            if let Some(nb_vop) = nb_vop.as_deref_mut() {
                *nb_vop += 1;
                if *nb_vop == 2 {
                    if let Some(pos_vop2) = pos_vop2.as_deref_mut() {
                        *pos_vop2 = pos as i32 - 4; // subtract 4 bytes startcode
                    }
                }
            }
        }
    }
}

/// The `mpeg4_unpack_bframes` bitstream filter.
#[derive(Debug, Default, Clone)]
pub struct Mpeg4UnpackBFramesBsf {
    /// `s->b_frame_ref` data (the buffer reference is modelled by value).
    b_frame_ref: Option<Vec<u8>>,
    extradata_out: Vec<u8>,
}

impl Mpeg4UnpackBFramesBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVBSFContext.par_out.extradata` after `init`.
    #[must_use]
    pub fn extradata_out(&self) -> &[u8] {
        &self.extradata_out
    }
}

impl BitstreamFilter for Mpeg4UnpackBFramesBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_MPEG4 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        // par_out starts as a copy of par_in.
        self.extradata_out = par.extradata.clone();
        if !par.extradata.is_empty() {
            let mut pos_p_ext: i32 = -1;
            scan_buffer(&par.extradata, Some(&mut pos_p_ext), None, None);
            if pos_p_ext >= 0 {
                self.extradata_out[pos_p_ext as usize] = 0;
            }
        }
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let mut pos_p: i32 = -1;
        let mut nb_vop: i32 = 0;
        let mut pos_vop2: i32 = -1;

        scan_buffer(
            packet.data(),
            Some(&mut pos_p),
            Some(&mut nb_vop),
            Some(&mut pos_vop2),
        );

        if pos_vop2 >= 0 {
            if self.b_frame_ref.is_some() {
                // "Missing one N-VOP packet, discarding one B-frame."
                self.b_frame_ref = None;
            }
            // store a reference to the packed B-frame's data
            self.b_frame_ref = Some(packet.data()[pos_vop2 as usize..].to_vec());
        }

        let out = if nb_vop == 1 && self.b_frame_ref.is_some() {
            let tmp = packet.data().to_vec();
            let stored = self.b_frame_ref.take().expect("checked above");
            // replace data in packet with stored data (props unchanged)
            let out = crate::packet_with_data(packet, stored);
            // store reference to data into BSFContext
            self.b_frame_ref = Some(tmp);
            if self.b_frame_ref.as_ref().is_some_and(|b| b.len() <= MAX_NVOP_SIZE) {
                // N-VOP - discard stored data
                self.b_frame_ref = None;
            }
            out
        } else if nb_vop >= 2 {
            // use first frame of the packet
            crate::packet_with_data(packet, packet.data()[..pos_vop2 as usize].to_vec())
        } else if pos_p >= 0 {
            // remove 'p' (packed) from the end of the DivX userdata string
            let mut data = packet.data().to_vec();
            data[pos_p as usize] = 0;
            crate::packet_with_data(packet, data)
        } else {
            // use packet as is
            packet.clone()
        };

        Ok(Some(out))
    }

    /// `mpeg4_unpack_bframes_close_flush`.
    fn flush(&mut self) {
        self.b_frame_ref = None;
    }

    fn name(&self) -> &'static str {
        "mpeg4_unpack_bframes"
    }
}
