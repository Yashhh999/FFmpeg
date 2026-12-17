//! `media100_to_mjpegb` bitstream filter
//! (`libavcodec/bsf/media100_to_mjpegb.c`, release/9.1).
//!
//! Wraps a Media 100 encoded frame into the QuickTime MJPEG-B layout: two
//! "fields" (each a 40-byte header, a `SOF`/`SOS`/`DQT` skeleton, the
//! entropy data copied from the input and a trailing zero word) whose header
//! offsets are patched at the end.  The width/height of the `SOF` come from
//! the *input* codec parameters (`par_in`), the output codec id is
//! `AV_CODEC_ID_MJPEGB` (exposed through [`Media100ToMjpegBBsf::codec_id_out`]
//! because the shared trait has no `par_out`).
//!
//! The C writer is a checked `PutByteContext` over a buffer of
//! `in->size + 1024` bytes; writes past the end are silently dropped and
//! `tell_p` stops at the end, which this port reproduces.

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_MEDIA100, AV_CODEC_ID_MJPEGB};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{error::averror, AVPacket};

use crate::{rb32, ByteReader, ByteWriter};

/// The `media100_to_mjpegb` bitstream filter.
#[derive(Debug, Default, Clone, Copy)]
pub struct Media100ToMjpegBBsf {
    width: i32,
    height: i32,
}

impl Media100ToMjpegBBsf {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            width: 0,
            height: 0,
        }
    }

    /// `AVBSFContext.par_out.codec_id` after `init` (`init` in C sets it to
    /// `AV_CODEC_ID_MJPEGB`).
    #[must_use]
    pub const fn codec_id_out(&self) -> i32 {
        AV_CODEC_ID_MJPEGB
    }
}

/// `bytestream2_copy_buffer`: min(requested, source left, destination space).
fn copy_buffer(dst: &mut ByteWriter, src: &mut ByteReader, requested: u32) {
    let n = (requested as usize)
        .min(src.bytes_left().max(0) as usize)
        .min(dst.space_left());
    for _ in 0..n {
        let b = src.get_byteu();
        dst.put_byte(b);
    }
}

impl BitstreamFilter for Media100ToMjpegBBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // codec_ids = { AV_CODEC_ID_MEDIA100, AV_CODEC_ID_NONE }
        if par.codec_id != AV_CODEC_ID_MEDIA100 {
            return Err(averror(22)); // AVERROR(EINVAL)
        }
        self.width = par.width;
        self.height = par.height;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let in_size = packet.size();
        let in_data = packet.data();

        let mut second_field_offset: usize = 0;
        let mut next_field: usize = 0;
        let mut dht_offset = [0u32; 2];
        let mut dqt_offset = [0u32; 2];
        let mut sod_offset = [0u32; 2];
        let mut sof_offset = [0u32; 2];
        let mut sos_offset = [0u32; 2];

        // av_new_packet(out, in->size + 1024)
        let mut pb = ByteWriter::new(in_size + 1024);
        let mut gb = ByteReader::new(in_data);

        let mut field = 0usize;
        loop {
            pb.put_be32(0);
            pb.put_be32(u32::from_be_bytes(*b"mjpg"));
            pb.put_be32(0);
            pb.put_be32(0);
            for _ in 0..6 {
                pb.put_be32(0);
            }

            sof_offset[field] = pb.tell() as u32;
            pb.put_be16(17);
            pb.put_byte(8);
            pb.put_be16((self.height / 2) as u16);
            pb.put_be16(self.width as u16);
            pb.put_byte(3);
            pb.put_byte(1);
            pb.put_byte(0x21);
            pb.put_byte(0);
            pb.put_byte(2);
            pb.put_byte(0x11);
            pb.put_byte(1);
            pb.put_byte(3);
            pb.put_byte(0x11);
            pb.put_byte(1);

            sos_offset[field] = pb.tell() as u32;
            pb.put_be16(12);
            pb.put_byte(3);
            pb.put_byte(1);
            pb.put_byte(0);
            pb.put_byte(2);
            pb.put_byte(0x11);
            pb.put_byte(3);
            pb.put_byte(0x11);
            pb.put_byte(0);
            pb.put_byte(0);
            pb.put_byte(0);

            dqt_offset[field] = pb.tell() as u32;
            pb.put_be16(132);
            pb.put_byte(0);
            gb.skip(4);
            for _ in 0..64 {
                // bytestream2_put_byte(&pb, bytestream2_get_be32(&gb));
                pb.put_byte(gb.get_be32() as u8);
            }
            pb.put_byte(1);
            for _ in 0..64 {
                pb.put_byte(gb.get_be32() as u8);
            }

            dht_offset[field] = 0;
            sod_offset[field] = pb.tell() as u32;

            // for (int i = tell + 8; next_field == 0 && i < in->size - 4; i++)
            // int arithmetic: no loop when in->size < 5.
            if in_size >= 5 {
                let mut i = gb.tell() + 8;
                while next_field == 0 && i < in_size - 4 {
                    if rb32(&in_data[i..]) == 0x0000_0001 {
                        next_field = i;
                        break;
                    }
                    i += 1;
                }
            }

            gb.skip(8);
            // unsigned subtraction: wraps when next_field < tell (then the
            // copy is bounded by the remaining input and output space).
            let requested = (next_field as u32).wrapping_sub(gb.tell() as u32);
            copy_buffer(&mut pb, &mut gb, requested);
            pb.put_be64(0);

            if field == 0 {
                field = 1;
                second_field_offset = pb.tell();
                next_field = in_size;
                continue;
            }
            break;
        }

        // AV_WB32 patches (unchecked raw writes in C).
        pb.set_be32(8, second_field_offset as u32);
        pb.set_be32(12, second_field_offset as u32);
        pb.set_be32(16, second_field_offset as u32);
        pb.set_be32(20, dqt_offset[0]);
        pb.set_be32(24, dht_offset[0]);
        pb.set_be32(28, sof_offset[0]);
        pb.set_be32(32, sos_offset[0]);
        pb.set_be32(36, sod_offset[0]);

        let tell = pb.tell() as u32;
        let sfo = second_field_offset as u32;
        pb.set_be32(second_field_offset + 8, tell.wrapping_sub(sfo));
        pb.set_be32(second_field_offset + 12, tell.wrapping_sub(sfo));
        pb.set_be32(second_field_offset + 16, 0);
        pb.set_be32(second_field_offset + 20, dqt_offset[1].wrapping_sub(sfo));
        pb.set_be32(second_field_offset + 24, dht_offset[1]);
        pb.set_be32(second_field_offset + 28, sof_offset[1].wrapping_sub(sfo));
        pb.set_be32(second_field_offset + 32, sos_offset[1].wrapping_sub(sfo));
        pb.set_be32(second_field_offset + 36, sod_offset[1].wrapping_sub(sfo));

        // out->size = bytestream2_tell_p(&pb);
        Ok(Some(crate::packet_with_data(packet, pb.written().to_vec())))
    }

    fn name(&self) -> &'static str {
        "media100_to_mjpegb"
    }
}
