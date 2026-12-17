//! `truehd_core` bitstream filter (`libavcodec/bsf/truehd_core.c`, release/9.1).
//!
//! Strips the substream data from TrueHD packets, keeping the major sync
//! header and the substream headers of the first three substreams:
//!
//! 1. the 12-bit frame size in the first two bytes must cover the packet;
//! 2. if the packet starts with a major sync (`0xf8726fba`), the MLP major
//!    sync header is parsed (`ff_mlp_read_major_sync`, including its CRC-16
//!    check) and remembered in the filter context;
//! 3. the four 1-bit "substream" flags, the 12-bit offset and the optional
//!    16-bit extra word of every substream are read;
//! 4. when the resulting header-only size is smaller than the input, the
//!    packet is rewritten: the major sync header (if any) is patched
//!    (substream count, checksum) and the substream headers are re-emitted
//!    with a recomputed parity nibble.
//!
//! Traps reproduced from C: `s->hdr` is *not* reset when a packet has no
//! major sync, so a following packet without one reuses the previous
//! packet's `num_substreams`; `last_offset` only accounts for the first
//! three substreams; the checksum is only recomputed when a major sync was
//! seen in this packet.
//!
//! The C `init` sets `par_out->profile = AV_PROFILE_UNKNOWN`, exposed via
//! [`TruehdCoreBsf::profile_out`].  `av_assert1(reduce >= 0 && reduce % 2 == 0)`
//! is compiled out in release builds; where C would move the data pointer
//! backwards (undefined behaviour) this port returns `AVERROR_INVALIDDATA`
//! instead (documented limit).

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEHD;
use rustmpeg_codec_core::codec_par::{AVCodecParameters, AV_PROFILE_UNKNOWN};
use rustmpeg_codec_core::traits::BitstreamFilter;
use rustmpeg_util::{
    crc::{av_crc, av_crc_init},
    error::AVERROR_INVALIDDATA,
    AVPacket,
};

/// `MAX_SUBSTREAMS` (`mlp.h`).
const MAX_SUBSTREAMS: i32 = 4;

/// `SYNC_TRUEHD` / `SYNC_MLP` (`mlp.h`).
const SYNC_TRUEHD: i32 = 0xba;
const SYNC_MLP: i32 = 0xbb;

/// `MLPHeaderInfo` (`mlp_parse.h`): only `num_substreams` is used by the
/// filter, the other fields are parsed to consume the same bits as C.
#[derive(Debug, Clone, Copy, Default)]
struct MlpHeaderInfo {
    num_substreams: i32,
}

/// `mlp_samplerate` (`mlp_parse.h`).
fn mlp_samplerate(input: i32) -> i32 {
    if input == 0xF {
        return 0;
    }
    (if input & 8 != 0 { 44100 } else { 48000 }) << (input & 7)
}

/// `mlp_get_major_sync_size` (`mlp_parse.c`).
fn mlp_get_major_sync_size(buf: &[u8]) -> i32 {
    if buf.len() < 28 {
        return -1;
    }
    let mut size = 28i32;
    if crate::rb32(buf) == 0xf872_6fba {
        let has_extension = buf[25] & 1;
        if has_extension != 0 {
            let extensions = i32::from(buf[26] >> 4);
            size += 2 + extensions * 2;
        }
    }
    size
}

/// CRC table for `ff_mlp_checksum16`'s polynomial 0x002D (16 bits, BE).
fn crc_table_2d() -> &'static [u32; 1024] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<[u32; 1024]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 1024];
        let _ = av_crc_init(&mut t, false, 16, 0x002D, 1024 * 4);
        t
    })
}

/// `ff_mlp_checksum16` (`mlp.c`): CRC over the header minus its last two
/// bytes, XORed with the stored little-endian checksum.
fn mlp_checksum16(buf: &[u8], buf_size: usize) -> u16 {
    if buf_size < 2 || buf_size > buf.len() {
        return 0;
    }
    let crc = av_crc(crc_table_2d(), 0, &buf[..buf_size - 2]);
    let last = u16::from_le_bytes([buf[buf_size - 2], buf[buf_size - 1]]);
    (crc as u16) ^ last
}

/// `ff_mlp_read_major_sync` (`mlp_parse.c`). `gb` is freshly initialised.
fn ff_mlp_read_major_sync(gb: &mut GetBitContext<'_>) -> Result<MlpHeaderInfo, i32> {
    let mut mh = MlpHeaderInfo::default();

    let header_size = mlp_get_major_sync_size(gb.buffer());
    if header_size < 0 || gb.bits_left() < header_size << 3 {
        // "packet too short, unable to read major sync"
        return Err(AVERROR_INVALIDDATA);
    }

    let checksum = mlp_checksum16(gb.buffer(), header_size as usize - 2);
    let stored = u16::from_le_bytes([
        gb.buffer()[header_size as usize - 2],
        gb.buffer()[header_size as usize - 1],
    ]);
    if checksum != stored {
        // "major sync info header checksum error"
        return Err(AVERROR_INVALIDDATA);
    }

    if gb.get_bits(24) != 0xf8_726f {
        /* Sync words */
        return Err(AVERROR_INVALIDDATA);
    }

    let stream_type = gb.get_bits(8) as i32;

    let ratebits;
    if stream_type == SYNC_MLP {
        gb.skip_bits(4); // group1_bits
        gb.skip_bits(4); // group2_bits
        ratebits = gb.get_bits(4) as i32;
        gb.skip_bits(4); // group2 samplerate
        gb.skip_bits(11);
        gb.skip_bits(5); // channel_arrangement
    } else if stream_type == SYNC_TRUEHD {
        ratebits = gb.get_bits(4) as i32;
        gb.skip_bits(4);
        gb.skip_bits(2); // channel_modifier_thd_stream0
        gb.skip_bits(2); // channel_modifier_thd_stream1
        gb.skip_bits(5); // channel_arrangement
        gb.skip_bits(2); // channel_modifier_thd_stream2
        gb.skip_bits(13); // channel_arrangement (stream 2)
    } else {
        return Err(AVERROR_INVALIDDATA);
    }
    let _ = mlp_samplerate(ratebits);

    gb.skip_bits_long(48);
    gb.skip_bits1(); // is_vbr
    gb.skip_bits(15); // peak_bitrate
    mh.num_substreams = gb.get_bits(4) as i32;
    gb.skip_bits(2);
    gb.skip_bits(2); // extended_substream_info
    gb.skip_bits(8); // substream_info
    gb.skip_bits_long((header_size - 18) * 8);

    Ok(mh)
}

/// The `truehd_core` bitstream filter.
#[derive(Debug, Clone, Default)]
pub struct TruehdCoreBsf {
    profile_out: i32,
    /// `MLPHeaderInfo hdr` carried across packets (only flushed by
    /// [`BitstreamFilter::flush`]).
    hdr: MlpHeaderInfo,
}

impl TruehdCoreBsf {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `AVBSFContext.par_out.profile` after `init` (always
    /// `AV_PROFILE_UNKNOWN`).
    #[must_use]
    pub fn profile_out(&self) -> i32 {
        self.profile_out
    }
}

impl BitstreamFilter for TruehdCoreBsf {
    fn init(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.codec_id != AV_CODEC_ID_TRUEHD {
            return Err(rustmpeg_util::error::averror(22)); // AVERROR(EINVAL)
        }
        // truehd_core_init: ctx->par_out->profile = AV_PROFILE_UNKNOWN;
        self.profile_out = AV_PROFILE_UNKNOWN;
        Ok(())
    }

    fn filter(&mut self, packet: &AVPacket) -> Result<Option<AVPacket>, i32> {
        let data = packet.data();
        if data.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }

        let in_size = i32::from(crate::rb16(data) & 0xFFF) * 2;
        if in_size < 4 || in_size as usize > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }

        if data.len() - 4 > i32::MAX as usize / 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut gbc = GetBitContext::init_get_bits(&data[4..]);

        let mut have_header = false;
        if gbc.show_bits_long(32) == 0xf872_6fba {
            self.hdr = ff_mlp_read_major_sync(&mut gbc)?;
            have_header = true;
        }

        if self.hdr.num_substreams > MAX_SUBSTREAMS {
            return Err(AVERROR_INVALIDDATA);
        }

        // AccessUnit units[MAX_SUBSTREAMS]: bits[4], offset, optional.
        let mut units = [([0u8; 4], 0u16, 0u16); MAX_SUBSTREAMS as usize];
        let mut last_offset = 0i32;
        let mut substream_bytes = 0i32;
        for i in 0..self.hdr.num_substreams {
            let mut bits = [0u8; 4];
            for b in bits.iter_mut() {
                *b = gbc.get_bits1() as u8;
            }
            units[i as usize].0 = bits;
            let offset = gbc.get_bits(12) as u16;
            units[i as usize].1 = offset;
            if i < 3 {
                last_offset = i32::from(offset) * 2;
                substream_bytes += 2;
            }
            if bits[0] != 0 {
                let optional = gbc.get_bits(16) as u16;
                units[i as usize].2 = optional;
                if i < 3 {
                    substream_bytes += 2;
                }
            }
        }
        let end = gbc.get_bits_count() >> 3;

        let mut out_size = end + 4 + last_offset;
        if out_size < in_size {
            let reduce = end - i32::from(have_header) * 28 - substream_bytes;
            // av_assert1(reduce >= 0 && reduce % 2 == 0) is a no-op in
            // release builds; a negative reduce would move pkt->data
            // backwards (UB).  Reject it instead.
            if reduce < 0 || reduce % 2 != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let dts = crate::rb16(&data[2..]);
            let mut out = data[reduce as usize..].to_vec();
            out_size -= reduce;
            out.resize(out_size as usize, 0);

            let mut header = [0u8; 28];
            if have_header {
                header.copy_from_slice(&data[4..32]);
                header[16] = (header[16] & 0x0c) | ((self.hdr.num_substreams.min(3) as u8) << 4);
                header[17] &= 0x7f;
                header[25] &= 0xfe;
                let checksum = mlp_checksum16(&header, 26);
                header[26..28].copy_from_slice(&checksum.to_le_bytes());
            }

            // AV_WB16(pkt->data + 2, dts);
            out[2] = (dts >> 8) as u8;
            out[3] = dts as u8;
            let mut parity_nibble = dts;
            parity_nibble ^= (out_size / 2) as u16;

            let mut bpos = 0usize;
            for i in 0..self.hdr.num_substreams.min(3) {
                let (bits, offset, optional) = units[i as usize];
                let mut substr_hdr: u16 = (u16::from(bits[0])) << 15;
                substr_hdr |= (u16::from(bits[1])) << 14;
                substr_hdr |= (u16::from(bits[2])) << 13;
                substr_hdr |= (u16::from(bits[3])) << 12;
                substr_hdr |= offset;

                let at = usize::from(have_header) * 28 + 4 + bpos;
                out[at] = (substr_hdr >> 8) as u8;
                out[at + 1] = substr_hdr as u8;

                parity_nibble ^= substr_hdr;
                bpos += 2;

                if bits[0] != 0 {
                    let at = usize::from(have_header) * 28 + 4 + bpos;
                    out[at] = (optional >> 8) as u8;
                    out[at + 1] = optional as u8;
                    parity_nibble ^= optional;
                    bpos += 2;
                }
            }

            parity_nibble ^= parity_nibble >> 8;
            parity_nibble ^= parity_nibble >> 4;
            parity_nibble &= 0xF;

            let mut auheader: u16 = (parity_nibble ^ 0xF) << 12;
            auheader |= (out_size / 2) as u16 & 0x0fff;
            out[0] = (auheader >> 8) as u8;
            out[1] = auheader as u8;

            if have_header {
                out[4..32].copy_from_slice(&header);
            }

            Ok(Some(crate::packet_with_data(packet, out)))
        } else {
            Ok(Some(packet.clone()))
        }
    }

    fn flush(&mut self) {
        // truehd_core_flush: memset(&s->hdr, 0, sizeof(s->hdr));
        self.hdr = MlpHeaderInfo::default();
    }

    fn name(&self) -> &'static str {
        "truehd_core"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MLP;

    fn init(bsf: &mut TruehdCoreBsf) {
        bsf.init(&AVCodecParameters::new(1, AV_CODEC_ID_TRUEHD))
            .unwrap();
    }

    #[test]
    fn short_packet_is_rejected() {
        let mut bsf = TruehdCoreBsf::new();
        init(&mut bsf);
        let err = bsf.filter(&AVPacket::new(&[0, 0, 0])).unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }

    #[test]
    fn size_larger_than_packet_is_rejected() {
        let mut bsf = TruehdCoreBsf::new();
        init(&mut bsf);
        // in_size = (0x0FFF & 0xFFF) * 2 = 8190 > 4
        let err = bsf
            .filter(&AVPacket::new(&[0x0F, 0xFF, 0, 0, 0, 0]))
            .unwrap_err();
        assert_eq!(err, AVERROR_INVALIDDATA);
    }

    #[test]
    fn wrong_codec_is_rejected() {
        let mut bsf = TruehdCoreBsf::new();
        let p = AVCodecParameters::new(1, AV_CODEC_ID_MLP);
        assert_eq!(bsf.init(&p), Err(rustmpeg_util::error::averror(22)));
    }
}
