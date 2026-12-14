//! Raw AC-3/E-AC-3 container - port of `libavformat/ac3dec.c`:

//! probe by syncword + frame-size chain validation, packets are whole

//! syncframes split by the header frame_size. The muxer is a passthrough

//! (raw AC-3 has no header; packets are complete syncframes).



#![forbid(unsafe_code)]



use rustmpeg_codec_core::codec_id::*;

use rustmpeg_format_core::avio::{AvioRead, AvioWrite};

use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};

use rustmpeg_util::{pkt_flag, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};



const FRAME_SIZE_TAB: [[u16; 3]; 38] = [

    [64, 69, 96], [64, 70, 96], [80, 87, 120], [80, 88, 120],

    [96, 104, 144], [96, 105, 144], [112, 121, 168], [112, 122, 168],

    [128, 139, 192], [128, 140, 192], [160, 174, 240], [160, 175, 240],

    [192, 208, 288], [192, 209, 288], [224, 243, 336], [224, 244, 336],

    [256, 278, 384], [256, 279, 384], [320, 348, 480], [320, 349, 480],

    [384, 417, 576], [384, 418, 576], [448, 487, 672], [448, 488, 672],

    [512, 557, 768], [512, 558, 768], [640, 696, 960], [640, 697, 960],

    [768, 835, 1152], [768, 836, 1152], [896, 975, 1344], [896, 976, 1344],

    [1024, 1114, 1536], [1024, 1115, 1536], [1152, 1253, 1728], [1152, 1254, 1728],

    [1280, 1393, 1920], [1280, 1394, 1920],

];

const CHANNELS_TAB: [i32; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

const BITRATE_TAB: [i32; 19] = [

    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,

];

const SAMPLE_RATE_TAB: [i32; 4] = [48000, 44100, 32000, 0];

const CHANNEL_LAYOUT_TAB: [u64; 8] = [0x3, 0x4, 0x3, 0x7, 0x103, 0x107, 0x33, 0x37];



struct HdrInfo {

    bsid: i32,

    sr_code: i32,

    frame_size: usize,

    sample_rate: i32,

    channels: i32,

    channel_mode: i32,

    lfe_on: bool,

    bit_rate: i32,

}



/// Minimal syncframe header parse sufficient for demuxing (mirrors

/// ff_ac3_parse_header's plain-AC-3 path; E-AC-3 frame_size from its header).

fn parse_hdr(d: &[u8]) -> Option<HdrInfo> {

    if d.len() < 7 {

        return None;

    }

    let swapped = d[0] == 0x77 && d[1] == 0x0B;

    let (b0, b1) = if swapped { (d[1], d[0]) } else { (d[0], d[1]) };

    if b0 != 0x0B || b1 != 0x77 {

        return None;

    }

    // bits (BE): sync16 crc16 sr2 frmsize6 bsid5 bsmod3 acmod3 [dsur2] lfe1

    let get = |bitpos: usize, n: usize| -> u32 {

        let mut v = 0u32;

        for i in 0..n {

            let p = bitpos + i;

            let byte = if swapped {

                // byte-swapped stream: swap each 16-bit word first

                let bp = p >> 3;

                let w = bp & !1;

                let src = if (bp & 1) == 0 { d[w + 1] } else { d[w] };

                src

            } else {

                d[p >> 3]

            };

            v = (v << 1) | (((byte >> (7 - (p & 7))) & 1) as u32);

        }

        v

    };

    let bsid = get(40, 5) as i32;

    if bsid > 16 {

        return None;

    }

    if bsid > 10 {

        // E-AC-3: frame_type(2) substreamid(3) framesize11 sr...

        let frame_size = ((get(21, 11) as usize) + 1) << 1;

        let sr_code = get(32, 2) as i32;

        if sr_code == 3 {

            return None;

        }

        let sample_rate = SAMPLE_RATE_TAB[sr_code as usize];

        // num_blocks(2) when sr_code<3, channel_mode(3) lfe(1) follow; approximate fields

        let mut pos = 34;

        let _num_blocks = [1, 2, 3, 6][get(pos, 2) as usize];

        pos += 2;

        let channel_mode = get(pos, 3) as i32;

        pos += 3;

        let lfe_on = get(pos, 1) != 0;

        let channels = CHANNELS_TAB[channel_mode as usize] + lfe_on as i32;

        return Some(HdrInfo {

            bsid,

            sr_code,

            frame_size,

            sample_rate,

            channels,

            channel_mode,

            lfe_on,

            bit_rate: 0,

        });

    }

    let sr_code = get(32, 2) as i32;

    if sr_code == 3 {

        return None;

    }

    let fsc = get(34, 6) as usize;

    if fsc > 37 {

        return None;

    }

    let frame_size = FRAME_SIZE_TAB[fsc][sr_code as usize] as usize * 2;

    let channel_mode = get(48, 3) as i32;

    let mut pos = 51;

    if channel_mode == 2 {

        pos += 2;

    } else {

        if (channel_mode & 1) != 0 && channel_mode != 1 {

            pos += 2;

        }

        if (channel_mode & 4) != 0 {

            pos += 2;

        }

    }

    let lfe_on = get(pos, 1) != 0;

    let sr_shift = bsid.max(8) - 8;

    let sample_rate = SAMPLE_RATE_TAB[sr_code as usize] >> sr_shift;

    let channels = CHANNELS_TAB[channel_mode as usize] + lfe_on as i32;

    Some(HdrInfo {

        bsid,

        sr_code,

        frame_size,

        sample_rate,

        channels,

        channel_mode,

        lfe_on,

        bit_rate: BITRATE_TAB[(fsc >> 1) as usize] * 1000 >> sr_shift,

    })

}



#[derive(Debug, Default)]

pub struct Ac3Demuxer {

    data: Vec<u8>,

    pos: usize,

    next_pts: i64,

    started: bool,

    sample_rate: i32,

}



impl Ac3Demuxer {

    #[must_use]

    pub fn new() -> Self {

        Self::default()

    }



    /// Probe mirroring ac3_eac3_probe: count CRC-valid frames chained from
    /// the first syncword; score tiers match upstream
    /// (AVPROBE_SCORE_EXTENSION = 50).
    #[must_use]
    pub fn probe_bytes(data: &[u8]) -> i32 {
        fn frame_at(data: &[u8], off: usize) -> Option<usize> {
            let swapped = data.get(off) == Some(&0x77) && data.get(off + 1) == Some(&0x0B);
            let normal = data.get(off) == Some(&0x0B) && data.get(off + 1) == Some(&0x77);
            if !swapped && !normal {
                return None;
            }
            let hdr = parse_hdr(&data[off..])?;
            if hdr.frame_size < 7 || off + hdr.frame_size > data.len() {
                let _ = swapped;
                return None;
            }
            // CRC-16 ANSI over frame[2..] (swap-aware)
            let tab = rustmpeg_util::av_crc_get_table(rustmpeg_util::AvCrcId::Crc16Ansi);
            let crc_ok = match tab {
                Some(tab) if swapped => {
                    let mut tmp: Vec<u8> = data[off..off + hdr.frame_size].to_vec();
                    for pair in tmp.chunks_exact_mut(2) {
                        pair.swap(0, 1);
                    }
                    rustmpeg_util::av_crc(tab, 0, &tmp[2..]) == 0
                }
                Some(tab) => {
                    rustmpeg_util::av_crc(tab, 0, &data[off + 2..off + hdr.frame_size]) == 0
                }
                None => false,
            };
            if crc_ok {
                Some(hdr.frame_size)
            } else {
                None
            }
        }
        // first syncword position
        let mut first = None;
        let mut max_frames = 0i32;
        let mut i = 0usize;
        while i + 1 < data.len() {
            if (data[i] == 0x0B && data[i + 1] == 0x77) || (data[i] == 0x77 && data[i + 1] == 0x0B) {
                // count chain from here
                let mut frames = 0i32;
                let mut off = i;
                while let Some(sz) = frame_at(data, off) {
                    frames += 1;
                    off += sz;
                }
                if first.is_none() {
                    first = Some(frames);
                }
                max_frames = max_frames.max(frames);
                if i == 0 && first == Some(frames) {
                    break;
                }
                i += 1;
            } else {
                i += 1;
            }
        }
        let first_frames = first.unwrap_or(0);
        const EXT: i32 = 50;
        if first_frames >= 7 {
            EXT + 2
        } else if max_frames > 200 {
            EXT
        } else if max_frames >= 4 {
            EXT / 2
        } else if max_frames >= 1 {
            1
        } else {
            0
        }
    }

    fn load_all(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {

        let mut buf = vec![0u8; 8192];

        loop {

            match io.avio_read(&mut buf) {

                Ok(0) => break,

                Ok(n) => {

                    self.data.extend_from_slice(&buf[..n]);

                    if n < buf.len() {

                        break;

                    }

                }

                Err(e) => return Err(e),

            }

        }

        Ok(())

    }

}



impl InputFormat for Ac3Demuxer {

    fn probe(&self, data: &[u8]) -> i32 {

        Self::probe_bytes(data)

    }

    fn name(&self) -> &'static str {

        "ac3"

    }

    fn long_name(&self) -> &'static str {

        "raw AC-3"

    }



    fn read_header(&mut self, ctx: &mut AVFormatContext, io: &mut dyn AvioRead) -> Result<(), i32> {

        self.load_all(io)?;

        if self.data.is_empty() {

            return Err(AVERROR_INVALIDDATA);

        }

        // find first syncword

        let mut start = 0usize;

        loop {

            if start + 1 >= self.data.len() {

                return Err(AVERROR_INVALIDDATA);

            }

            if (self.data[start] == 0x0B && self.data[start + 1] == 0x77)

                || (self.data[start] == 0x77 && self.data[start + 1] == 0x0B)

            {

                break;

            }

            start += 1;

        }

        let hdr = parse_hdr(&self.data[start..]).ok_or(AVERROR_INVALIDDATA)?;

        self.pos = start;

        self.sample_rate = hdr.sample_rate;
        let dur_us = if hdr.bit_rate > 0 {
            (self.data.len() as i64 * 8 * 1_000_000) / hdr.bit_rate as i64
        } else {
            0
        };
        ctx.bit_rate = hdr.bit_rate as i64;
        if dur_us > 0 {
            ctx.duration = dur_us;
        }

        let st = ctx.new_stream();

        st.codecpar.codec_id = if hdr.bsid <= 10 { AV_CODEC_ID_AC3 } else { AV_CODEC_ID_EAC3 };

        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;

        st.codecpar.sample_rate = hdr.sample_rate;

        st.codecpar.ch_layout.nb_channels = hdr.channels;

        let mut mask = CHANNEL_LAYOUT_TAB[hdr.channel_mode as usize];

        if hdr.lfe_on {

            mask |= 0x8;

        }

        st.codecpar.ch_layout.mask = mask;

        st.codecpar.format = rustmpeg_util::AV_SAMPLE_FMT_FLTP;

        st.codecpar.bit_rate = hdr.bit_rate as i64;
        if dur_us > 0 {
            st.duration = dur_us * 90000 / 1_000_000;
        }

        st.time_base = rustmpeg_util::AVRational::new(1, 90000); // upstream raw-ac3 demuxer tb

        st.start_time = 0;

        ctx.format_name = if hdr.bsid <= 10 { "ac3".to_string() } else { "eac3".to_string() };
        ctx.format_long_name = if hdr.bsid <= 10 { "raw AC-3".to_string() } else { "raw E-AC-3".to_string() };

        ctx.start_time = 0;

        self.started = true;

        Ok(())

    }



    fn read_packet(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioRead) -> Result<AVPacket, i32> {

        if !self.started {

            return Err(AVERROR_INVALIDDATA);

        }

        let mut start = self.pos;

        loop {

            if start + 1 >= self.data.len() {

                return Err(AVERROR_EOF);

            }

            if (self.data[start] == 0x0B && self.data[start + 1] == 0x77)

                || (self.data[start] == 0x77 && self.data[start + 1] == 0x0B)

            {

                break;

            }

            start += 1;

        }

        let hdr = parse_hdr(&self.data[start..]).ok_or(AVERROR_INVALIDDATA)?;

        let len = hdr.frame_size.min(self.data.len() - start);

        if len < 7 {

            return Err(AVERROR_EOF);

        }

        let mut pkt = AVPacket::new(&self.data[start..start + len]);

        pkt.stream_index = 0;

        pkt.pts = self.next_pts;

        pkt.dts = self.next_pts;

        pkt.duration = (1536i64 * 90000 / self.sample_rate.max(1) as i64).max(1);

        pkt.pos = start as i64;

        pkt.flags = pkt_flag::KEY;

        if let Some(st) = ctx.streams.first_mut() {

            pkt.time_base = st.time_base;

        }

        self.next_pts += pkt.duration;

        self.pos = start + len;

        Ok(pkt)

    }

}



#[derive(Debug, Default)]

pub struct Ac3Muxer {

    started: bool,

}



impl Ac3Muxer {

    #[must_use]

    pub fn new() -> Self {

        Self::default()

    }

}



impl OutputFormat for Ac3Muxer {

    fn name(&self) -> &'static str {

        "ac3"

    }

    fn long_name(&self) -> &'static str {

        "raw AC-3"

    }



    fn write_header(&mut self, ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {

        let st = ctx.streams.first().ok_or(-22)?;

        if st.codecpar.codec_id != AV_CODEC_ID_AC3 && st.codecpar.codec_id != AV_CODEC_ID_EAC3 {

            return Err(-22);

        }

        self.started = true;

        ctx.format_name = "ac3".to_string();

        Ok(())

    }



    fn write_packet(&mut self, _ctx: &mut AVFormatContext, io: &mut dyn AvioWrite, pkt: &AVPacket) -> Result<(), i32> {

        if !self.started {

            return Err(-22);

        }

        io.avio_write(pkt.data())?;

        Ok(())

    }



    fn write_trailer(&mut self, _ctx: &mut AVFormatContext, _io: &mut dyn AvioWrite) -> Result<(), i32> {

        Ok(())

    }

}



#[cfg(test)]

mod tests {

    use super::*;



    #[test]

    fn probe_rejects_garbage() {

        assert_eq!(Ac3Demuxer::probe_bytes(b"hello world, not ac3......."), 0);

    }

}

