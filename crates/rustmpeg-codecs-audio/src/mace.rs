//! MACE 3:1 / 6:1 decoder — literal port of `libavcodec/mace.c`.
//!
//! Output is `AV_SAMPLE_FMT_S16P` (planar, one plane per channel), exactly as
//! upstream sets it in `mace_decode_init`. The predictor state is kept in
//! `i16` with C's wraparound (the C fields are `int16_t`), and the "broken"
//! clip helper that keeps binary-identical output to the original Macintosh
//! decoder is reproduced verbatim.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16P, AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket, AVRational,
};

/// `MACEtab1`.
const MACE_TAB1: [i16; 8] = [-13, 8, 76, 222, 222, 76, 8, -13];

/// `MACEtab3`.
const MACE_TAB3: [i16; 4] = [-18, 140, 140, -18];

/// `MACEtab2[128][4]`.
const MACE_TAB2: [[i16; 4]; 128] = [
    [37, 116, 206, 330],
    [39, 121, 216, 346],
    [41, 127, 225, 361],
    [42, 132, 235, 377],
    [44, 137, 245, 392],
    [46, 144, 256, 410],
    [48, 150, 267, 428],
    [51, 157, 280, 449],
    [53, 165, 293, 470],
    [55, 172, 306, 490],
    [58, 179, 319, 511],
    [60, 187, 333, 534],
    [63, 195, 348, 557],
    [66, 205, 364, 583],
    [69, 214, 380, 609],
    [72, 223, 396, 635],
    [75, 233, 414, 663],
    [79, 244, 433, 694],
    [82, 254, 453, 725],
    [86, 265, 472, 756],
    [90, 278, 495, 792],
    [94, 290, 516, 826],
    [98, 303, 538, 862],
    [102, 316, 562, 901],
    [107, 331, 588, 942],
    [112, 345, 614, 983],
    [117, 361, 641, 1027],
    [122, 377, 670, 1074],
    [127, 394, 701, 1123],
    [133, 411, 732, 1172],
    [139, 430, 764, 1224],
    [145, 449, 799, 1280],
    [152, 469, 835, 1337],
    [159, 490, 872, 1397],
    [166, 512, 911, 1459],
    [173, 535, 951, 1523],
    [181, 558, 993, 1590],
    [189, 584, 1038, 1663],
    [197, 610, 1085, 1738],
    [206, 637, 1133, 1815],
    [215, 665, 1183, 1895],
    [225, 695, 1237, 1980],
    [235, 726, 1291, 2068],
    [246, 759, 1349, 2161],
    [257, 792, 1409, 2257],
    [268, 828, 1472, 2357],
    [280, 865, 1538, 2463],
    [293, 903, 1606, 2572],
    [306, 944, 1678, 2688],
    [319, 986, 1753, 2807],
    [334, 1030, 1832, 2933],
    [349, 1076, 1914, 3065],
    [364, 1124, 1999, 3202],
    [380, 1174, 2088, 3344],
    [398, 1227, 2182, 3494],
    [415, 1281, 2278, 3649],
    [434, 1339, 2380, 3811],
    [453, 1398, 2486, 3982],
    [473, 1461, 2598, 4160],
    [495, 1526, 2714, 4346],
    [517, 1594, 2835, 4540],
    [540, 1665, 2961, 4741],
    [564, 1740, 3093, 4953],
    [589, 1818, 3232, 5175],
    [615, 1898, 3375, 5405],
    [643, 1984, 3527, 5647],
    [671, 2072, 3683, 5898],
    [701, 2164, 3848, 6161],
    [733, 2261, 4020, 6438],
    [766, 2362, 4199, 6724],
    [800, 2467, 4386, 7024],
    [836, 2578, 4583, 7339],
    [873, 2692, 4786, 7664],
    [912, 2813, 5001, 8008],
    [952, 2938, 5223, 8364],
    [995, 3070, 5457, 8739],
    [1039, 3207, 5701, 9129],
    [1086, 3350, 5956, 9537],
    [1134, 3499, 6220, 9960],
    [1185, 3655, 6497, 10404],
    [1238, 3818, 6788, 10869],
    [1293, 3989, 7091, 11355],
    [1351, 4166, 7407, 11861],
    [1411, 4352, 7738, 12390],
    [1474, 4547, 8084, 12946],
    [1540, 4750, 8444, 13522],
    [1609, 4962, 8821, 14126],
    [1680, 5183, 9215, 14756],
    [1756, 5415, 9626, 15415],
    [1834, 5657, 10057, 16104],
    [1916, 5909, 10505, 16822],
    [2001, 6173, 10975, 17574],
    [2091, 6448, 11463, 18356],
    [2184, 6736, 11974, 19175],
    [2282, 7037, 12510, 20032],
    [2383, 7351, 13068, 20926],
    [2490, 7679, 13652, 21861],
    [2601, 8021, 14260, 22834],
    [2717, 8380, 14897, 23854],
    [2838, 8753, 15561, 24918],
    [2965, 9144, 16256, 26031],
    [3097, 9553, 16982, 27193],
    [3236, 9979, 17740, 28407],
    [3380, 10424, 18532, 29675],
    [3531, 10890, 19359, 31000],
    [3688, 11375, 20222, 32382],
    [3853, 11883, 21125, 32767],
    [4025, 12414, 22069, 32767],
    [4205, 12967, 23053, 32767],
    [4392, 13546, 24082, 32767],
    [4589, 14151, 25157, 32767],
    [4793, 14783, 26280, 32767],
    [5007, 15442, 27452, 32767],
    [5231, 16132, 28678, 32767],
    [5464, 16851, 29957, 32767],
    [5708, 17603, 31294, 32767],
    [5963, 18389, 32691, 32767],
    [6229, 19210, 32767, 32767],
    [6507, 20067, 32767, 32767],
    [6797, 20963, 32767, 32767],
    [7101, 21899, 32767, 32767],
    [7418, 22876, 32767, 32767],
    [7749, 23897, 32767, 32767],
    [8095, 24964, 32767, 32767],
    [8456, 26078, 32767, 32767],
    [8833, 27242, 32767, 32767],
    [9228, 28457, 32767, 32767],
    [9639, 29727, 32767, 32767],
];

/// `MACEtab4[128][2]`.
const MACE_TAB4: [[i16; 2]; 128] = [
    [64, 216],
    [67, 226],
    [70, 236],
    [74, 246],
    [77, 257],
    [80, 268],
    [84, 280],
    [88, 294],
    [92, 307],
    [96, 321],
    [100, 334],
    [104, 350],
    [109, 365],
    [114, 382],
    [119, 399],
    [124, 416],
    [130, 434],
    [136, 454],
    [142, 475],
    [148, 495],
    [155, 519],
    [162, 541],
    [169, 564],
    [176, 590],
    [185, 617],
    [193, 644],
    [201, 673],
    [210, 703],
    [220, 735],
    [230, 767],
    [240, 801],
    [251, 838],
    [262, 876],
    [274, 914],
    [286, 955],
    [299, 997],
    [312, 1041],
    [326, 1089],
    [341, 1138],
    [356, 1188],
    [372, 1241],
    [388, 1297],
    [406, 1354],
    [424, 1415],
    [443, 1478],
    [462, 1544],
    [483, 1613],
    [505, 1684],
    [527, 1760],
    [551, 1838],
    [576, 1921],
    [601, 2007],
    [628, 2097],
    [656, 2190],
    [686, 2288],
    [716, 2389],
    [748, 2496],
    [781, 2607],
    [816, 2724],
    [853, 2846],
    [891, 2973],
    [930, 3104],
    [972, 3243],
    [1016, 3389],
    [1061, 3539],
    [1108, 3698],
    [1158, 3862],
    [1209, 4035],
    [1264, 4216],
    [1320, 4403],
    [1379, 4599],
    [1441, 4806],
    [1505, 5019],
    [1572, 5244],
    [1642, 5477],
    [1715, 5722],
    [1792, 5978],
    [1872, 6245],
    [1955, 6522],
    [2043, 6813],
    [2134, 7118],
    [2229, 7436],
    [2329, 7767],
    [2432, 8114],
    [2541, 8477],
    [2655, 8854],
    [2773, 9250],
    [2897, 9663],
    [3026, 10094],
    [3162, 10546],
    [3303, 11016],
    [3450, 11508],
    [3604, 12020],
    [3765, 12556],
    [3933, 13118],
    [4108, 13703],
    [4292, 14315],
    [4483, 14953],
    [4683, 15621],
    [4892, 16318],
    [5111, 17046],
    [5339, 17807],
    [5577, 18602],
    [5826, 19433],
    [6086, 20300],
    [6358, 21205],
    [6642, 22152],
    [6938, 23141],
    [7248, 24173],
    [7571, 25252],
    [7909, 26380],
    [8262, 27557],
    [8631, 28786],
    [9016, 30072],
    [9419, 31413],
    [9839, 32767],
    [10278, 32767],
    [10737, 32767],
    [11216, 32767],
    [11717, 32767],
    [12240, 32767],
    [12786, 32767],
    [13356, 32767],
    [13953, 32767],
    [14576, 32767],
    [15226, 32767],
    [15906, 32767],
    [16615, 32767],
];

/// `ChannelData`.
#[derive(Debug, Clone, Copy, Default)]
struct ChannelData {
    index: i16,
    factor: i16,
    prev2: i16,
    previous: i16,
    level: i16,
}

/// `tabs[]` entry.
struct Tabs {
    tab1: &'static [i16],
    stride: usize,
}

/// `tabs[]`: {MACEtab1, &MACEtab2[0][0], 4}, {MACEtab3, &MACEtab4[0][0], 2},
/// {MACEtab1, &MACEtab2[0][0], 4}. The second table is selected by `tab_idx`.
const TABS: [Tabs; 3] = [
    Tabs {
        tab1: &MACE_TAB1,
        stride: 4,
    },
    Tabs {
        tab1: &MACE_TAB3,
        stride: 2,
    },
    Tabs {
        tab1: &MACE_TAB1,
        stride: 4,
    },
];

/// `QT_8S_2_16S(x)`.
#[inline]
fn qt_8s_2_16s(x: i32) -> i16 {
    ((x & 0xFF00) | ((x >> 8) & 0xFF)) as i16
}

/// `mace_broken_clip_int16`.
#[inline]
fn mace_broken_clip_int16(n: i32) -> i16 {
    if n > 32767 {
        32767
    } else if n < -32768 {
        -32767
    } else {
        n as i16
    }
}

/// `read_table`.
fn read_table(chd: &mut ChannelData, val: u8, tab_idx: usize) -> i16 {
    let stride = TABS[tab_idx].stride;
    let row = ((chd.index as i32 & 0x7f0) >> 4) as usize;
    let val = val as usize;

    let tab2: i16 = if tab_idx == 1 {
        MACE_TAB4[row][if val < stride {
            val
        } else {
            2 * stride - val - 1
        }]
    } else {
        MACE_TAB2[row][if val < stride {
            val
        } else {
            2 * stride - val - 1
        }]
    };
    let current = if val < stride { tab2 } else { -1 - tab2 };

    chd.index =
        (chd.index as i32 + TABS[tab_idx].tab1[val] as i32 - ((chd.index as i32) >> 5)) as i16;
    if chd.index < 0 {
        chd.index = 0;
    }

    current
}

/// `chomp3`.
fn chomp3(chd: &mut ChannelData, output: &mut [i16], out_pos: usize, val: u8, tab_idx: usize) {
    let current = read_table(chd, val, tab_idx);

    let mut current = mace_broken_clip_int16(current as i32 + chd.level as i32);

    chd.level = current.wrapping_sub(current >> 3);
    current = qt_8s_2_16s(current as i32);
    output[out_pos] = current;
}

/// `chomp6`.
fn chomp6(chd: &mut ChannelData, output: &mut [i16], out_pos: usize, val: u8, tab_idx: usize) {
    let current = read_table(chd, val, tab_idx);

    if ((chd.previous ^ current) as i32) >= 0 {
        chd.factor = std::cmp::min(chd.factor as i32 + 506, 32767) as i16;
    } else if chd.factor as i32 - 314 < -32768 {
        chd.factor = -32767;
    } else {
        chd.factor -= 314;
    }

    let mut current = mace_broken_clip_int16(current as i32 + chd.level as i32);

    chd.level = ((current as i32 * chd.factor as i32) >> 15) as i16;
    current >>= 1;

    output[out_pos] = qt_8s_2_16s(
        chd.previous as i32 + chd.prev2 as i32 - (((chd.prev2 as i32) - current as i32) >> 2),
    );
    output[out_pos + 1] = qt_8s_2_16s(
        chd.previous as i32 + current as i32 + (((chd.prev2 as i32) - current as i32) >> 2),
    );
    chd.prev2 = chd.previous;
    chd.previous = current;
}

/// MACE 3:1 / 6:1 decoder (`ff_mace3_decoder` / `ff_mace6_decoder`).
pub struct MaceDecoder {
    chd: [ChannelData; 2],
    codec_id: i32,
    is_mace3: bool,
    channels: usize,
    sample_rate: i32,
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl MaceDecoder {
    #[must_use]
    pub fn new(codec_id: i32) -> Self {
        Self {
            chd: [ChannelData::default(); 2],
            codec_id,
            is_mace3: codec_id == AV_CODEC_ID_MACE3,
            channels: 1,
            sample_rate: 44100,
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }

    /// `mace_decode_frame`.
    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let channels = self.channels;
        let is_mace3 = self.is_mace3;
        let is3 = is_mace3 as usize;
        let mut buf_size = data.len();

        if buf_size % (channels << is3) != 0 {
            buf_size -= buf_size % (channels << is3);
            if buf_size == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let nb_samples = 3 * ((buf_size as i64) << (1 - is3)) / channels as i64;
        if nb_samples > i32::MAX as i64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_samples = nb_samples as usize;

        let mut planes: Vec<Vec<i16>> = vec![vec![0i16; nb_samples]; channels];

        for i in 0..channels {
            let output = &mut planes[i];
            let mut out_pos = 0usize;
            for j in 0..buf_size / (channels << is3) {
                for k in 0..(1usize << is3) {
                    let pkt = data[(i << is3) + ((j * channels) << is3) + k];
                    let val: [[u8; 3]; 2] = [
                        [pkt >> 5, (pkt >> 3) & 3, pkt & 7],
                        [pkt & 7, (pkt >> 3) & 3, pkt >> 5],
                    ];
                    for l in 0..3 {
                        if is_mace3 {
                            chomp3(&mut self.chd[i], output, out_pos, val[1][l], l);
                        } else {
                            chomp6(&mut self.chd[i], output, out_pos, val[0][l], l);
                        }
                        out_pos += 1 << (1 - is3);
                    }
                }
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_S16P;
        frame.channels = channels as i32;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = nb_samples as i32;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = if channels == 2 { 0x3 } else { 0x4 };
        for (i, plane) in planes.iter().enumerate() {
            let bytes: Vec<u8> = plane.iter().flat_map(|s| s.to_le_bytes()).collect();
            frame.linesize[i] = bytes.len() as i32;
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for MaceDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let channels = par.ch_layout.nb_channels;
        if !(1..=2).contains(&channels) {
            return Err(-22); // AVERROR(EINVAL)
        }
        self.channels = channels as usize;
        if par.sample_rate > 0 {
            self.sample_rate = par.sample_rate;
        }
        self.chd = [ChannelData::default(); 2];
        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.decode_packet(pkt.data())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.chd = [ChannelData::default(); 2];
    }

    fn codec_id(&self) -> i32 {
        self.codec_id
    }

    fn name(&self) -> &'static str {
        if self.is_mace3 { "mace3" } else { "mace6" }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_codec_core::codec_par::ChannelLayout;

    fn par(channels: i32, codec_id: i32) -> AVCodecParameters {
        let mut p = AVCodecParameters::new(1, codec_id);
        p.sample_rate = 44100;
        p.ch_layout = ChannelLayout {
            mask: 0,
            nb_channels: channels,
        };
        p
    }

    #[test]
    fn init_rejects_more_than_two_channels() {
        let mut d = MaceDecoder::new(AV_CODEC_ID_MACE3);
        assert_eq!(d.open(&par(3, AV_CODEC_ID_MACE3)).unwrap_err(), -22);
    }

    #[test]
    fn mace3_odd_single_byte_is_invalid() {
        // MACE 3:1 consumes bytes in pairs per channel (channels << 1), so a
        // lone byte for mono is truncated to nothing -> AVERROR_INVALIDDATA.
        let mut d = MaceDecoder::new(AV_CODEC_ID_MACE3);
        d.open(&par(1, AV_CODEC_ID_MACE3)).unwrap();
        assert_eq!(
            d.send_packet(Some(&AVPacket::new(&[0u8]))).unwrap_err(),
            AVERROR_INVALIDDATA
        );
    }

    #[test]
    fn mace6_odd_stereo_byte_is_truncated() {
        // MACE 6:1 stereo requires 2-byte groups; 3 bytes -> 2 decoded.
        let mut d = MaceDecoder::new(AV_CODEC_ID_MACE6);
        d.open(&par(2, AV_CODEC_ID_MACE6)).unwrap();
        d.send_packet(Some(&AVPacket::new(&[1u8, 2, 3]))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 3 * 2 * 2 / 2);
    }

    #[test]
    fn output_is_planar_s16() {
        let mut d = MaceDecoder::new(AV_CODEC_ID_MACE3);
        d.open(&par(2, AV_CODEC_ID_MACE3)).unwrap();
        d.send_packet(Some(&AVPacket::new(&[0u8; 8]))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.format, AV_SAMPLE_FMT_S16P);
        assert_eq!(f.channels, 2);
        assert_eq!(f.nb_samples, 3 * 8 / 2);
        assert_eq!(f.plane(0).len(), 12 * 2);
        assert_eq!(f.plane(1).len(), 12 * 2);
    }
}
