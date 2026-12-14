//! Wave-50 oracle tests: 8SVX (IFF fixtures via oracle) and Interplay ACM
//! (synthetic LE-bitstream packets; no oracle container path exists, verified
//! against an independent Python model of interplayacm.c).

use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_8SVX_EXP, AV_CODEC_ID_8SVX_FIB, AV_CODEC_ID_INTERPLAY_ACM};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::eightsvx::EightSvxDecoder;
use rustmpeg_codecs_audio::interplayacm::InterplayAcmDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

fn pcm_packet(channels: usize, header2: u8, chan_data: &[Vec<u8>]) -> Vec<u8> {
    // 8SVX packet layout: [b0][b1=init][ch0 hdr][ch0 data][ch1 hdr][ch1 data]
    // decoder: acc0 = data[1]+128; ch data at offset 2; ch1 acc at data[2+chan_size+1]
    let chan_size = chan_data[0].len();
    let mut pkt = vec![0u8, header2];
    for (i, cd) in chan_data.iter().enumerate() {
        if i > 0 {
            pkt.push(0);
            pkt.push(128);
        }
        pkt.extend_from_slice(cd);
        let _ = chan_size;
    }
    pkt
}

#[test]
fn eightsvx_fib_mono_oracle() {
    let mut chan = vec![0x88u8; 100];
    chan.extend(vec![0x21u8; 100]);
    chan.extend(vec![0xF0u8; 50]);
    let pkt = pcm_packet(1, 128, &[chan]);
    let want = hex_bytes(include_str!("eightsvx_ref.hex").trim());
    assert_eq!(want.len(), 500);

    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_8SVX_FIB);
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4; // FL
    par.sample_rate = 8000;
    let mut d = EightSvxDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 500);
    assert_eq!(f.plane(0), &want[..]);
}

#[test]
fn eightsvx_fib_stereo_oracle() {
    let mut chan0 = vec![0x88u8; 100];
    chan0.extend(vec![0x21u8; 100]);
    chan0.extend(vec![0xF0u8; 50]);
    let chan1 = vec![0x77u8; 250];
    let pkt = pcm_packet(2, 128, &[chan0, chan1]);
    let want_packed = hex_bytes(include_str!("eightsvx_st_ref.hex").trim());
    // oracle -f u8 interleaves; compare planar channels against deinterleaved,
    // allowing trailing pad bytes in oracle output.
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_8SVX_FIB);
    par.ch_layout.nb_channels = 2;
    par.ch_layout.mask = 0x3;
    par.sample_rate = 22050;
    let mut d = EightSvxDecoder::new();
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 500);
    for ch in 0..2 {
        let plane = f.plane(ch);
        for i in 0..500 {
            if plane[i] != want_packed[2 * i + ch] {
                eprintln!("ch{ch} mismatch at {i}: got {} want {}", plane[i], want_packed[2*i+ch]);
                eprintln!("got[395..415] {:?}", &plane[395..415]);
                eprintln!("want deinterleaved[395..415] {:?}", (0..20).map(|k| want_packed[2*(395+k)+ch]).collect::<Vec<_>>());
                break;
            }
        }
        assert_eq!(&plane[..], &(0..500).map(|i| want_packed[2*i+ch]).collect::<Vec<_>>()[..]);
    }
    let _ = AV_CODEC_ID_8SVX_EXP;
}

#[test]
fn eightsvx_bad_channels() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_8SVX_FIB);
    par.ch_layout.nb_channels = 3;
    let mut d = EightSvxDecoder::new();
    assert!(d.open(&par).is_err());
}

struct LeWriter {
    bits: Vec<bool>,
}

impl LeWriter {
    fn new() -> Self {
        LeWriter { bits: Vec::new() }
    }
    fn put(&mut self, v: u32, n: usize) {
        for i in 0..n {
            self.bits.push((v >> i) & 1 == 1);
        }
    }
    fn bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; (self.bits.len() + 7) / 8];
        for (i, &b) in self.bits.iter().enumerate() {
            if b {
                out[i / 8] |= 1 << (i % 8);
            }
        }
        out
    }
}

fn acm_params(level: u16, rows: u16, max_samples_per_ch: u32) -> AVCodecParameters {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_INTERPLAY_ACM);
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    par.sample_rate = 8000;
    par.extradata = vec![0u8; 14];
    par.extradata[4..8].copy_from_slice(&max_samples_per_ch.to_le_bytes());
    par.extradata[12..14].copy_from_slice(&(((rows as u16) << 4) | (level & 0xF)).to_le_bytes());
    par
}

#[test]
fn interplayacm_zero_block() {
    // level=2 (cols=4), rows=8 -> block_len=32. One block: pwr=0, val=0, then
    // per column: ind=0 (zero filler, 5 bits).
    let mut w = LeWriter::new();
    w.put(0, 4); // pwr
    w.put(0, 16); // val
    for _ in 0..4 {
        w.put(0, 5); // ind 0 = zero
    }
    let mut pkt = w.bytes();
    pkt.resize(32, 0);
    let mut d = InterplayAcmDecoder::new();
    d.open(&acm_params(2, 8, 0)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 32);
    assert!(f.plane(0).iter().all(|&b| b == 0));
}

#[test]
fn interplayacm_linear_block() {
    // level=1 (cols=2), rows=4 -> block_len=8. pwr=1 (count=2), val=1000.
    // col0: ind=3 (linear 3 bits, middle=4); col1: ind=0 (zero)
    let mut w = LeWriter::new();
    w.put(1, 4);
    w.put(1000, 16);
    w.put(3, 5);
    for v in [0u32, 1, 2, 7] {
        w.put(v, 3); // values -4,-3,-2,+3 -> midbuf idx
    }
    w.put(0, 5);
    let mut pkt = w.bytes();
    pkt.resize(8, 0);
    let mut d = InterplayAcmDecoder::new();
    d.open(&acm_params(1, 4, 0)).unwrap();
    d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = d.receive_frame().unwrap();
    assert_eq!(f.nb_samples, 8);
    // block[pos] with pos = (r<<1)+c; col0 rows -> pos 0,2,4,6 = midbuf[-4,-3,-2,3]
    // midbuf: i<count: idx0=0, idx1=1000... wait pwr=1 count=2: midbuf[0]=0, midbuf[1]=1000;
    // negative: midbuf[-1]=-1000, midbuf[-2]=-2000. idx -4/-3 out of the filled range (zero-filled? no:
    // midbuf is a fresh vec of zeros in our impl but C calloc too) -> 0.
    // Output = block[pos] >> level(1).
    let s: Vec<i16> = f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
    // Expected from independent Python model of interplayacm.c (fill + juggle):
    assert_eq!(s, vec![0, 0, 0, 0, -1000, -2000, -1000, 0]);
}

#[test]
fn interplayacm_bad_extradata() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_INTERPLAY_ACM);
    par.extradata = vec![0; 8];
    let mut d = InterplayAcmDecoder::new();
    assert!(d.open(&par).is_err());
}
