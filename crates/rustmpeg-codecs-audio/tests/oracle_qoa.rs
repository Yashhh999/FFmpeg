//! Synthetic-packet test for QOA decoder (no oracle encoder):
//! hand-built QOA frame; expected samples computed by an independent
//! in-test LMS simulation.

use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_audio::qoa::QoaDecoder;
use rustmpeg_util::AVPacket;

const DEQUANT: [[i32; 8]; 16] = [
    [1, -1, 3, -3, 5, -5, 7, -7],
    [5, -5, 18, -18, 32, -32, 49, -49],
    [16, -16, 53, -53, 95, -95, 147, -147],
    [34, -34, 113, -113, 203, -203, 315, -315],
    [63, -63, 210, -210, 378, -378, 588, -588],
    [104, -104, 345, -345, 621, -621, 966, -966],
    [158, -158, 528, -528, 950, -950, 1477, -1477],
    [228, -228, 760, -760, 1368, -1368, 2128, -2128],
    [316, -316, 1053, -1053, 1895, -1895, 2947, -2947],
    [422, -422, 1405, -1405, 2529, -2529, 3934, -3934],
    [548, -548, 1828, -1828, 3290, -3290, 5117, -5117],
    [696, -696, 2320, -2320, 4176, -4176, 6496, -6496],
    [868, -868, 2893, -2893, 5207, -5207, 8099, -8099],
    [1064, -1064, 3548, -3548, 6386, -6386, 9933, -9933],
    [1286, -1286, 4288, -4288, 7718, -7718, 12005, -12005],
    [1536, -1536, 5120, -5120, 9216, -9216, 14336, -14336],
];

#[test]
fn qoa_synthetic_mono() {
    // 1 channel, 44100 Hz, 8 samples, one slice (scalefactor 3)
    let history = [1000i16, -500, 250, 0];
    let weights = [100i16, -200, 300, 400];
    let quants: [u64; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let scalefactor = 3u64;
    let mut pkt: Vec<u8> = Vec::new();
    pkt.push(1); // channels
    pkt.extend_from_slice(&44100u32.to_be_bytes()[1..]); // BE24 sample rate
    pkt.extend_from_slice(&8u16.to_be_bytes()); // nb_samples
    pkt.extend_from_slice(&0u16.to_be_bytes()); // frame_size (patched below)
    for v in history {
        pkt.extend_from_slice(&v.to_be_bytes());
    }
    for v in weights {
        pkt.extend_from_slice(&v.to_be_bytes());
    }
    let mut slice: u64 = scalefactor << 60;
    for (i, &q) in quants.iter().enumerate() {
        slice |= q << (57 - 3 * i);
    }
    pkt.extend_from_slice(&slice.to_be_bytes());
    let fs = pkt.len() as u16;
    pkt[6..8].copy_from_slice(&fs.to_be_bytes());

    // independent expected simulation
    let mut hist: [i32; 4] = history.iter().map(|&v| v as i32).collect::<Vec<_>>().try_into().unwrap();
    let mut wts: [i32; 4] = weights.iter().map(|&v| v as i32).collect::<Vec<_>>().try_into().unwrap();
    let mut expect: Vec<i16> = Vec::new();
    for &q in &quants {
        let mut pred: u32 = 0;
        for i in 0..4 {
            pred = pred.wrapping_add((wts[i] as u32).wrapping_mul(hist[i] as u32));
        }
        let predicted = (pred as i32) >> 13;
        let deq = DEQUANT[scalefactor as usize][q as usize];
        let rec = (predicted + deq).clamp(-32768, 32767);
        expect.push(rec as i16);
        let delta = deq >> 4;
        for i in 0..4 {
            wts[i] += if hist[i] < 0 { -delta } else { delta };
        }
        hist[0] = hist[1];
        hist[1] = hist[2];
        hist[2] = hist[3];
        hist[3] = rec;
    }

    let par = AVCodecParameters::new(AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_QOA);
    let mut dec = QoaDecoder::new();
    dec.open(&par).unwrap();
    let pkt = AVPacket::new(&pkt);
    dec.send_packet(Some(&pkt)).unwrap();
    let frame = dec.receive_frame().unwrap();
    assert_eq!(frame.nb_samples, 8);
    assert_eq!(frame.sample_rate, 44100);
    let plane = frame.plane(0);
    let mut ours: Vec<u8> = Vec::new();
    for v in &expect {
        ours.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(&plane[..16], &ours[..], "qoa synthetic mismatch");
}
