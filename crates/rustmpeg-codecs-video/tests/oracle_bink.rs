//! Bink synthetic test: version-k fill planes (1 flag bit + fill byte
//! per plane, MSB-first bitstream), no alpha.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_BINKVIDEO;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder as _;
use rustmpeg_codecs_video::bink::BinkDecoder;
use rustmpeg_util::AVPacket;

#[test]
fn bink_vk_fill_planes() {
    // bitstream (BE): plane0 (Y): bit1=1, fill=0x11; align32; plane1: 1, 0x22; align32; plane2: 1, 0x33
    // After each plane decode_plane aligns to 32-bit boundary.
    let mut bits: Vec<u8> = Vec::new();
    let mut put = |v: u32, n: u32, bits: &mut Vec<u8>| {
        for i in (0..n).rev() {
            bits.push(((v >> i) & 1) as u8);
        }
    };
    put(0, 32, &mut bits); // version>=i pre-plane skip
    for &fill in &[0x11u32, 0x22, 0x33] {
        put(1, 1, &mut bits);
        put(fill, 8, &mut bits);
        while bits.len() % 32 != 0 {
            bits.push(0);
        }
    }
    let mut pkt: Vec<u8> = Vec::new();
    for i in (0..bits.len()).step_by(8) {
        let mut b = 0u8;
        for k in 0..8 {
            b = (b << 1) | bits[i + k];
        }
        pkt.push(b);
    }
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_BINKVIDEO);
    par.width = 16;
    par.height = 16;
    par.codec_tag = u32::from_le_bytes(*b"BIKk"); // version 'k' in top byte: tag>>24 == 'k'
    par.extradata = vec![0u8; 4]; // flags: no alpha
    let mut dec = BinkDecoder::new();
    dec.open(&par).unwrap();
    dec.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
    let f = dec.receive_frame().unwrap();
    assert_eq!(f.format, 0);
    assert!(f.plane(0).iter().all(|&v| v == 0x11), "Y not filled: {:?}", &f.plane(0)[..8]);
    assert!(f.plane(1).iter().all(|&v| v == 0x33), "U: {:?}", &f.plane(1)[..8]);
    assert!(f.plane(2).iter().all(|&v| v == 0x22), "V: {:?}", &f.plane(2)[..8]);
}

#[test]
fn bink_missing_extradata() {
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_BINKVIDEO);
    par.width = 16;
    par.height = 16;
    par.codec_tag = u32::from_le_bytes(*b"BIKk");
    par.extradata = vec![0u8; 2];
    let mut dec = BinkDecoder::new();
    assert!(dec.open(&par).is_err());
}
