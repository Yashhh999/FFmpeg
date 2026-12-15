//! H.263 oracle test: oracle-encoded testsrc (3 frames, QCIF 176x144,
//! I + 2 P frames with motion compensation) vs oracle decode.
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_H263, AVMEDIA_TYPE_VIDEO};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::h263::H263Decoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn h263_oracle_qcif() {
    let w = 176usize;
    let h = 144usize;
    let fsize = w * h * 3 / 2;

    let want_raw = hex_bytes(include_str!("h263_ref.hex").trim());
    assert_eq!(want_raw.len() % fsize, 0);
    let nframes = want_raw.len() / fsize;
    let pkts: Vec<Vec<u8>> = include_str!("h263_pkts.hex")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| hex_bytes(l.trim()))
        .collect();
    assert_eq!(nframes, 3);
    assert_eq!(pkts.len(), nframes);

    let mut par = AVCodecParameters::new(AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_H263);
    par.width = w as i32;
    par.height = h as i32;
    let mut d = H263Decoder::new();
    d.open(&par).unwrap();

    let mut maxdiff_all = 0i32;
    for (fi, pkt) in pkts.iter().enumerate() {
        d.send_packet(Some(&AVPacket::new(pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!((f.width as usize, f.height as usize), (w, h));
        let want = &want_raw[fi * fsize..(fi + 1) * fsize];
        let mut out = Vec::with_capacity(fsize);
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
            let ls = f.linesize[p] as usize;
            let plane = f.plane(p);
            for y in 0..ph {
                out.extend_from_slice(&plane[y * ls..y * ls + pw]);
            }
        }
        assert_eq!(out.len(), fsize);
        let mut maxdiff = 0i32;
        let mut ndiff = 0usize;
        let mut first_bad = None;
        for i in 0..fsize {
            let dd = (out[i] as i32 - want[i] as i32).abs();
            if dd > maxdiff {
                maxdiff = dd;
            }
            if dd != 0 {
                ndiff += 1;
                if first_bad.is_none() {
                    first_bad = Some((i, out[i], want[i]));
                }
            }
        }
        eprintln!(
            "h263 frame {fi}: maxdiff={maxdiff} ndiff={ndiff} first_bad={first_bad:?}"
        );
        maxdiff_all = maxdiff_all.max(maxdiff);
        assert_eq!(maxdiff, 0, "frame {fi} differs: maxdiff {maxdiff} ndiff {ndiff} first {first_bad:?}");
    }
    eprintln!("h263 all frames: maxdiff={maxdiff_all}");
}
