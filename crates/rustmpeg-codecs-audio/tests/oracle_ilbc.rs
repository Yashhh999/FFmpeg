//! iLBC oracle test: 20ms mode (38B packets, 160 samples) sine tone
//! encoded by libilbc vs oracle native decode (f32le). iLBC is lossy;
//! judged by RMS/correlation after best-fit alignment (see summary).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ILBC;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::ilbcdec::IlbcDecoder;
use rustmpeg_util::AVPacket;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[test]
fn ilbc_oracle_tone() {
    let ref_b = hex_bytes(include_str!("ilbc_ref.hex").trim());
    let want: Vec<f32> = ref_b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut par = AVCodecParameters::new(1, AV_CODEC_ID_ILBC);
    par.sample_rate = 8000;
    par.ch_layout.nb_channels = 1;
    par.ch_layout.mask = 0x4;
    par.block_align = 38;
    let mut d = IlbcDecoder::new();
    d.open(&par).unwrap();
    let mut got: Vec<f32> = Vec::new();
    for line in include_str!("ilbc_pkts.hex").lines() {
        let pkt = hex_bytes(line.trim());
        d.send_packet(Some(&AVPacket::new(&pkt))).unwrap();
        let f = d.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 160);
        got.extend(f.plane(0).chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0));
    }
    eprintln!("ilbc got {} want {}", got.len(), want.len());
    let n = got.len().min(want.len());
    // best lag
    let mut best = (f32::MAX, 0i32);
    for lag in -320i32..=320 {
        let (mut se, mut wse, mut cnt) = (0f32, 0f32, 0usize);
        for i in 0..n {
            let j = i as i32 - lag;
            if j < 0 || j >= n as i32 { continue; }
            let diff = got[i] - want[j as usize];
            se += diff * diff; wse += want[j as usize] * want[j as usize]; cnt += 1;
        }
        if cnt > 1000 {
            let r = se / wse.max(1e-12);
            if r < best.0 { best = (r, lag); }
        }
    }
    let lag = best.1;
    let (mut se, mut wse, mut maxerr, cnt) = (0f64, 0f64, 0f32, 0usize);
    for i in 0..n {
        let j = i as i32 - lag;
        if j < 0 || j >= n as i32 { continue; }
        let diff = (got[i] - want[j as usize]) as f64;
        se += diff * diff; wse += (want[j as usize] as f64).powi(2);
        maxerr = maxerr.max(diff.abs() as f32);
        let _ = cnt;
    }
    let rel = (se / wse.max(1e-30)).sqrt();
    eprintln!("ilbc lag={lag} rel_rms={rel:.5} maxerr={maxerr}");
    for (label, a, b) in [("got", &got[0..160], &got[0..160]), ("want", &want[0..160], &want[0..160])] {
        let _ = (label, a, b);
        eprintln!("{}[:16]={:?}", label, &a[..16.min(a.len())]);
    }
    for b in 0..50 {
        let g = &got[b*160..(b+1)*160];
        let w = &want[b*160..(b+1)*160];
        let gr = (g.iter().map(|x| x*x).sum::<f32>()/160.0).sqrt();
        let wr = (w.iter().map(|x| x*x).sum::<f32>()/160.0).sqrt();
        if b < 6 || b > 47 { eprintln!("blk {b} got_rms {gr:.4} want_rms {wr:.4} got0 {:?}", &g[..3]); }
    }
    assert!(rel < 0.02, "rel rms too high {rel} lag {lag}");
    assert!(maxerr < 0.02, "maxerr too high {maxerr}");
}
