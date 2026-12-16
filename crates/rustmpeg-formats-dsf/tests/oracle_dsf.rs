//! Oracle differential for the DSF demuxer (`libavformat/dsfdec.c`).
//!
//! Each fixture is a genuine DSF file (DSD chunk / fmt chunk / data chunk)
//! carrying real DSD bitstreams.  The `.txt` sidecar is the ffprobe 9.1
//! oracle for the stream fields and for every packet's
//! `size/pts/duration/pos`; the `.pkts` sidecar holds the exact packet
//! payloads extracted from ffprobe's `-show_data` hexdump, concatenated in
//! packet order.  Fields that ffprobe reports from the decoder rather than
//! from `AVCodecParameters` (`sample_fmt`, `bits_per_sample`) are not in the
//! sidecar: `dsfdec.c` sets `format = AV_SAMPLE_FMT_DSD` and leaves the
//! bit-depth fields at 0, which the test asserts directly.
//!
//! Fixtures: FATE has no `.dsf` sample (only a SACD ISO this ffmpeg build
//! cannot demux), so `2L-110.dsf` is a real DSF recording from the
//! music-metadata test suite (2L, 5644 kHz LSB-first stereo, with an ID3v2
//! tag holding cover art).  Its attached-picture stream is not ported
//! (this port has no ID3v2 module), so only the audio stream's packets are
//! asserted for it; the ID3 tag itself is still located and skipped by
//! `read_id3`.  The remaining fixtures are spec-conformant DSF containers
//! carrying real 1-bit sigma-delta streams rendered from a sine and
//! validated by ffprobe: `dsf_id3.dsf` carries a trailing (empty) ID3v2 tag
//! and a zero-padded final block, exercising both `read_id3` and the
//! `data_size > audio_size` last-packet path; `dsf_5ch1.dsf` exercises the
//! multi-channel layout table; `dsf_mono_lsb.dsf` is LSB-first mono at
//! 5.6 MHz.

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DSD_LSBF_PLANAR, AV_CODEC_ID_DSD_MSBF_PLANAR};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat as _};
use rustmpeg_formats_dsf::{probe_bytes, DsfDemuxer};
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE, AVRational};

struct Fixture {
    name: &'static str,
    dsf: &'static [u8],
    txt: &'static str,
    pkts: &'static [u8],
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "dsf_stereo_msb",
        dsf: include_bytes!("data/dsf_stereo_msb.dsf"),
        txt: include_str!("data/dsf_stereo_msb.txt"),
        pkts: include_bytes!("data/dsf_stereo_msb.pkts"),
    },
    Fixture {
        name: "dsf_mono_lsb",
        dsf: include_bytes!("data/dsf_mono_lsb.dsf"),
        txt: include_str!("data/dsf_mono_lsb.txt"),
        pkts: include_bytes!("data/dsf_mono_lsb.pkts"),
    },
    Fixture {
        name: "dsf_id3",
        dsf: include_bytes!("data/dsf_id3.dsf"),
        txt: include_str!("data/dsf_id3.txt"),
        pkts: include_bytes!("data/dsf_id3.pkts"),
    },
    Fixture {
        name: "dsf_5ch1",
        dsf: include_bytes!("data/dsf_5ch1.dsf"),
        txt: include_str!("data/dsf_5ch1.txt"),
        pkts: include_bytes!("data/dsf_5ch1.pkts"),
    },
    Fixture {
        name: "real_2L110",
        dsf: include_bytes!("data/2L-110.dsf"),
        txt: include_str!("data/real_2L110.txt"),
        pkts: include_bytes!("data/real_2L110.pkts"),
    },
];

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let pat = format!(" {key}=");
    let start = line
        .find(&pat)
        .unwrap_or_else(|| panic!("missing {key} in {line:?}"))
        + pat.len();
    let rest = &line[start..];
    let end = rest.find(' ').unwrap_or(rest.len());
    &rest[..end]
}

fn num<T: std::str::FromStr>(line: &str, key: &str) -> T {
    field(line, key)
        .parse()
        .unwrap_or_else(|_| panic!("bad {key} in {line:?}"))
}

fn check(f: &Fixture) {
    let mut lines = f.txt.lines();
    let stream = lines.next().unwrap();
    let packets: Vec<&str> = lines.collect();

    assert_eq!(probe_bytes(f.dsf), 100, "{}: probe", f.name);

    let mut demux = DsfDemuxer::new();
    let mut ctx = AVFormatContext::new("t.dsf");
    let mut io = MemoryIo::from_slice(f.dsf);
    demux.read_header(&mut ctx, &mut io).unwrap();
    assert_eq!(ctx.format_name, "dsf");
    let st = &ctx.streams[0];
    let codec_id: i32 = num(stream, "codec_id");
    let mask: u64 = num(stream, "mask");
    assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_AUDIO, "{}", f.name);
    assert_eq!(st.codecpar.codec_id, codec_id, "{}", f.name);
    assert_eq!(st.codecpar.sample_rate, num::<i32>(stream, "sample_rate"), "{}", f.name);
    assert_eq!(st.codecpar.ch_layout.nb_channels, num::<i32>(stream, "channels"), "{}", f.name);
    assert_eq!(st.codecpar.ch_layout.mask, mask, "{}", f.name);
    assert_eq!(st.codecpar.block_align, num::<i32>(stream, "block_align"), "{}", f.name);
    assert_eq!(st.codecpar.bit_rate, num::<i64>(stream, "bit_rate"), "{}", f.name);
    let (tb_num, tb_den) = field(stream, "time_base").split_once('/').unwrap();
    assert_eq!(
        st.time_base,
        AVRational::new(tb_num.parse().unwrap(), tb_den.parse().unwrap()),
        "{}",
        f.name
    );
    // dsfdec.c contract: format is the DSD sample format and the demuxer
    // does not set a duration or a bit depth (ffprobe's values for those
    // come from the decoder).
    assert_eq!(st.codecpar.format, rustmpeg_util::AV_SAMPLE_FMT_DSD, "{}", f.name);
    assert_eq!(st.codecpar.bits_per_coded_sample, 0, "{}", f.name);
    assert_eq!(st.duration, AV_NOPTS_VALUE, "{}", f.name);
    assert_eq!(mask.count_ones() as i32, st.codecpar.ch_layout.nb_channels, "{}", f.name);
    match st.codecpar.codec_id {
        AV_CODEC_ID_DSD_LSBF_PLANAR | AV_CODEC_ID_DSD_MSBF_PLANAR => {}
        other => panic!("{}: unexpected codec {other}", f.name),
    }
    let stream_tb = st.time_base;

    let mut idx = 0usize;
    let mut off = 0usize;
    loop {
        match demux.read_packet(&mut ctx, &mut io) {
            Ok(p) => {
                let line = packets
                    .get(idx)
                    .unwrap_or_else(|| panic!("{}: extra packet {idx}", f.name));
                let size: usize = num(line, "size");
                assert_eq!(p.size(), size, "{} pkt {idx} size", f.name);
                assert_eq!(p.pts, num::<i64>(line, "pts"), "{} pkt {idx} pts", f.name);
                assert_eq!(p.dts, p.pts, "{} pkt {idx} dts", f.name);
                assert_eq!(p.duration, num::<i64>(line, "duration"), "{} pkt {idx} duration", f.name);
                assert_eq!(p.pos, num::<i64>(line, "pos"), "{} pkt {idx} pos", f.name);
                assert_eq!(p.stream_index, 0);
                assert_eq!(p.time_base, stream_tb);
                assert_eq!(
                    p.data(),
                    &f.pkts[off..off + size],
                    "{} pkt {idx} payload",
                    f.name
                );
                off += size;
                idx += 1;
            }
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => panic!("{}: demux error {e}", f.name),
        }
    }
    assert_eq!(idx, packets.len(), "{}: packet count", f.name);
    assert_eq!(off, f.pkts.len(), "{}: packet bytes", f.name);
}

#[test]
fn dsf_oracle_stereo_msb() {
    check(&FIXTURES[0]);
}

#[test]
fn dsf_oracle_mono_lsb() {
    check(&FIXTURES[1]);
}

#[test]
fn dsf_oracle_id3_last_packet() {
    check(&FIXTURES[2]);
}

#[test]
fn dsf_oracle_5ch1() {
    check(&FIXTURES[3]);
}

#[test]
fn dsf_oracle_real_2l110() {
    check(&FIXTURES[4]);
}

#[test]
fn dsf_header_validation() {
    use rustmpeg_util::AVERROR_INVALIDDATA;
    let base = FIXTURES[0].dsf;
    let run = |data: &[u8]| -> Result<(), i32> {
        let mut d = DsfDemuxer::new();
        let mut ctx = AVFormatContext::new("t.dsf");
        let mut io = MemoryIo::from_slice(data);
        d.read_header(&mut ctx, &mut io)
    };
    assert!(run(base).is_ok());
    // DSD chunk size must be 28.
    let mut bad = base.to_vec();
    bad[4..12].copy_from_slice(&29u64.to_le_bytes());
    assert_eq!(run(&bad), Err(AVERROR_INVALIDDATA));
    // fmt version must be 1.
    let mut bad = base.to_vec();
    bad[40..44].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(run(&bad), Err(AVERROR_INVALIDDATA));
    // format id must be 0.
    let mut bad = base.to_vec();
    bad[44..48].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(run(&bad), Err(AVERROR_INVALIDDATA));
    // channel count must match the channel-type layout (stereo here).
    let mut bad = base.to_vec();
    bad[52..56].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(run(&bad), Err(-22));
    // bit order: only 1 (LSB) and 8 (MSB) are known.
    let mut bad = base.to_vec();
    bad[60..64].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(run(&bad), Err(AVERROR_INVALIDDATA));
    // block size must be positive.
    let mut bad = base.to_vec();
    bad[72..76].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(run(&bad), Err(AVERROR_INVALIDDATA));
    // data chunk magic.
    let mut bad = base.to_vec();
    bad[80..84].copy_from_slice(b"DATA");
    assert_eq!(run(&bad), Err(AVERROR_INVALIDDATA));
    // truncated before the ID3 pointer.
    assert_eq!(run(&base[..20]), Err(AVERROR_INVALIDDATA));
}

#[test]
fn dsf_probe_rejects_non_dsf() {
    assert_eq!(probe_bytes(b"not a dsf file at all"), 0);
    assert_eq!(probe_bytes(b"DSD "), 0);
    let mut wrong_size = vec![0u8; 12];
    wrong_size[0..4].copy_from_slice(b"DSD ");
    wrong_size[4..12].copy_from_slice(&29u64.to_le_bytes());
    assert_eq!(probe_bytes(&wrong_size), 0);
    // The oracle fixture must not accidentally probe as something else.
    assert_eq!(probe_bytes(&FIXTURES[0].dsf[..12]), 100);
}
