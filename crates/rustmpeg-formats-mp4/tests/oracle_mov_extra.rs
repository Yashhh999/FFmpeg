//! Oracle tests for the `mov_chan.c`, `isom.c` and `mov_esds.c` ports
//! (FFmpeg release/9.1) against the system FFmpeg 9.1.
//!
//! Fixtures under `tests/mov_chan`, `tests/isom` and `tests/mov_esds` were
//! produced by the system `ffmpeg`/`ffprobe` 9.1 (gyan.dev build); each
//! `<fixture>.expected` file holds the `ffprobe` fields the test compares
//! against (or, for the `chan` writer, the byte-identical payload taken from
//! a CAF `chan` chunk produced by `ffmpeg -c:a pcm_s16le out.caf`).

use std::collections::HashMap;
use std::path::PathBuf;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AAC, AV_CODEC_ID_MP3, AV_CODEC_ID_MPEG4, AV_CODEC_ID_PCM_S16LE,
};
use rustmpeg_codec_core::codec_par::{AVCodecParameters, ChannelLayout};
use rustmpeg_format_core::aviobuf::AVIOContext;
use rustmpeg_formats_mp4::isom::{
    ff_mov_iso639_to_lang, ff_mov_lang_to_iso639, ff_mov_write_chan, ff_mp4_read_descr,
    ff_mp4_read_descr_len, MP4DecSpecificDescrTag, MP4ESDescrTag,
};
use rustmpeg_formats_mp4::mov_chan::{
    ff_mov_get_channel_config_from_layout, ff_mov_get_channel_layout_tag,
    ff_mov_get_channel_positions_from_layout, ff_mov_read_chan, ff_mov_read_chnl,
    MOV_CH_LAYOUT_UNKNOWN,
};
use rustmpeg_formats_mp4::mov_esds::ff_mov_read_esds;
use rustmpeg_util::frame::{AVChannelLayout, AV_CHANNEL_ORDER_UNSPEC};

// ---------------------------------------------------------------------------
// fixture access
// ---------------------------------------------------------------------------

fn fixture(module: &str, name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(module)
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("missing fixture {}: {e}", path.display()))
}

fn expected(module: &str, name: &str) -> HashMap<String, String> {
    let text = String::from_utf8(fixture(module, name)).expect("utf8 expectation");
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let (k, v) = l.split_once('=').expect("key=value");
            (k.to_string(), v.to_string())
        })
        .collect()
}

fn expect<'a>(map: &'a HashMap<String, String>, key: &str) -> &'a str {
    map.get(key)
        .unwrap_or_else(|| panic!("expectation misses {key}"))
        .as_str()
}

fn avio(bytes: &[u8]) -> AVIOContext {
    AVIOContext::ffio_init_read_context(bytes.to_vec(), bytes.len() as i32)
}

/// Find an ISO-BMFF box by fourcc in a flat scan (works for boxes nested in
/// sample entries, which is where `chan`/`chnl`/`esds` live).
fn find_box(data: &[u8], fourcc: &[u8; 4]) -> (usize, usize) {
    let mut p = 4usize;
    while p + 4 <= data.len() {
        if &data[p..p + 4] == fourcc {
            let size = u32::from_be_bytes(data[p - 4..p].try_into().unwrap()) as usize;
            if size >= 8 && p - 4 + size <= data.len() {
                return (p + 4, size - 8);
            }
        }
        p += 1;
    }
    panic!("box {} not found", String::from_utf8_lossy(fourcc));
}

fn be32(d: &[u8], p: usize) -> u32 {
    u32::from_be_bytes(d[p..p + 4].try_into().unwrap())
}

fn be16(d: &[u8], p: usize) -> u16 {
    u16::from_be_bytes(d[p..p + 2].try_into().unwrap())
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------
// mov_chan.c
// ---------------------------------------------------------------------------

/// Read a `chan` box from a real MOV file, compare the described layout with
/// ffprobe, then re-derive the box contents with `ff_mov_get_channel_layout_tag`.
#[test]
fn mov_chan_read_and_write_tag() {
    for (file, codec_id) in [
        ("pcm71.mov", AV_CODEC_ID_PCM_S16LE),
        ("pcm51s.mov", AV_CODEC_ID_PCM_S16LE),
        ("desc512.mov", AV_CODEC_ID_PCM_S16LE),
        ("desc723.mov", AV_CODEC_ID_PCM_S16LE),
    ] {
        let data = fixture("mov_chan", file);
        let exp = expected("mov_chan", &format!("{file}.expected"));
        let (payload_start, payload_size) = find_box(&data, b"chan");
        let payload = &data[payload_start..payload_start + payload_size];

        // mov_read_chan: skip version+flags, then ff_mov_read_chan(size - 4).
        let version_flags = be32(payload, 0);
        assert_eq!(version_flags, 0, "{file}: version+flags");
        let file_tag = be32(payload, 4);
        let file_bitmap = be32(payload, 8);
        let file_num_desc = be32(payload, 12);

        let mut ch_layout = AVChannelLayout {
            order: AV_CHANNEL_ORDER_UNSPEC,
            nb_channels: expect(&exp, "channels").parse().unwrap(),
            ..Default::default()
        };
        let mut pb = avio(&payload[4..]);
        let ret = ff_mov_read_chan(&mut pb, &mut ch_layout, (payload_size - 4) as i64, false);
        assert_eq!(ret, 0, "{file}: ff_mov_read_chan");
        assert_eq!(
            ch_layout.describe(),
            expect(&exp, "channel_layout"),
            "{file}: described layout"
        );

        // Re-derive the tag/bitmap/descriptions the muxer wrote.
        let mut layout = 0u32;
        let mut bitmap = 0u32;
        let mut desc = None;
        let ret = ff_mov_get_channel_layout_tag(
            codec_id,
            &ch_layout,
            &mut layout,
            &mut bitmap,
            &mut desc,
        );
        assert_eq!(ret, 0, "{file}: ff_mov_get_channel_layout_tag");
        assert_eq!(layout, file_tag, "{file}: layout tag");
        assert_eq!(bitmap, file_bitmap, "{file}: bitmap");
        if file_tag == 0 {
            let file_desc: Vec<u32> = (0..file_num_desc as usize)
                .map(|i| be32(payload, 16 + i * 20))
                .collect();
            assert_eq!(
                desc.as_deref(),
                Some(file_desc.as_slice()),
                "{file}: labels"
            );
        }
        assert_ne!(layout, MOV_CH_LAYOUT_UNKNOWN, "{file}: unknown tag");

        // Byte-identical `chan` payload (version/flags + tag + bitmap +
        // descriptions; movenc zeroes the flags/coordinates).
        let mut rebuilt = Vec::new();
        rebuilt.extend_from_slice(&0u32.to_be_bytes());
        rebuilt.extend_from_slice(&layout.to_be_bytes());
        rebuilt.extend_from_slice(&bitmap.to_be_bytes());
        if layout == 0 {
            let desc = desc.as_deref().unwrap();
            rebuilt.extend_from_slice(&(desc.len() as u32).to_be_bytes());
            for label in desc {
                rebuilt.extend_from_slice(&label.to_be_bytes());
                rebuilt.extend_from_slice(&[0u8; 16]);
            }
        } else {
            rebuilt.extend_from_slice(&0u32.to_be_bytes());
        }
        assert_eq!(rebuilt, payload, "{file}: chan payload");
    }
}

/// `chnl` (ISO/IEC 23001-8): explicit speaker positions and a predefined
/// channel configuration, both directions.
#[test]
fn mov_chan_chnl() {
    // Explicit positions: chnl payload = version/flags(4) stream(1) layout(1)
    // then one position byte per channel.
    let data = fixture("mov_chan", "ipcm51.mp4");
    let exp = expected("mov_chan", "ipcm51.mp4.expected");
    let (start, size) = find_box(&data, b"chnl");
    let payload = &data[start..start + size];
    assert_eq!(be32(payload, 0), 0, "chnl version+flags");
    assert_eq!(payload[4], 1, "stream_structure");
    assert_eq!(payload[5], 0, "layout");

    let mut ch_layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: expect(&exp, "channels").parse().unwrap(),
        ..Default::default()
    };
    let mut pb = avio(&payload[4..]);
    assert_eq!(ff_mov_read_chnl(&mut pb, &mut ch_layout, 0), 0);
    assert_eq!(ch_layout.describe(), expect(&exp, "channel_layout"));

    // ff_mov_get_channel_positions_from_layout must reproduce the box bytes.
    let mut positions = [0u8; 32];
    let nb = ch_layout.nb_channels;
    assert_eq!(
        ff_mov_get_channel_positions_from_layout(&ch_layout, &mut positions, nb),
        0
    );
    assert_eq!(&positions[..nb as usize], &payload[6..6 + nb as usize]);

    // No predefined ISO configuration for this layout.
    let mut config = -1;
    assert_eq!(
        ff_mov_get_channel_config_from_layout(&ch_layout, &mut config),
        0
    );
    assert_eq!(config, 0);

    // Predefined configuration (stereo = 2): chnl payload = version/flags(4)
    // stream(1) layout(1) omitted_bitmap(8).
    let data = fixture("mov_chan", "ipcm_st.mp4");
    let exp = expected("mov_chan", "ipcm_st.mp4.expected");
    let (start, size) = find_box(&data, b"chnl");
    let payload = &data[start..start + size];
    let file_config = payload[5];
    assert_ne!(file_config, 0, "stereo uses a predefined config");

    let mut ch_layout = AVChannelLayout {
        order: AV_CHANNEL_ORDER_UNSPEC,
        nb_channels: expect(&exp, "channels").parse().unwrap(),
        ..Default::default()
    };
    let mut pb = avio(&payload[4..]);
    assert_eq!(ff_mov_read_chnl(&mut pb, &mut ch_layout, 0), 0);
    assert_eq!(ch_layout.describe(), expect(&exp, "channel_layout"));

    let mut config = -1;
    assert_eq!(
        ff_mov_get_channel_config_from_layout(&ch_layout, &mut config),
        0
    );
    assert_eq!(config as u8, file_config);
}

// ---------------------------------------------------------------------------
// isom.c
// ---------------------------------------------------------------------------

/// mdhd language round trip against a real file (`-metadata language=fra`).
#[test]
fn isom_language_roundtrip() {
    let data = fixture("isom", "lang_fra.m4a");
    let exp = expected("isom", "lang_fra.expected");

    let (start, _size) = find_box(&data, b"mdhd");
    let payload = &data[start..];
    // version/flags(4) creation(4) modification(4) timescale(4) duration(4)
    let code = be16(payload, 20) as u32;
    let want_code =
        u32::from_str_radix(expect(&exp, "mdhd_language").trim_start_matches("0x"), 16).unwrap();
    assert_eq!(code, want_code, "mdhd language code");

    let mut to = [0u8; 4];
    assert_eq!(ff_mov_lang_to_iso639(code, &mut to), 1);
    assert_eq!(&to, b"fra\0");
    assert_eq!(&to[..3], expect(&exp, "language").as_bytes());

    // MP4-style 5-bit ASCII (the file's code) and the legacy QuickTime table.
    assert_eq!(ff_mov_iso639_to_lang(b"fra\0", 1), code as i32);
    assert_eq!(ff_mov_iso639_to_lang(b"fra\0", 0), 1);

    // Legacy table KATs: index 0 = English, empty entry 34, out of range.
    let mut to = [0u8; 4];
    assert_eq!(ff_mov_lang_to_iso639(0, &mut to), 1);
    assert_eq!(&to[..3], b"eng");
    assert_eq!(ff_mov_lang_to_iso639(34, &mut to), 0);
    assert_eq!(ff_mov_lang_to_iso639(0x7fff, &mut to), 0);
    assert_eq!(ff_mov_lang_to_iso639(139, &mut to), 0);
    // Every non-empty legacy entry maps back to an entry with the same name
    // (the table has duplicates -- e.g. 19/33 both "chi" -- and the C lookup
    // returns the first match).
    for i in 0..139u32 {
        let mut to = [0u8; 4];
        if ff_mov_lang_to_iso639(i, &mut to) == 1 {
            let j = ff_mov_iso639_to_lang(&to, 0);
            assert!(j >= 0, "code {i}");
            let mut back = [0u8; 4];
            assert_eq!(ff_mov_lang_to_iso639(j as u32, &mut back), 1, "code {i}");
            assert_eq!(&back, &to, "code {i}");
        }
    }
}

/// `ff_mov_write_chan` byte-identical with the CAF muxer's `chan` chunk.
#[test]
fn isom_write_chan_byte_identical() {
    let exp = expected("isom", "chan_write.expected");
    for name in ["5.1", "7.1", "5.1.2"] {
        let layout = AVChannelLayout::from_string(name).unwrap();
        let mut pb: AVIOContext = AVIOContext::ffio_init_write_context(vec![0; 64], 64);
        ff_mov_write_chan(&mut pb, layout.mask as i64);
        let written = &pb.buffer[..pb.buf_ptr];
        assert_eq!(hex(written), expect(&exp, name), "{name}");
    }
}

// ---------------------------------------------------------------------------
// mov_esds.c (+ isom.c descriptor readers)
// ---------------------------------------------------------------------------

#[test]
fn mov_esds_parse() {
    // A real AAC-in-M4A esds: the first descriptor is an ES descriptor.
    let data = fixture("mov_esds", "a51.m4a");
    let (start, size) = find_box(&data, b"esds");
    let payload = &data[start..start + size];
    let mut pb = avio(payload);
    assert_eq!(pb.avio_rb32(), 0, "version+flags");
    let mut tag = 0;
    let len = ff_mp4_read_descr(&mut pb, &mut tag);
    assert_eq!(tag, MP4ESDescrTag);
    assert_eq!(len, 0x25, "ES descriptor length");

    let exp = expected("mov_esds", "a51.m4a.expected");
    let mut st = AVCodecParameters {
        // stsd says stereo; the AudioSpecificConfig says 6 channels.
        ch_layout: ChannelLayout {
            mask: 0,
            nb_channels: 2,
        },
        ..Default::default()
    };
    let mut pb = avio(payload);
    assert_eq!(ff_mov_read_esds(&mut pb, &mut st), 0);
    assert_eq!(st.codec_id, AV_CODEC_ID_AAC);
    assert_eq!(
        st.sample_rate,
        expect(&exp, "sample_rate").parse::<i32>().unwrap()
    );
    assert_eq!(
        st.ch_layout.nb_channels,
        expect(&exp, "channels").parse::<i32>().unwrap()
    );
    assert_eq!(
        st.frame_size,
        expect(&exp, "frame_size").parse::<i32>().unwrap()
    );
    assert_eq!(
        st.extradata.len(),
        expect(&exp, "extradata_size").parse::<usize>().unwrap()
    );
    assert_eq!(hex(&st.extradata), "11b056e500");

    // MP3 in MP4 (object type 0x6b): no DecSpecificInfo, codecpar is kept.
    let data = fixture("mov_esds", "mp3.mp4");
    let (start, size) = find_box(&data, b"esds");
    let payload = &data[start..start + size];
    let exp = expected("mov_esds", "mp3.mp4.expected");
    let mut st = AVCodecParameters {
        sample_rate: 44100,
        ch_layout: ChannelLayout {
            mask: 0x4,
            nb_channels: 1,
        },
        ..Default::default()
    };
    let mut pb = avio(payload);
    assert_eq!(ff_mov_read_esds(&mut pb, &mut st), 0);
    assert_eq!(st.codec_id, AV_CODEC_ID_MP3);
    assert_eq!(
        st.sample_rate,
        expect(&exp, "sample_rate").parse::<i32>().unwrap()
    );
    assert_eq!(st.ch_layout.nb_channels, 1);
    assert_eq!(
        st.extradata.len(),
        expect(&exp, "extradata_size").parse::<usize>().unwrap()
    );

    // MPEG-4 video: DecoderConfigDescriptor with a 47-byte VOL extradata.
    let data = fixture("mov_esds", "m4v.mp4");
    let (start, size) = find_box(&data, b"esds");
    let payload = &data[start..start + size];
    let exp = expected("mov_esds", "m4v.mp4.expected");
    let mut st = AVCodecParameters::default();
    let mut pb = avio(payload);
    assert_eq!(ff_mov_read_esds(&mut pb, &mut st), 0);
    assert_eq!(st.codec_id, AV_CODEC_ID_MPEG4);
    assert_eq!(
        st.extradata.len(),
        expect(&exp, "extradata_size").parse::<usize>().unwrap()
    );
    // MPEG-4 Visual elementary stream: visual object sequence start code.
    assert_eq!(&st.extradata[..4], &[0x00, 0x00, 0x01, 0xB0]);

    // Descriptor length is the 4-byte 7-bit continuation encoding.
    let mut pb = avio(&[0x80, 0x80, 0x80, 0x25]);
    assert_eq!(ff_mp4_read_descr_len(&mut pb), 0x25);
    let mut pb = avio(&[0x05, 0x0a]);
    let mut tag = 0;
    assert_eq!(ff_mp4_read_descr(&mut pb, &mut tag), 10);
    assert_eq!(tag, MP4DecSpecificDescrTag);
}
