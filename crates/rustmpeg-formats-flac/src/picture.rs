//! FLAC METADATA_BLOCK_PICTURE parser — port of
//! `libavformat/flac_picture.c` (`ff_flac_parse_picture`), plus the ID3v2
//! tables it consults (`ff_id3v2_mime_tags`, `ff_id3v2_picture_types`).
//!
//! Upstream stores the decoded image in the new stream's `attached_pic`
//! packet. `AVStream` in `rustmpeg-format-core` has no such packet, so the
//! image bytes are put in `codecpar.extradata` (length = picture data
//! length); every other stream field (codec type/id, width/height,
//! `AV_DISPOSITION_ATTACHED_PIC`, `comment`/`title` metadata) mirrors
//! `ff_add_attached_pic` + `ff_flac_parse_picture` exactly.
//!
//! `buf` must hold the `buf_size` picture payload bytes; anything after
//! `buf_size` models the bytes that follow the metadata block in the file
//! (`s->pb` in C), which the truncation workaround may consume. Reads past
//! `buf_size` inside the block return zero, exactly like the
//! `AV_INPUT_BUFFER_PADDING_SIZE` zero padding upstream relies on.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::context::{disposition, AVFormatContext};

/// `AV_EF_CRCCHECK` (libavcodec/defs.h).
pub const AV_EF_CRCCHECK: i32 = 1 << 0;
/// `AV_EF_EXPLODE`.
pub const AV_EF_EXPLODE: i32 = 1 << 3;

/// `FF_COMPLIANCE_NORMAL`.
pub const FF_COMPLIANCE_NORMAL: i32 = 0;

/// `MAX_TRUNC_PICTURE_SIZE` (flac_picture.c).
const MAX_TRUNC_PICTURE_SIZE: u32 = 500 * 1024 * 1024;
/// `AV_INPUT_BUFFER_PADDING_SIZE`.
const AV_INPUT_BUFFER_PADDING_SIZE: u32 = 64;
/// `PNGSIG` (libavcodec/png.h): the parser overrides the mime-derived codec
/// id when the payload starts with this signature.
pub const PNGSIG: [u8; 8] = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

/// `ff_id3v2_picture_types` (id3v2.c), indexed by the picture type.
pub const ID3V2_PICTURE_TYPES: [&str; 21] = [
    "Other",
    "32x32 pixels 'file icon'",
    "Other file icon",
    "Cover (front)",
    "Cover (back)",
    "Leaflet page",
    "Media (e.g. label side of CD)",
    "Lead artist/lead performer/soloist",
    "Artist/performer",
    "Conductor",
    "Band/Orchestra",
    "Composer",
    "Lyricist/text writer",
    "Recording Location",
    "During recording",
    "During performance",
    "Movie/video screen capture",
    "A bright coloured fish",
    "Illustration",
    "Band/artist logotype",
    "Publisher/Studio logotype",
];

/// `ff_id3v2_mime_tags` (id3v2.c). Order matters: the first entry with a
/// given codec id is the mime string the muxer writes.
pub const ID3V2_MIME_TAGS: &[(&str, i32)] = &[
    ("image/gif", AV_CODEC_ID_GIF),
    ("image/jpeg", AV_CODEC_ID_MJPEG),
    ("image/jpg", AV_CODEC_ID_MJPEG),
    ("image/jxl", AV_CODEC_ID_JPEGXL),
    ("image/png", AV_CODEC_ID_PNG),
    ("image/tiff", AV_CODEC_ID_TIFF),
    ("image/bmp", AV_CODEC_ID_BMP),
    ("image/webp", AV_CODEC_ID_WEBP),
    ("JPG", AV_CODEC_ID_MJPEG), /* ID3v2.2 */
    ("PNG", AV_CODEC_ID_PNG),   /* ID3v2.2 */
];

/// Options carried by `AVFormatContext` in C but absent from the Rust core
/// context. Defaults are the libavformat option defaults
/// (`error_recognition = AV_EF_CRCCHECK`, `strict_std_compliance = NORMAL`).
#[derive(Debug, Clone, Copy)]
pub struct PictureParseOptions {
    pub error_recognition: i32,
    pub truncate_workaround: bool,
    pub strict_std_compliance: i32,
}

impl Default for PictureParseOptions {
    fn default() -> Self {
        Self {
            error_recognition: AV_EF_CRCCHECK,
            truncate_workaround: false,
            strict_std_compliance: FF_COMPLIANCE_NORMAL,
        }
    }
}

/// Parsed METADATA_BLOCK_PICTURE payload. `width`/`height` are C `int`
/// (the on-disk values are u32 and convert two's-complement); `depth` and
/// `colors` are read but, like upstream, not stored in the stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlacPicture {
    /// Picture type after the `>= 21` fallback to 0.
    pub pic_type: u32,
    /// NUL-terminated `char mimetype[64]` content, without the NUL.
    pub mime: Vec<u8>,
    /// `AVCodecID` resolved from the mime table (PNG signature overrides).
    pub codec_id: i32,
    /// Description bytes (empty when the length was 0).
    pub description: Vec<u8>,
    pub width: i32,
    pub height: i32,
    /// Bits per pixel field of the block (not copied to the stream).
    pub depth: u32,
    /// Number of colours field of the block (not copied to the stream).
    pub colors: u32,
    /// Picture data (attached-pic packet payload upstream).
    pub data: Vec<u8>,
}

/// `GetByteContext` over a payload of `end` bytes backed by `buf`.
///
/// `buf` may be longer than `end` (continuation bytes); unchecked reads past
/// `end` behave like reads from the zeroed input padding.
struct ByteStream<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> ByteStream<'a> {
    fn new(buf: &'a [u8], end: usize) -> Self {
        Self { buf, pos: 0, end }
    }

    /// `bytestream2_get_be32u`: unchecked big-endian read, always advances.
    fn get_be32u(&mut self) -> u32 {
        let mut v = 0u32;
        for i in 0..4 {
            v = (v << 8) | u32::from(self.byte_at(self.pos.wrapping_add(i)));
        }
        self.pos = self.pos.wrapping_add(4);
        v
    }

    /// Byte at `i`, zero outside the block (padding semantics).
    fn byte_at(&self, i: usize) -> u8 {
        if i < self.end && i < self.buf.len() {
            self.buf[i]
        } else {
            0
        }
    }

    /// `bytestream2_get_bytes_left` returns `unsigned int`, so a position
    /// past the end wraps exactly like the C pointer difference cast.
    fn bytes_left(&self) -> u32 {
        (self.end as i64).wrapping_sub(self.pos as i64) as u32
    }

    /// `bytestream2_skipu`: unchecked advance.
    fn skipu(&mut self, n: u32) {
        self.pos = self.pos.wrapping_add(n as usize);
    }

    /// Padded bytes `[start, start+n)` (a saved pointer view).
    fn bytes_at(&self, start: usize, n: u32) -> Vec<u8> {
        (0..n as usize).map(|i| self.byte_at(start.wrapping_add(i))).collect()
    }

    /// Padded bytes `[pos, pos+n)` without advancing (`desc` pointer view).
    fn peek_bytes(&self, n: u32) -> Vec<u8> {
        self.bytes_at(self.pos, n)
    }

    /// `bytestream2_get_bufferu`: unchecked copy, advances.
    fn get_bufferu(&mut self, n: u32) -> Vec<u8> {
        let v = self.peek_bytes(n);
        self.skipu(n);
        v
    }
}

/// Pure parser: the body of `ff_flac_parse_picture` before it creates the
/// stream. `Ok(None)` is a C `return 0` (no stream added); `Err` is the
/// negative AVERROR the C function returns.
pub fn parse_picture_payload(buf: &[u8], buf_size: usize, opts: PictureParseOptions) -> Result<Option<FlacPicture>, i32> {
    let explode = opts.error_recognition & AV_EF_EXPLODE != 0;
    if buf_size < 34 {
        return if explode { Err(rustmpeg_util::AVERROR_INVALIDDATA) } else { Ok(None) };
    }

    let mut g = ByteStream::new(buf, buf_size);

    // read the picture type
    let mut pic_type = g.get_be32u();
    if pic_type >= ID3V2_PICTURE_TYPES.len() as u32 {
        if explode {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        pic_type = 0;
    }

    // picture mimetype
    let len = g.get_be32u();
    if len == 0 || len >= 64 {
        return if explode { Err(rustmpeg_util::AVERROR_INVALIDDATA) } else { Ok(None) };
    }
    if len + 24 > g.bytes_left() {
        return if explode { Err(rustmpeg_util::AVERROR_INVALIDDATA) } else { Ok(None) };
    }
    let mime_raw = g.get_bufferu(len);
    // mimetype[len] = 0; the C string ends at the first NUL.
    let mime = mime_raw[..mime_raw.iter().position(|&b| b == 0).unwrap_or(mime_raw.len())].to_vec();

    let Some(codec_id) = ID3V2_MIME_TAGS
        .iter()
        .find(|(s, _)| s.as_bytes() == mime.as_slice())
        .map(|(_, id)| *id)
    else {
        // Unknown attached picture mimetype: warning only, no stream.
        return Ok(None);
    };

    // picture description
    let desc_len = g.get_be32u();
    if desc_len > g.bytes_left().wrapping_sub(20) {
        return if explode { Err(rustmpeg_util::AVERROR_INVALIDDATA) } else { Ok(None) };
    }
    // C keeps a pointer (desc) into the buffer and NUL-terminates it after
    // reading the width; materialize only once the block is known valid.
    let desc_start = g.pos;
    if desc_len > 0 {
        g.skipu(desc_len);
    }

    // picture metadata
    let width = g.get_be32u() as i32;
    // C NUL-terminates desc by writing ((uint8_t*)g.buffer)[-4] = 0; the
    // width has already been read, so this only affects the buffer. Our
    // description keeps its explicit length instead.
    let height = g.get_be32u() as i32;
    let depth = g.get_be32u();
    let colors = g.get_be32u();

    // picture data
    let data_len = g.get_be32u();

    let left = g.bytes_left();
    let mut trunclen = 0u32;
    if data_len == 0 || data_len > left {
        if data_len > MAX_TRUNC_PICTURE_SIZE || data_len >= i32::MAX as u32 - AV_INPUT_BUFFER_PADDING_SIZE {
            return if explode { Err(rustmpeg_util::AVERROR_INVALIDDATA) } else { Ok(None) };
        }
        if opts.truncate_workaround
            && opts.strict_std_compliance <= FF_COMPLIANCE_NORMAL
            && data_len > left
            && (data_len & 0x00ff_ffff) == left
        {
            trunclen = data_len - left;
        } else {
            return if explode { Err(rustmpeg_util::AVERROR_INVALIDDATA) } else { Ok(None) };
        }
    }

    // The zero-copy branch upstream (data points into the block buffer) and
    // the allocating branch produce the same `data_len` payload bytes.
    let mut data = if trunclen == 0 {
        g.get_bufferu(data_len)
    } else {
        // Copy what the block contains, then the missing bytes from the
        // file position after the block (s->pb). ffio_read_size maps a
        // short read to AVERROR_INVALIDDATA.
        let mut d = g.get_bufferu(left);
        let cont = &buf[buf_size.min(buf.len())..];
        let missing = trunclen as usize;
        if cont.len() < missing {
            return Err(rustmpeg_util::AVERROR_INVALIDDATA);
        }
        d.extend_from_slice(&cont[..missing]);
        d
    };
    data.truncate(data_len as usize);

    let mut codec_id = codec_id;
    // if (AV_RB64(data->data) == PNGSIG) id = AV_CODEC_ID_PNG;
    if data.len() >= 8 && data[..8] == PNGSIG {
        codec_id = AV_CODEC_ID_PNG;
    }

    let description = if desc_len > 0 {
        g.bytes_at(desc_start, desc_len)
    } else {
        Vec::new()
    };

    Ok(Some(FlacPicture {
        pic_type,
        mime,
        codec_id,
        description,
        width,
        height,
        depth,
        colors,
        data,
    }))
}

/// `ff_flac_parse_picture`: parse the payload and, on success, add the
/// attached-picture stream (disposition, codec type/id, width/height,
/// `comment`/`title` metadata, image bytes in extradata).
pub fn parse_picture(
    ctx: &mut AVFormatContext,
    buf: &[u8],
    buf_size: usize,
    truncate_workaround: bool,
) -> Result<(), i32> {
    parse_picture_with_options(
        ctx,
        buf,
        buf_size,
        PictureParseOptions {
            truncate_workaround,
            ..PictureParseOptions::default()
        },
    )
}

/// `parse_picture` with the `AVFormatContext` options the core context does
/// not carry.
pub fn parse_picture_with_options(
    ctx: &mut AVFormatContext,
    buf: &[u8],
    buf_size: usize,
    opts: PictureParseOptions,
) -> Result<(), i32> {
    let Some(pic) = parse_picture_payload(buf, buf_size, opts)? else {
        return Ok(());
    };

    let st = ctx.new_stream();
    // ff_add_attached_pic
    st.disposition |= disposition::ATTACHED_PIC;
    st.codecpar.codec_type = AVMEDIA_TYPE_VIDEO;
    st.codecpar.codec_id = pic.codec_id;
    st.codecpar.width = pic.width;
    st.codecpar.height = pic.height;
    // Attached-pic packet analogue (see module docs).
    st.codecpar.extradata = pic.data.clone();
    // av_dict_set(&st->metadata, "comment", ff_id3v2_picture_types[type], 0)
    crate::dict::set(
        &mut st.metadata,
        "comment",
        Some(ID3V2_PICTURE_TYPES[pic.pic_type as usize]),
    );
    if !pic.description.is_empty() {
        // C passes a NUL-terminated pointer: keep bytes up to the first NUL.
        let end = pic.description.iter().position(|&b| b == 0).unwrap_or(pic.description.len());
        crate::dict::set(
            &mut st.metadata,
            "title",
            Some(&String::from_utf8_lossy(&pic.description[..end])),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_be32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_be_bytes());
    }

    fn picture_payload(mime: &[u8], desc: &[u8], data: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        put_be32(&mut v, 3); // Cover (front)
        put_be32(&mut v, mime.len() as u32);
        v.extend_from_slice(mime);
        put_be32(&mut v, desc.len() as u32);
        v.extend_from_slice(desc);
        put_be32(&mut v, 640);
        put_be32(&mut v, 480);
        put_be32(&mut v, 24);
        put_be32(&mut v, 0);
        put_be32(&mut v, data.len() as u32);
        v.extend_from_slice(data);
        v
    }

    #[test]
    fn parses_all_fields() {
        let data = [1u8, 2, 3, 4, 5];
        let p = picture_payload(b"image/png", b"cover", &data);
        let pic = parse_picture_payload(&p, p.len(), PictureParseOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(pic.pic_type, 3);
        assert_eq!(pic.mime, b"image/png");
        assert_eq!(pic.codec_id, AV_CODEC_ID_PNG);
        assert_eq!(pic.description, b"cover");
        assert_eq!((pic.width, pic.height), (640, 480));
        assert_eq!((pic.depth, pic.colors), (24, 0));
        assert_eq!(pic.data, data);
    }

    #[test]
    fn png_signature_overrides_mime() {
        let mut data = PNGSIG.to_vec();
        data.push(0);
        let p = picture_payload(b"image/jpeg", b"", &data);
        let pic = parse_picture_payload(&p, p.len(), PictureParseOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(pic.codec_id, AV_CODEC_ID_PNG);
    }

    #[test]
    fn mimetype_matches_as_c_string() {
        // mimetype[len] = 0 and strncmp() stop at the first NUL: bytes after
        // it are not part of the compared string.
        let mut mime = b"image/png".to_vec();
        mime.push(0);
        mime.extend_from_slice(b"junk");
        let p = picture_payload(&mime, b"", &[1, 2, 3]);
        let pic = parse_picture_payload(&p, p.len(), PictureParseOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(pic.codec_id, AV_CODEC_ID_PNG);
        assert_eq!(pic.mime, b"image/png");
    }

    #[test]
    fn short_block_error_codes() {
        let short = [0u8; 33];
        assert_eq!(
            parse_picture_payload(&short, short.len(), PictureParseOptions::default()),
            Ok(None)
        );
        let opts = PictureParseOptions {
            error_recognition: AV_EF_EXPLODE,
            ..PictureParseOptions::default()
        };
        assert_eq!(
            parse_picture_payload(&short, short.len(), opts),
            Err(rustmpeg_util::AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn bad_mimetype_lengths() {
        let mut v = Vec::new();
        put_be32(&mut v, 0);
        put_be32(&mut v, 0); // len 0
        v.resize(40, 0);
        assert_eq!(
            parse_picture_payload(&v, v.len(), PictureParseOptions::default()),
            Ok(None)
        );
        let mut v = Vec::new();
        put_be32(&mut v, 0);
        put_be32(&mut v, 64); // len >= sizeof(mimetype)
        v.resize(80, 0);
        assert_eq!(
            parse_picture_payload(&v, v.len(), PictureParseOptions::default()),
            Ok(None)
        );
        let opts = PictureParseOptions {
            error_recognition: AV_EF_EXPLODE,
            ..PictureParseOptions::default()
        };
        assert_eq!(
            parse_picture_payload(&v, v.len(), opts),
            Err(rustmpeg_util::AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn unknown_mimetype_is_not_an_error() {
        let p = picture_payload(b"image/unknown", b"", &[0; 4]);
        assert_eq!(
            parse_picture_payload(&p, p.len(), PictureParseOptions::default()),
            Ok(None)
        );
        let opts = PictureParseOptions {
            error_recognition: AV_EF_EXPLODE,
            ..PictureParseOptions::default()
        };
        assert_eq!(parse_picture_payload(&p, p.len(), opts), Ok(None));
    }

    #[test]
    fn invalid_picture_type_falls_back() {
        let mut p = picture_payload(b"image/png", b"", &[0; 4]);
        p[0..4].copy_from_slice(&21u32.to_be_bytes());
        let pic = parse_picture_payload(&p, p.len(), PictureParseOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(pic.pic_type, 0);
        let opts = PictureParseOptions {
            error_recognition: AV_EF_EXPLODE,
            ..PictureParseOptions::default()
        };
        assert_eq!(
            parse_picture_payload(&p, p.len(), opts),
            Err(rustmpeg_util::AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn truncated_data_length() {
        let mut p = picture_payload(b"image/png", b"", &[7; 16]);
        let n = p.len();
        // claim 100 bytes of data but only 16 present
        p[n - 20..n - 16].copy_from_slice(&100u32.to_be_bytes());
        assert_eq!(
            parse_picture_payload(&p, p.len(), PictureParseOptions::default()),
            Ok(None)
        );
        let opts = PictureParseOptions {
            error_recognition: AV_EF_EXPLODE,
            ..PictureParseOptions::default()
        };
        assert_eq!(
            parse_picture_payload(&p, p.len(), opts),
            Err(rustmpeg_util::AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn truncation_workaround_reads_continuation() {
        let data = [9u8; 16];
        let mut p = picture_payload(b"image/png", b"", &data);
        let n = p.len();
        // Low 24 bits of the claimed size equal the bytes present.
        p[n - 20..n - 16].copy_from_slice(&(0x0100_0010u32).to_be_bytes());
        let opts = PictureParseOptions {
            truncate_workaround: true,
            ..PictureParseOptions::default()
        };
        // No continuation: ffio_read_size fails with INVALIDDATA.
        assert_eq!(parse_picture_payload(&p, p.len(), opts), Err(rustmpeg_util::AVERROR_INVALIDDATA));
        // The workaround only triggers when the missing size is a multiple of
        // 2^24 (the truncated high bits): 16 MiB continuation available.
        let mut full = p.clone();
        full.extend(std::iter::repeat_n(0xABu8, 0x0100_0000));
        let pic = parse_picture_payload(&full, p.len(), opts).unwrap().unwrap();
        assert_eq!(pic.data.len(), 0x0100_0010);
        assert_eq!(&pic.data[..16], &data);
        assert!(pic.data[16..].iter().all(|&b| b == 0xAB));
        // Strict compliance disables the workaround.
        let strict = PictureParseOptions {
            truncate_workaround: true,
            strict_std_compliance: 1,
            ..PictureParseOptions::default()
        };
        assert_eq!(parse_picture_payload(&full, p.len(), strict), Ok(None));
    }

    #[test]
    fn adds_attached_pic_stream() {
        let p = picture_payload(b"image/png", b"front", &[3; 9]);
        let mut ctx = AVFormatContext::new("t.flac");
        parse_picture(&mut ctx, &p, p.len(), false).unwrap();
        assert_eq!(ctx.streams.len(), 1);
        let st = &ctx.streams[0];
        assert_eq!(st.disposition & disposition::ATTACHED_PIC, disposition::ATTACHED_PIC);
        assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_VIDEO);
        assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_PNG);
        assert_eq!((st.codecpar.width, st.codecpar.height), (640, 480));
        assert_eq!(st.codecpar.extradata.len(), 9);
        assert_eq!(crate::dict::get(&st.metadata, "comment", None, false), Some(0));
        assert_eq!(st.metadata[0].1, "Cover (front)");
        assert_eq!(crate::dict::get(&st.metadata, "title", None, false), Some(1));
        assert_eq!(st.metadata[1].1, "front");
    }

    #[test]
    fn no_stream_on_soft_error() {
        let mut ctx = AVFormatContext::new("t.flac");
        parse_picture(&mut ctx, &[0u8; 10], 10, false).unwrap();
        assert!(ctx.streams.is_empty());
    }
}
