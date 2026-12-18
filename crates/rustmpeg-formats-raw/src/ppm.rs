//! PPM (P6) image pipe — upstream `libavcodec/ppmenc.c` header format:
//! `"P6\n%d %d\n255\n"` followed by packed RGB24 rows.
//! Verified byte-identical header prefix against oracle ffmpeg output.

use rustmpeg_util::AVFrame;

/// Parsed PPM header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpmHeader {
    pub width: i32,
    pub height: i32,
    pub maxval: i32,
    pub header_len: usize,
}

/// Parse a P6 header (whitespace-tolerant like upstream ppmdec).
pub fn ppm_parse_header(data: &[u8]) -> Option<PpmHeader> {
    if data.len() < 4 || &data[0..2] != b"P6" {
        return None;
    }
    let mut pos = 2usize;
    let mut nums = [0i32; 3];
    for slot in nums.iter_mut() {
        // skip whitespace + comments
        loop {
            while pos < data.len() && (data[pos] as char).is_whitespace() {
                pos += 1;
            }
            if pos < data.len() && data[pos] == b'#' {
                while pos < data.len() && data[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            break;
        }
        let start = pos;
        while pos < data.len() && data[pos].is_ascii_digit() {
            pos += 1;
        }
        if start == pos {
            return None;
        }
        *slot = std::str::from_utf8(&data[start..pos]).ok()?.parse().ok()?;
    }
    // single whitespace after maxval separates raster
    if pos < data.len() && (data[pos] as char).is_whitespace() {
        pos += 1;
    }
    Some(PpmHeader {
        width: nums[0],
        height: nums[1],
        maxval: nums[2],
        header_len: pos,
    })
}

/// Render one RGB24 frame as a complete PPM file image (header + rows).
pub fn ppm_mux_packet(frame: &AVFrame) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(format!("P6\n{} {}\n255\n", frame.width, frame.height).as_bytes());
    let stride = frame.linesize[0].unsigned_abs() as usize;
    let row = (frame.width as usize) * 3;
    let data = frame.plane(0);
    for y in 0..frame.height.max(0) as usize {
        let off = y * stride;
        let end = (off + row).min(data.len());
        if off < data.len() {
            out.extend_from_slice(&data[off..end]);
        }
        if end - off < row {
            out.resize(out.len() + (row - (end - off)), 0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::{AVBuffer, AVFrame, pixfmt::AV_PIX_FMT_RGB24};

    #[test]
    fn ppm_header_and_roundtrip() {
        let mut f = AVFrame::new();
        f.width = 2;
        f.height = 1;
        f.format = AV_PIX_FMT_RGB24;
        f.linesize[0] = 6;
        f.buf[0] = Some(AVBuffer::from_bytes(&[255u8, 0, 0, 0, 255, 0]));
        let ppm = ppm_mux_packet(&f);
        assert_eq!(&ppm[..11], b"P6\n2 1\n255\n");
        assert_eq!(&ppm[11..], &[255u8, 0, 0, 0, 255, 0]);
        let h = ppm_parse_header(&ppm).unwrap();
        assert_eq!((h.width, h.height, h.maxval, h.header_len), (2, 1, 255, 11));
        assert_eq!(ppm_parse_header(b"P3\n1 1\n255\n\x00\x00\x00"), None);
        // comment tolerance
        let h2 = ppm_parse_header(b"P6\n# hi\n4 3\n255\n").unwrap();
        assert_eq!((h2.width, h2.height), (4, 3));
    }
}
