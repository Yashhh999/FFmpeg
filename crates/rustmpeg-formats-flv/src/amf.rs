//! Minimal AMF0 support for FLV metadata.
//!
//! Ported from the AMF subset used by `libavformat/flvdec.c`
//! (`amf_get_string`, `amf_parse_object`, `amf_skip_tag`) and
//! `libavformat/flvenc.c` (`put_amf_string`, `put_amf_double`, ...).
//!
//! The parser builds a small value tree; the demuxer then applies the
//! `onMetaData` semantics in encounter order (matching upstream's recursive
//! `amf_parse_object` side effects).

use crate::tags::AMF_END_OF_OBJECT;
use crate::tags::amf_data_type as amf;

/// `MAX_DEPTH` in flvdec.c: arbitrary limit to prevent unbounded recursion.
pub const MAX_DEPTH: usize = 16;

/// One AMF0 value.
#[derive(Debug, Clone, PartialEq)]
pub enum AmfValue {
    Number(f64),
    Bool(bool),
    String(String),
    Object(Vec<(String, AmfValue)>),
    /// ECMA array (`AMF_DATA_TYPE_MIXEDARRAY`): a 32-bit count hint followed
    /// by string/value pairs terminated by an object end marker.
    EcmaArray(Vec<(String, AmfValue)>),
    Array(Vec<AmfValue>),
    Date {
        milliseconds: f64,
        timezone: i16,
    },
    Null,
    Undefined,
    Unsupported,
}

/// Byte cursor over an AMF0 payload (`AVIOContext` analogue for this subset).
pub struct AmfReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> AmfReader<'a> {
    #[must_use]
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[must_use]
    pub fn tell(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    pub fn rb8(&mut self) -> Option<u8> {
        let b = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    pub fn rb16(&mut self) -> Option<u16> {
        let b = self.buf.get(self.pos..self.pos + 2)?;
        self.pos += 2;
        Some(u16::from_be_bytes([b[0], b[1]]))
    }

    pub fn rb24(&mut self) -> Option<u32> {
        let b = self.buf.get(self.pos..self.pos + 3)?;
        self.pos += 3;
        Some(u32::from_be_bytes([0, b[0], b[1], b[2]]))
    }

    pub fn rb32(&mut self) -> Option<u32> {
        let b = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn rb64(&mut self) -> Option<u64> {
        let b = self.buf.get(self.pos..self.pos + 8)?;
        self.pos += 8;
        Some(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let b = self.buf.get(self.pos..self.pos.checked_add(n)?)?;
        self.pos += n;
        Some(b)
    }

    pub fn skip(&mut self, n: usize) -> Option<()> {
        self.read_bytes(n).map(|_| ())
    }

    /// `amf_get_string`: 16-bit length + bytes (no NUL terminator stored).
    pub fn read_string(&mut self) -> Option<String> {
        let len = usize::from(self.rb16()?);
        let bytes = self.read_bytes(len)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
}

/// Parse one AMF0 value (`amf_parse_object` value half, `amf_skip_tag`).
pub fn parse_value(r: &mut AmfReader<'_>, depth: usize) -> Option<AmfValue> {
    if depth > MAX_DEPTH {
        return None;
    }
    let v = match r.rb8()? {
        amf::NUMBER => AmfValue::Number(f64::from_bits(r.rb64()?)),
        amf::BOOL => AmfValue::Bool(r.rb8()? != 0),
        amf::STRING => AmfValue::String(r.read_string()?),
        amf::OBJECT => AmfValue::Object(parse_object_entries(r, depth)?),
        amf::NULL => AmfValue::Null,
        amf::UNDEFINED => AmfValue::Undefined,
        amf::UNSUPPORTED => AmfValue::Unsupported,
        amf::MIXEDARRAY => {
            // Skip the 32-bit max array index.
            let _count = r.rb32()?;
            AmfValue::EcmaArray(parse_object_entries(r, depth)?)
        }
        amf::ARRAY => {
            let arraylen = r.rb32()?;
            let mut items = Vec::new();
            for _ in 0..arraylen {
                items.push(parse_value(r, depth + 1)?);
            }
            AmfValue::Array(items)
        }
        amf::DATE => {
            let milliseconds = f64::from_bits(r.rb64()?);
            let timezone = r.rb16()? as i16;
            AmfValue::Date {
                milliseconds,
                timezone,
            }
        }
        _ => return None,
    };
    Some(v)
}

/// Parse object/mixed-array entries until the empty-key + object-end marker.
fn parse_object_entries(r: &mut AmfReader<'_>, depth: usize) -> Option<Vec<(String, AmfValue)>> {
    let mut entries = Vec::new();
    loop {
        let key = r.read_string()?;
        if key.is_empty() {
            if r.rb8()? != AMF_END_OF_OBJECT {
                return None;
            }
            break;
        }
        let value = parse_value(r, depth + 1)?;
        entries.push((key, value));
    }
    Some(entries)
}

/// Parse an `onMetaData`-shaped payload: an AMF string name followed by one
/// value (upstream `flv_read_metabody` reads the name, then calls
/// `amf_parse_object` for the second object).
#[must_use]
pub fn parse_named_value(data: &[u8]) -> Option<(String, AmfValue)> {
    let mut r = AmfReader::new(data);
    let name = match parse_value(&mut r, 0)? {
        AmfValue::String(s) => s,
        _ => return None,
    };
    let value = parse_value(&mut r, 0)?;
    Some((name, value))
}

// ----- writer helpers (flvenc.c) -----

/// `put_amf_string`.
pub fn put_string(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(usize::from(u16::MAX));
    out.extend_from_slice(&(len as u16).to_be_bytes());
    out.extend_from_slice(&bytes[..len]);
}

/// `put_amf_double`: number type tag + IEEE-754 big-endian payload.
pub fn put_double(out: &mut Vec<u8>, d: f64) {
    out.push(amf::NUMBER);
    out.extend_from_slice(&d.to_bits().to_be_bytes());
}

/// `put_amf_bool`.
pub fn put_bool(out: &mut Vec<u8>, b: bool) {
    out.push(amf::BOOL);
    out.push(u8::from(b));
}

/// `put_amf_byte`.
pub fn put_byte(out: &mut Vec<u8>, b: u8) {
    out.push(b);
}

/// `put_amf_dword_array`: array type tag + 32-bit count.
pub fn put_dword_array(out: &mut Vec<u8>, count: u32) {
    out.push(amf::ARRAY);
    out.extend_from_slice(&count.to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_metadata_object() {
        let mut buf = Vec::new();
        buf.push(amf::STRING);
        put_string(&mut buf, "onMetaData");
        buf.push(amf::MIXEDARRAY);
        buf.extend_from_slice(&2u32.to_be_bytes());
        put_string(&mut buf, "duration");
        put_double(&mut buf, 0.5);
        put_string(&mut buf, "stereo");
        put_bool(&mut buf, true);
        put_string(&mut buf, "");
        buf.push(AMF_END_OF_OBJECT);

        let (name, value) = parse_named_value(&buf).unwrap();
        assert_eq!(name, "onMetaData");
        match value {
            AmfValue::EcmaArray(entries) => {
                assert_eq!(entries[0].0, "duration");
                assert_eq!(entries[0].1, AmfValue::Number(0.5));
                assert_eq!(entries[1].0, "stereo");
                assert_eq!(entries[1].1, AmfValue::Bool(true));
            }
            other => panic!("expected ECMA array, got {other:?}"),
        }
    }

    #[test]
    fn nested_array_parses() {
        let mut buf = Vec::new();
        buf.push(amf::OBJECT);
        put_string(&mut buf, "keyframes");
        buf.push(amf::OBJECT);
        put_string(&mut buf, "times");
        put_dword_array(&mut buf, 2);
        put_double(&mut buf, 1.0);
        put_double(&mut buf, 2.0);
        put_string(&mut buf, "");
        buf.push(AMF_END_OF_OBJECT);
        put_string(&mut buf, "");
        buf.push(AMF_END_OF_OBJECT);
        let v = parse_value(&mut AmfReader::new(&buf), 0).unwrap();
        let AmfValue::Object(entries) = v else {
            panic!("not object")
        };
        let AmfValue::Object(inner) = &entries[0].1 else {
            panic!("not nested object")
        };
        assert!(matches!(&inner[0].1, AmfValue::Array(a) if a.len() == 2));
    }

    #[test]
    fn truncated_value_fails() {
        let buf = [amf::NUMBER, 0, 0, 0];
        assert_eq!(parse_value(&mut AmfReader::new(&buf), 0), None);
    }
}
