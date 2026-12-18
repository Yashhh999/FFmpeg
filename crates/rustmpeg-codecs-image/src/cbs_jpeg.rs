//! JPEG coded-bitstream syntax.
//!
//! Literal port of `libavcodec/cbs_jpeg.c` and
//! `libavcodec/cbs_jpeg_syntax_template.c` (plus the structures from
//! `cbs_jpeg.h`). The C file plugs into the generic CBS framework; this port
//! keeps the same split/read/write/assemble logic and the same tracing
//! format (`ff_cbs_trace_header` / `ff_cbs_trace_read_log`) as a
//! self-contained API so it can be tested against `trace_headers`.
//!
//! Handled markers: `SOF0`-`SOF3`, `APPn`, `SOS`, `DQT`, `DHT`, `COM`.
//! Everything else is rejected exactly like the C code
//! (`AVERROR(ENOSYS)` on read, `AVERROR_PATCHWELCOME` on write).

// The C syntax template stores range-checked uint32 values into narrower
// struct fields and indexes arrays from literal C loops; keep that shape.
#![allow(
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::if_not_else,
    clippy::large_enum_variant,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use rustmpeg_util::AVERROR_INVALIDDATA;
use std::fmt::Write as _;

/// `AVERROR(ENOSYS)` as used by the C code (Linux errno value, matching the
/// rest of the Rustmpeg sources).
pub const AVERROR_ENOSYS: i32 = -38;

pub const JPEG_MARKER_SOF0: u8 = 0xc0;
pub const JPEG_MARKER_SOF1: u8 = 0xc1;
pub const JPEG_MARKER_SOF2: u8 = 0xc2;
pub const JPEG_MARKER_SOF3: u8 = 0xc3;
pub const JPEG_MARKER_DHT: u8 = 0xc4;
pub const JPEG_MARKER_SOI: u8 = 0xd8;
pub const JPEG_MARKER_EOI: u8 = 0xd9;
pub const JPEG_MARKER_SOS: u8 = 0xda;
pub const JPEG_MARKER_DQT: u8 = 0xdb;
pub const JPEG_MARKER_APPN: u8 = 0xe0;
pub const JPEG_MARKER_JPGN: u8 = 0xf0;
pub const JPEG_MARKER_COM: u8 = 0xfe;

pub const JPEG_MAX_COMPONENTS: usize = 255;
pub const JPEG_MAX_HEIGHT: u32 = 65535;
pub const JPEG_MAX_WIDTH: u32 = 65535;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegRawFrameHeader {
    pub lf: u16,
    pub p: u8,
    pub y: u16,
    pub x: u16,
    pub nf: u8,
    pub c: [u8; JPEG_MAX_COMPONENTS],
    pub h: [u8; JPEG_MAX_COMPONENTS],
    pub v: [u8; JPEG_MAX_COMPONENTS],
    pub tq: [u8; JPEG_MAX_COMPONENTS],
}

impl Default for JpegRawFrameHeader {
    fn default() -> Self {
        Self {
            lf: 0,
            p: 0,
            y: 0,
            x: 0,
            nf: 0,
            c: [0; JPEG_MAX_COMPONENTS],
            h: [0; JPEG_MAX_COMPONENTS],
            v: [0; JPEG_MAX_COMPONENTS],
            tq: [0; JPEG_MAX_COMPONENTS],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegRawScanHeader {
    pub ls: u16,
    pub ns: u8,
    pub cs: [u8; JPEG_MAX_COMPONENTS],
    pub td: [u8; JPEG_MAX_COMPONENTS],
    pub ta: [u8; JPEG_MAX_COMPONENTS],
    pub ss: u8,
    pub se: u8,
    pub ah: u8,
    pub al: u8,
}

impl Default for JpegRawScanHeader {
    fn default() -> Self {
        Self {
            ls: 0,
            ns: 0,
            cs: [0; JPEG_MAX_COMPONENTS],
            td: [0; JPEG_MAX_COMPONENTS],
            ta: [0; JPEG_MAX_COMPONENTS],
            ss: 0,
            se: 0,
            ah: 0,
            al: 0,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JpegRawScan {
    pub header: JpegRawScanHeader,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegRawQuantisationTable {
    pub pq: u8,
    pub tq: u8,
    pub q: [u16; 64],
}

impl Default for JpegRawQuantisationTable {
    fn default() -> Self {
        Self {
            pq: 0,
            tq: 0,
            q: [0; 64],
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JpegRawQuantisationTableSpecification {
    pub lq: u16,
    pub table: [JpegRawQuantisationTable; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegRawHuffmanTable {
    pub tc: u8,
    pub th: u8,
    pub l: [u8; 16],
    pub v: [u8; 256],
}

impl Default for JpegRawHuffmanTable {
    fn default() -> Self {
        Self {
            tc: 0,
            th: 0,
            l: [0; 16],
            v: [0; 256],
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JpegRawHuffmanTableSpecification {
    pub lh: u16,
    pub table: [JpegRawHuffmanTable; 8],
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JpegRawApplicationData {
    pub lp: u16,
    pub ap: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JpegRawComment {
    pub lc: u16,
    pub cm: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum JpegUnitContent {
    #[default]
    None,
    FrameHeader(JpegRawFrameHeader),
    QuantisationTables(JpegRawQuantisationTableSpecification),
    HuffmanTables(JpegRawHuffmanTableSpecification),
    Scan(JpegRawScan),
    ApplicationData(JpegRawApplicationData),
    Comment(JpegRawComment),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JpegUnit {
    /// Marker byte (without the leading 0xff).
    pub marker: u8,
    /// Segment payload as stored by the splitter: length field included,
    /// scan entropy data unstuffed.
    pub data: Vec<u8>,
    pub content: JpegUnitContent,
}

// ---------------------------------------------------------------- bit I/O

struct BitReader<'a> {
    data: &'a [u8],
    /// Bit position.
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bits_left(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.pos)
    }

    fn get_bits(&mut self, n: u32) -> Option<u32> {
        if self.bits_left() < n as usize {
            return None;
        }
        let mut v = 0u32;
        for _ in 0..n {
            let byte = *self.data.get(self.pos >> 3)?;
            let bit = (byte >> (7 - (self.pos & 7))) & 1;
            v = (v << 1) | u32::from(bit);
            self.pos += 1;
        }
        Some(v)
    }

    fn bits_string(&self, start: usize, len: usize) -> String {
        let mut s = String::with_capacity(len);
        for i in start..start + len {
            let bit = self
                .data
                .get(i >> 3)
                .map_or(0, |b| (b >> (7 - (i & 7))) & 1);
            s.push(if bit != 0 { '1' } else { '0' });
        }
        s
    }
}

struct BitWriter {
    data: Vec<u8>,
    pos: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            pos: 0,
        }
    }

    fn put_bits(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            let bit = ((value >> i) & 1) as u8;
            if self.pos % 8 == 0 {
                self.data.push(0);
            }
            let idx = self.pos >> 3;
            self.data[idx] |= bit << (7 - (self.pos & 7));
            self.pos += 1;
        }
    }

    fn put_bytes(&mut self, bytes: &[u8]) -> Result<(), i32> {
        if self.pos & 7 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.data.extend_from_slice(bytes);
        self.pos += bytes.len() * 8;
        Ok(())
    }
}

fn value_bits(value: u32, width: u32) -> String {
    let mut s = String::with_capacity(width as usize);
    for i in (0..width).rev() {
        s.push(if (value >> i) & 1 != 0 { '1' } else { '0' });
    }
    s
}

// ----------------------------------------------------------------- tracing

/// Substitute a subscript into a syntax-element name, mirroring
/// `ff_cbs_trace_read_log`'s string handling.
fn element_name(name: &str, sub: Option<usize>) -> String {
    if let Some(open) = name.find('[') {
        if let Some(rel_close) = name[open..].find(']') {
            let close = open + rel_close;
            let mut out = String::from(&name[..open]);
            match sub {
                Some(s) => {
                    out.push('[');
                    out.push_str(&s.to_string());
                    out.push(']');
                }
                None => out.push_str(&name[open..=close]),
            }
            out.push_str(&name[close + 1..]);
            return out;
        }
    }
    name.to_string()
}

fn trace_header(trace: &mut String, trace_on: bool, name: &str) {
    if trace_on {
        trace.push_str(name);
        trace.push('\n');
    }
}

fn trace_element(
    trace: &mut String,
    position: usize,
    bits: &str,
    name: &str,
    sub: Option<usize>,
    value: u32,
) {
    let name = element_name(name, sub);
    let name_len = name.len();
    let bits_len = bits.len();
    let pad = if name_len + bits_len > 60 {
        bits_len + 2
    } else {
        61 - name_len
    };
    let _ = writeln!(
        trace,
        "{position:<10}  {name}{bits:>pad$} = {}",
        i64::from(value),
    );
}

// ------------------------------------------------------- read/write helpers

trait JpegRw {
    fn is_read(&self) -> bool;
    fn trace_on(&self) -> bool;
    /// C `ff_cbs_read_unsigned` / `ff_cbs_write_unsigned` (via the `u`/`us`
    /// macros): on read `value` receives the bits; on write its value is
    /// emitted. Range violations are `AVERROR_INVALIDDATA`.
    fn process(
        &mut self,
        trace: &mut String,
        width: u32,
        name: &str,
        sub: Option<usize>,
        min: u32,
        max: u32,
        value: &mut u32,
    ) -> Result<(), i32>;
}

struct JpegReader<'a> {
    br: BitReader<'a>,
    trace_on: bool,
}

impl JpegRw for JpegReader<'_> {
    fn is_read(&self) -> bool {
        true
    }

    fn trace_on(&self) -> bool {
        self.trace_on
    }

    fn process(
        &mut self,
        trace: &mut String,
        width: u32,
        name: &str,
        sub: Option<usize>,
        min: u32,
        max: u32,
        value: &mut u32,
    ) -> Result<(), i32> {
        let start = self.br.pos;
        let v = self.br.get_bits(width).ok_or(AVERROR_INVALIDDATA)?;
        if self.trace_on {
            let bits = self.br.bits_string(start, width as usize);
            trace_element(trace, start, &bits, name, sub, v);
        }
        if v < min || v > max {
            return Err(AVERROR_INVALIDDATA);
        }
        *value = v;
        Ok(())
    }
}

struct JpegWriter {
    bw: BitWriter,
    trace_on: bool,
}

impl JpegRw for JpegWriter {
    fn is_read(&self) -> bool {
        false
    }

    fn trace_on(&self) -> bool {
        self.trace_on
    }

    fn process(
        &mut self,
        trace: &mut String,
        width: u32,
        name: &str,
        sub: Option<usize>,
        min: u32,
        max: u32,
        value: &mut u32,
    ) -> Result<(), i32> {
        let v = *value;
        if v < min || v > max {
            return Err(AVERROR_INVALIDDATA);
        }
        let start = self.bw.pos;
        self.bw.put_bits(width, v);
        if self.trace_on {
            trace_element(trace, start, &value_bits(v, width), name, sub, v);
        }
        Ok(())
    }
}

// ------------------------------------------------------- syntax template

fn frame_header<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawFrameHeader,
) -> Result<(), i32> {
    trace_header(trace, rw.trace_on(), "Frame Header");
    let mut v = u32::from(current.lf);
    rw.process(trace, 16, "Lf", None, 8, 8 + 3 * JPEG_MAX_COMPONENTS as u32, &mut v)?;
    current.lf = v as u16;

    let mut v = u32::from(current.p);
    rw.process(trace, 8, "P", None, 2, 16, &mut v)?;
    current.p = v as u8;

    let mut v = u32::from(current.y);
    rw.process(trace, 16, "Y", None, 0, JPEG_MAX_HEIGHT, &mut v)?;
    current.y = v as u16;

    let mut v = u32::from(current.x);
    rw.process(trace, 16, "X", None, 1, JPEG_MAX_WIDTH, &mut v)?;
    current.x = v as u16;

    let mut v = u32::from(current.nf);
    rw.process(trace, 8, "Nf", None, 1, JPEG_MAX_COMPONENTS as u32, &mut v)?;
    current.nf = v as u8;

    for i in 0..current.nf as usize {
        let mut v = u32::from(current.c[i]);
        rw.process(trace, 8, "C[i]", Some(i), 0, JPEG_MAX_COMPONENTS as u32, &mut v)?;
        current.c[i] = v as u8;

        let mut v = u32::from(current.h[i]);
        rw.process(trace, 4, "H[i]", Some(i), 1, 4, &mut v)?;
        current.h[i] = v as u8;

        let mut v = u32::from(current.v[i]);
        rw.process(trace, 4, "V[i]", Some(i), 1, 4, &mut v)?;
        current.v[i] = v as u8;

        let mut v = u32::from(current.tq[i]);
        rw.process(trace, 8, "Tq[i]", Some(i), 0, 3, &mut v)?;
        current.tq[i] = v as u8;
    }
    Ok(())
}

fn quantisation_table<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawQuantisationTable,
) -> Result<(), i32> {
    let mut v = u32::from(current.pq);
    rw.process(trace, 4, "Pq", None, 0, 1, &mut v)?;
    current.pq = v as u8;

    let mut v = u32::from(current.tq);
    rw.process(trace, 4, "Tq", None, 0, 3, &mut v)?;
    current.tq = v as u8;

    if current.pq != 0 {
        for i in 0..64 {
            let mut v = u32::from(current.q[i]);
            rw.process(trace, 16, "Q[i]", Some(i), 1, 255, &mut v)?;
            current.q[i] = v as u16;
        }
    } else {
        for i in 0..64 {
            let mut v = u32::from(current.q[i]);
            rw.process(trace, 8, "Q[i]", Some(i), 1, 255, &mut v)?;
            current.q[i] = v as u16;
        }
    }
    Ok(())
}

fn dqt<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawQuantisationTableSpecification,
) -> Result<(), i32> {
    trace_header(trace, rw.trace_on(), "Quantisation Tables");
    let mut v = u32::from(current.lq);
    rw.process(trace, 16, "Lq", None, 2, 2 + 4 * 65, &mut v)?;
    current.lq = v as u16;

    let n = current.lq / 65;
    for i in 0..n as usize {
        let mut table = current.table.get(i).cloned().unwrap_or_default();
        quantisation_table(rw, trace, &mut table)?;
        if i < current.table.len() {
            current.table[i] = table;
        }
    }
    Ok(())
}

fn huffman_table<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawHuffmanTable,
) -> Result<(), i32> {
    let mut v = u32::from(current.tc);
    rw.process(trace, 4, "Tc", None, 0, 1, &mut v)?;
    current.tc = v as u8;

    let mut v = u32::from(current.th);
    rw.process(trace, 4, "Th", None, 0, 3, &mut v)?;
    current.th = v as u8;

    for i in 0..16 {
        let mut v = u32::from(current.l[i]);
        rw.process(trace, 8, "L[i]", Some(i), 0, 255, &mut v)?;
        current.l[i] = v as u8;
    }

    let mut ij = 0usize;
    for i in 0..16 {
        for _ in 0..current.l[i] {
            if ij >= current.v.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut v = u32::from(current.v[ij]);
            rw.process(trace, 8, "V[ij]", Some(ij), 0, 255, &mut v)?;
            current.v[ij] = v as u8;
            ij += 1;
        }
    }
    Ok(())
}

fn dht<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawHuffmanTableSpecification,
) -> Result<(), i32> {
    trace_header(trace, rw.trace_on(), "Huffman Tables");
    let mut v = u32::from(current.lh);
    rw.process(trace, 16, "Lh", None, 2, 2 + 8 * (1 + 16 + 256), &mut v)?;
    current.lh = v as u16;

    let mut n: u32 = 2;
    let mut i = 0usize;
    while n < u32::from(current.lh) {
        if i >= 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut table = current.table.get(i).cloned().unwrap_or_default();
        huffman_table(rw, trace, &mut table)?;
        if i < current.table.len() {
            current.table[i] = table;
        }
        n += 1;
        for j in 0..16 {
            n += 1 + u32::from(current.table[i].l[j]);
        }
        i += 1;
    }
    Ok(())
}

fn scan_header<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawScanHeader,
) -> Result<(), i32> {
    trace_header(trace, rw.trace_on(), "Scan");
    let mut v = u32::from(current.ls);
    rw.process(trace, 16, "Ls", None, 6, 6 + 2 * JPEG_MAX_COMPONENTS as u32, &mut v)?;
    current.ls = v as u16;

    let mut v = u32::from(current.ns);
    rw.process(trace, 8, "Ns", None, 1, 4, &mut v)?;
    current.ns = v as u8;

    for j in 0..current.ns as usize {
        let mut v = u32::from(current.cs[j]);
        rw.process(trace, 8, "Cs[j]", Some(j), 0, JPEG_MAX_COMPONENTS as u32, &mut v)?;
        current.cs[j] = v as u8;

        let mut v = u32::from(current.td[j]);
        rw.process(trace, 4, "Td[j]", Some(j), 0, 3, &mut v)?;
        current.td[j] = v as u8;

        let mut v = u32::from(current.ta[j]);
        rw.process(trace, 4, "Ta[j]", Some(j), 0, 3, &mut v)?;
        current.ta[j] = v as u8;
    }

    let mut v = u32::from(current.ss);
    rw.process(trace, 8, "Ss", None, 0, 63, &mut v)?;
    current.ss = v as u8;

    let mut v = u32::from(current.se);
    rw.process(trace, 8, "Se", None, 0, 63, &mut v)?;
    current.se = v as u8;

    let mut v = u32::from(current.ah);
    rw.process(trace, 4, "Ah", None, 0, 13, &mut v)?;
    current.ah = v as u8;

    let mut v = u32::from(current.al);
    rw.process(trace, 4, "Al", None, 0, 15, &mut v)?;
    current.al = v as u8;

    Ok(())
}

fn application_data<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawApplicationData,
) -> Result<(), i32> {
    trace_header(trace, rw.trace_on(), "Application Data");
    let mut v = u32::from(current.lp);
    rw.process(trace, 16, "Lp", None, 2, 65535, &mut v)?;
    current.lp = v as u16;

    if current.lp > 2 {
        let read = rw.is_read();
        if read {
            current.ap.clear();
            current.ap.reserve(current.lp as usize - 2);
        }
        for i in 0..current.lp as usize - 2 {
            let mut v = u32::from(current.ap.get(i).copied().unwrap_or(0));
            rw.process(trace, 8, "Ap[i]", Some(i), 0, 255, &mut v)?;
            if read {
                current.ap.push(v as u8);
            } else if let Some(b) = current.ap.get_mut(i) {
                *b = v as u8;
            }
        }
    }
    Ok(())
}

fn comment<R: JpegRw>(
    rw: &mut R,
    trace: &mut String,
    current: &mut JpegRawComment,
) -> Result<(), i32> {
    trace_header(trace, rw.trace_on(), "Comment");
    let mut v = u32::from(current.lc);
    rw.process(trace, 16, "Lc", None, 2, 65535, &mut v)?;
    current.lc = v as u16;

    if current.lc > 2 {
        let read = rw.is_read();
        if read {
            current.cm.clear();
            current.cm.reserve(current.lc as usize - 2);
        }
        for i in 0..current.lc as usize - 2 {
            let mut v = u32::from(current.cm.get(i).copied().unwrap_or(0));
            rw.process(trace, 8, "Cm[i]", Some(i), 0, 255, &mut v)?;
            if read {
                current.cm.push(v as u8);
            } else if let Some(b) = current.cm.get_mut(i) {
                *b = v as u8;
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------- fragment handling

/// Value of a big-endian 16-bit word at `off`, or 0 past the end (the C code
/// relies on AV_INPUT_BUFFER_PADDING_SIZE).
fn rb16(data: &[u8], off: usize) -> u16 {
    let hi = data.get(off).copied().unwrap_or(0);
    let lo = data.get(off + 1).copied().unwrap_or(0);
    u16::from_be_bytes([hi, lo])
}

/// `cbs_jpeg_split_fragment`.
pub fn split_fragment(data: &[u8]) -> Result<Vec<JpegUnit>, i32> {
    if data.len() < 4 {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut i = 0usize;
    while i + 1 < data.len() && data[i] != 0xff {
        i += 1;
    }
    i += 1;
    while i + 1 < data.len() && data[i] == 0xff {
        i += 1;
    }
    if i + 1 >= data.len() {
        // C would read the padded byte; a non-zero value means "no SOI",
        // a zero value is not SOI either.
        return Err(AVERROR_INVALIDDATA);
    }
    let mut marker = data[i];
    if marker != JPEG_MARKER_SOI {
        return Err(AVERROR_INVALIDDATA);
    }
    i += 1;
    while i + 1 < data.len() && data[i] == 0xff {
        i += 1;
    }
    if i + 1 >= data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    marker = data[i];
    let mut start = i + 1;

    let mut units = Vec::new();
    loop {
        let mut next_marker: i32 = -1;
        let mut next_start: usize = 0;
        let end: usize;

        if marker == JPEG_MARKER_EOI {
            break;
        } else if marker == JPEG_MARKER_SOS {
            end = {
                let mut end = start;
                let mut i = start;
                while i + 1 < data.len() {
                    if data[i] != 0xff {
                        i += 1;
                        continue;
                    }
                    end = i;
                    i += 1;
                    while i + 1 < data.len() && data[i] == 0xff {
                        i += 1;
                    }
                    if i + 1 < data.len() {
                        if data[i] == 0x00 {
                            i += 1;
                            continue;
                        }
                        next_marker = i32::from(data[i]);
                        next_start = i + 1;
                    }
                    break;
                }
                end
            };
        } else {
            let i = start;
            if i > data.len().saturating_sub(2) {
                return Err(AVERROR_INVALIDDATA);
            }
            let length = usize::from(rb16(data, i));
            if length > data.len() - i {
                return Err(AVERROR_INVALIDDATA);
            }
            end = start + length;

            let mut i = end;
            if data.get(i).copied().unwrap_or(0) != 0xff {
                next_marker = -1;
            } else {
                i += 1;
                while i + 1 < data.len() && data[i] == 0xff {
                    i += 1;
                }
                if i + 1 >= data.len() {
                    next_marker = -1;
                } else {
                    next_marker = i32::from(data[i]);
                    next_start = i + 1;
                }
            }
        }

        let unit_data = if marker == JPEG_MARKER_SOS {
            // C reads AV_RB16 through the input padding; rb16 zero-fills.
            let length = usize::from(rb16(data, start));
            if length > end - start {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut out = Vec::with_capacity(end - start);
            out.extend_from_slice(&data[start..start + length]);
            let mut i = start + length;
            while i < end {
                if data.get(i).copied().unwrap_or(0) == 0xff {
                    while i < data.len() && data[i] == 0xff {
                        i += 1;
                    }
                    out.push(0xff);
                } else {
                    out.push(data[i]);
                }
                i += 1;
            }
            out
        } else {
            data[start..end].to_vec()
        };

        units.push(JpegUnit {
            marker,
            data: unit_data,
            content: JpegUnitContent::None,
        });

        let Ok(next) = u8::try_from(next_marker) else {
            break;
        };
        marker = next;
        start = next_start;
    }

    Ok(units)
}

/// `cbs_jpeg_read_unit`: parse one unit's content. Returns the trace text.
pub fn read_unit(unit: &mut JpegUnit, trace_on: bool) -> Result<String, i32> {
    let mut trace = String::new();
    let mut reader = JpegReader {
        br: BitReader::new(&unit.data),
        trace_on,
    };

    if (JPEG_MARKER_SOF0..=JPEG_MARKER_SOF3).contains(&unit.marker) {
        let mut hdr = JpegRawFrameHeader::default();
        frame_header(&mut reader, &mut trace, &mut hdr)?;
        unit.content = JpegUnitContent::FrameHeader(hdr);
    } else if (JPEG_MARKER_APPN..=JPEG_MARKER_APPN.wrapping_add(15)).contains(&unit.marker) {
        let mut app = JpegRawApplicationData::default();
        application_data(&mut reader, &mut trace, &mut app)?;
        unit.content = JpegUnitContent::ApplicationData(app);
    } else if unit.marker == JPEG_MARKER_SOS {
        let mut scan = JpegRawScan::default();
        scan_header(&mut reader, &mut trace, &mut scan.header)?;
        let pos = reader.br.pos;
        if pos % 8 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if pos > 0 {
            scan.data = unit.data.get(pos / 8..).unwrap_or(&[]).to_vec();
        }
        unit.content = JpegUnitContent::Scan(scan);
    } else {
        match unit.marker {
            JPEG_MARKER_DQT => {
                let mut d = JpegRawQuantisationTableSpecification::default();
                dqt(&mut reader, &mut trace, &mut d)?;
                unit.content = JpegUnitContent::QuantisationTables(d);
            }
            JPEG_MARKER_DHT => {
                let mut d = JpegRawHuffmanTableSpecification::default();
                dht(&mut reader, &mut trace, &mut d)?;
                unit.content = JpegUnitContent::HuffmanTables(d);
            }
            JPEG_MARKER_COM => {
                let mut c = JpegRawComment::default();
                comment(&mut reader, &mut trace, &mut c)?;
                unit.content = JpegUnitContent::Comment(c);
            }
            _ => return Err(AVERROR_ENOSYS),
        }
    }
    Ok(trace)
}

/// `cbs_jpeg_write_unit`: serialise one unit's content. Returns
/// `(payload, trace)`; `payload` is the segment data with the length field
/// included (scan data re-stuffed only by [`assemble_fragment`]).
pub fn write_unit(unit: &JpegUnit, trace_on: bool) -> Result<(Vec<u8>, String), i32> {
    let mut trace = String::new();
    let mut writer = JpegWriter {
        bw: BitWriter::new(),
        trace_on,
    };

    if unit.marker == JPEG_MARKER_SOS {
        if let JpegUnitContent::Scan(scan) = &unit.content {
            let mut header = scan.header.clone();
            scan_header(&mut writer, &mut trace, &mut header)?;
            if !scan.data.is_empty() {
                if writer.bw.pos % 8 != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                writer.bw.put_bytes(&scan.data)?;
            }
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
    } else if (JPEG_MARKER_SOF0..=JPEG_MARKER_SOF3).contains(&unit.marker) {
        if let JpegUnitContent::FrameHeader(h) = &unit.content {
            let mut h = h.clone();
            frame_header(&mut writer, &mut trace, &mut h)?;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
    } else if (JPEG_MARKER_APPN..=JPEG_MARKER_APPN.wrapping_add(15)).contains(&unit.marker) {
        if let JpegUnitContent::ApplicationData(a) = &unit.content {
            let mut a = a.clone();
            application_data(&mut writer, &mut trace, &mut a)?;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
    } else {
        match (&unit.content, unit.marker) {
            (JpegUnitContent::QuantisationTables(d), JPEG_MARKER_DQT) => {
                let mut d = d.clone();
                dqt(&mut writer, &mut trace, &mut d)?;
            }
            (JpegUnitContent::HuffmanTables(d), JPEG_MARKER_DHT) => {
                let mut d = d.clone();
                dht(&mut writer, &mut trace, &mut d)?;
            }
            (JpegUnitContent::Comment(c), JPEG_MARKER_COM) => {
                let mut c = c.clone();
                comment(&mut writer, &mut trace, &mut c)?;
            }
            _ => return Err(rustmpeg_util::AVERROR_PATCHWELCOME),
        }
    }

    Ok((writer.bw.data, trace))
}

/// `cbs_jpeg_assemble_fragment`: SOI + every unit (scan data re-stuffed) +
/// EOI.
pub fn assemble_fragment(units: &[JpegUnit]) -> Result<Vec<u8>, i32> {
    let mut size = 4usize; // SOI + EOI.
    for unit in units {
        size += 2 + unit.data.len();
        if unit.marker == JPEG_MARKER_SOS {
            let sp = usize::from(rb16(&unit.data, 0));
            for b in unit.data.iter().skip(sp) {
                if *b == 0xff {
                    size += 1;
                }
            }
        }
    }

    let mut data = Vec::with_capacity(size);
    data.push(0xff);
    data.push(JPEG_MARKER_SOI);

    for unit in units {
        data.push(0xff);
        data.push(unit.marker);
        if unit.marker != JPEG_MARKER_SOS {
            data.extend_from_slice(&unit.data);
        } else {
            if unit.data.len() < 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            let sp = usize::from(rb16(&unit.data, 0));
            if sp > unit.data.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            data.extend_from_slice(&unit.data[..sp]);
            for b in &unit.data[sp..] {
                if *b == 0xff {
                    data.push(0xff);
                    data.push(0x00);
                } else {
                    data.push(*b);
                }
            }
        }
    }

    data.push(0xff);
    data.push(JPEG_MARKER_EOI);
    debug_assert_eq!(data.len(), size);
    Ok(data)
}
