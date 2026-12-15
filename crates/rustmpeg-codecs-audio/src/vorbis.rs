//! Vorbis I decoder - clean-room port of FFmpeg's `libavcodec/vorbisdec.c`,
//! `vorbis.c` and `vorbis_data.c` (release/9.1).
//!
//! Supported (matching upstream FFmpeg):
//! - identification/comment/setup headers from Xiph-laced extradata
//!   (`avpriv_split_xiph_headers`, both the 16-bit and the `0x02` lacing form);
//! - codebooks with lookup type 0 (scalar) and 1 (VQ/sequence-P); lookup type 2
//!   is rejected with `AVERROR_INVALIDDATA` exactly like upstream;
//! - floor 0 and floor 1;
//! - residue types 0, 1 and 2 (including the libvorbis "ptns_to_read--" bug
//!   workaround);
//! - mappings with square-polar inverse coupling, mono/stereo and up to 8
//!   channels (channel order table for 1..=8);
//! - the inverse MDCT with window slopes and overlap-add, output FLTP.
//!
//! Limitations:
//! - more than 8 channels are rejected: upstream stores channels 9+ in
//!   `AVFrame.extended_data`, but this workspace's `AVFrame` only has the
//!   eight `buf[]`/`data_offset[]` plane slots.
//! - codebook lookup type 2 is rejected, exactly as upstream FFmpeg does.
//! - window slopes are generated from the Vorbis window formula instead of
//!   embedding `ff_vorbis_vwin` (same values to f32 rounding).
//! - priming skip and trailing overlap padding are not applied here (upstream
//!   sets `skip_samples` and containers signal discard padding); full frames
//!   are returned like libavcodec, so the caller/CLI does the trimming.
//!
//! The bitstream is read LSB-first (Vorbis bit packing, upstream
//! `BITSTREAM_READER_LE`). The shared `rustmpeg-bitstream` VLC helper has no
//! multi-level little-endian decode path, so a small LSB-first VLC table
//! ([`VlcLe`]) lives in this module; it mirrors upstream `build_table` with
//! `VLC_INIT_INPUT_LE | VLC_INIT_OUTPUT_LE`.
//!
//! The IMDCT is evaluated directly in f64 using the naive inverse-MDCT
//! definition from `libavutil/tx_template.c` (`ff_tx_mdct_naive_inv`) with
//! scale -1.0, as upstream `av_tx_init(..., AV_TX_FLOAT_MDCT, 1, n, &scale, 0)`.
//! av_tx's FFT factorisation rounds differently, so output matches the oracle
//! to float precision rather than bit-exactly (same status as TwinVQ).

#[path = "vorbis_tables.rs"]
mod tables;

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_VORBIS;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA, AV_SAMPLE_FMT_FLTP,
};
use std::collections::VecDeque;

const V_NB_BITS: i32 = 8;
const V_NB_BITS2: i32 = 11;
const V_MAX_VLCS: usize = 1 << 16;
const V_MAX_PARTITIONS: u32 = 1 << 20;

// ---------------------------------------------------------------------------
// bitstream helpers (Vorbis packs LSB-first)
// ---------------------------------------------------------------------------

#[inline]
fn get_bits(gb: &mut GetBitContext, n: i32) -> u32 {
    gb.get_bits_le(n)
}

#[inline]
fn get_bits1(gb: &mut GetBitContext) -> u32 {
    gb.get_bits_le(1)
}

/// `get_bits_long` (Vorbis is LSB-first, so this is the LE read of n bits).
#[inline]
fn get_bits_long(gb: &mut GetBitContext, n: i32) -> u32 {
    gb.get_bits_le(n)
}

/// `get_bits64` for the LE reader: first bits are the low half.
fn get_bits64(gb: &mut GetBitContext, n: i32) -> u64 {
    if n <= 32 {
        get_bits(gb, n) as u64
    } else {
        let lo = get_bits(gb, 32) as u64;
        let hi = get_bits(gb, n - 32) as u64;
        lo | (hi << 32)
    }
}

/// `av_log2`: floor(log2(v)), 0 for v == 0 (upstream returns 0 there).
#[inline]
fn av_log2(v: u32) -> u32 {
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros()
    }
}

/// `ilog(i)` = `av_log2(2*i)` (vorbis.h).
#[inline]
fn ilog(i: u32) -> i32 {
    av_log2(i.wrapping_mul(2)) as i32
}

#[inline]
fn av_clip_uint8(a: i32) -> u8 {
    a.clamp(0, 255) as u8
}

#[inline]
fn av_clip_uint16(a: i32) -> u16 {
    a.clamp(0, 65535) as u16
}

// ---------------------------------------------------------------------------
// LSB-first VLC (upstream vlc.c build_table with VLC_INIT_LE)
// ---------------------------------------------------------------------------

/// One decode-table entry: `len > 0` terminal (symbol `sym`, `len` bits from
/// this level), `len < 0` partial (`sym` = subtable offset, `-len` = subtable
/// bits), `len == 0` invalid.
#[derive(Clone, Copy)]
struct VlcElem {
    sym: i32,
    len: i32,
}

const VLC_INVALID_ELEM: VlcElem = VlcElem { sym: -1, len: 0 };

/// Multi-level LSB-first VLC table (see module docs).
struct VlcLe {
    bits: i32,
    table: Vec<VlcElem>,
}

#[derive(Clone, Copy)]
struct VlcItem {
    sym: i32,
    len: i32,
    code: u32,
}

impl VlcLe {
    /// Build from canonical codes (as produced by [`vorbis_len2vlc`]).
    /// The stream is LSB-first, so the first stream bit is bit 0 of `code`.
    fn build(nb_bits: i32, lens: &[u8], codes: &[u32]) -> Result<Self, i32> {
        let mut items: Vec<VlcItem> = Vec::new();
        for (i, (&l, &c)) in lens.iter().zip(codes.iter()).enumerate() {
            if l == 0 {
                continue;
            }
            if l as i32 > 32 {
                return Err(AVERROR_INVALIDDATA);
            }
            items.push(VlcItem {
                sym: i as i32,
                len: l as i32,
                code: c,
            });
        }
        if !(1..=32).contains(&nb_bits) {
            return Err(AVERROR_INVALIDDATA);
        }
        let root_bits = nb_bits.min(16);
        let mut table = vec![VLC_INVALID_ELEM; 1usize << root_bits];
        fill_level_le(&mut table, 0, root_bits, &items)?;
        Ok(VlcLe {
            bits: root_bits,
            table,
        })
    }

    /// `get_vlc2` for an LSB-first reader.
    fn decode(&self, gb: &mut GetBitContext) -> i32 {
        let mut base = 0usize;
        let mut level_bits = self.bits;
        loop {
            if !(1..=32).contains(&level_bits) {
                return -1;
            }
            let idx = gb.show_bits_le(level_bits) as usize;
            let elem = match self.table.get(base.wrapping_add(idx)) {
                Some(e) => *e,
                None => return -1,
            };
            if elem.len > 0 {
                gb.skip_bits(elem.len);
                return elem.sym;
            }
            if elem.len == 0 {
                return -1;
            }
            gb.skip_bits(level_bits);
            base = elem.sym as usize;
            level_bits = -elem.len;
        }
    }
}

/// Fill one level of the LSB-first table. `items` carry the not-yet-consumed
/// code bits (`code` has already been shifted right by consumed bits).
fn fill_level_le(
    table: &mut Vec<VlcElem>,
    base: usize,
    level_bits: i32,
    items: &[VlcItem],
) -> Result<(), i32> {
    let level_size = 1usize << level_bits;
    let mask = (level_size - 1) as u32;
    // prefix -> codes needing a subtable, in upstream order
    let mut groups: std::collections::BTreeMap<u32, Vec<VlcItem>> =
        std::collections::BTreeMap::new();
    for it in items {
        if it.len <= level_bits {
            let n = it.len;
            let step = 1usize << n;
            let mut slot = (it.code as usize) & (step - 1);
            while slot < level_size {
                let e = table[base + slot];
                if e.len != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                table[base + slot] = VlcElem {
                    sym: it.sym,
                    len: n,
                };
                slot += step;
            }
        } else {
            let prefix = it.code & mask;
            groups.entry(prefix).or_default().push(VlcItem {
                sym: it.sym,
                len: it.len - level_bits,
                code: it.code >> level_bits,
            });
        }
    }
    for (prefix, group) in groups {
        let max_rem = group.iter().map(|g| g.len).max().unwrap_or(0);
        let child_bits = max_rem.min(16);
        if child_bits <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let slot = base + prefix as usize;
        if table[slot].len != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let child_off = table.len();
        table.resize(child_off + (1usize << child_bits), VLC_INVALID_ELEM);
        table[slot] = VlcElem {
            sym: child_off as i32,
            len: -child_bits,
        };
        fill_level_le(table, child_off, child_bits, &group)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// helpers shared with vorbis.c
// ---------------------------------------------------------------------------

/// `ff_vorbis_nth_root`: x^(1/n) by repeated trial multiplication.
fn vorbis_nth_root(x: u32, n: u32) -> u32 {
    let mut ret: u32 = 0;
    loop {
        ret = ret.wrapping_add(1);
        let mut j = ret;
        for _ in 0..n.saturating_sub(1) {
            j = j.wrapping_mul(ret);
        }
        if j > x {
            break;
        }
    }
    ret - 1
}

/// `ff_vorbis_len2vlc`: derive canonical codes from Vorbis code lengths.
/// Codes are assigned in input order; the result is prefix-free when read
/// LSB-first (this is what upstream feeds to `VLC_INIT_LE`).
fn vorbis_len2vlc(bits: &[u8], codes: &mut [u32], num: usize) -> Result<(), i32> {
    let mut exit_at_level = [0u32; 33];
    let mut p = 0usize;
    while p < num && bits[p] == 0 {
        p += 1;
    }
    if p == num {
        return Ok(());
    }
    codes[p] = 0;
    if bits[p] > 32 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in 0..bits[p] as usize {
        exit_at_level[i + 1] = 1u32 << i;
    }
    p += 1;
    let mut i = p;
    while i < num && bits[i] == 0 {
        i += 1;
    }
    if i == num {
        return Ok(());
    }
    while p < num {
        if bits[p] > 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        if bits[p] == 0 {
            p += 1;
            continue;
        }
        let mut i = bits[p] as i32;
        while i > 0 {
            if exit_at_level[i as usize] != 0 {
                break;
            }
            i -= 1;
        }
        if i == 0 {
            // overspecified tree
            return Err(AVERROR_INVALIDDATA);
        }
        let code = exit_at_level[i as usize];
        exit_at_level[i as usize] = 0;
        let mut j = i + 1;
        while j <= bits[p] as i32 {
            exit_at_level[j as usize] = code.wrapping_add(1u32 << (j - 1));
            j += 1;
        }
        codes[p] = code;
        p += 1;
    }
    // no exits should be left (underspecified tree)
    for p in 1..33 {
        if exit_at_level[p] != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    Ok(())
}

/// `vorbisfloat2float`: unpack the Vorbis float32 representation.
fn vorbisfloat2float(val: u32) -> f32 {
    let mut mant = (val & 0x1fffff) as i32;
    let exp = ((val & 0x7fe00000) >> 21) as i32;
    if val & 0x80000000 != 0 {
        mant = -mant;
    }
    // ldexpf(mant, exp - 20 - 768); f64 scaling then rounding to f32 keeps
    // subnormal results correct.
    ((mant as f64) * 2f64.powi(exp - 20 - 768)) as f32
}

/// `BARK(x)` from vorbisdec.c (f32 arithmetic).
fn bark(x: f32) -> f32 {
    13.1f32 * (0.00074f32 * x).atan() + 2.24f32 * (1.85e-8f32 * x * x).atan() + 1e-4f32 * x
}

/// `ff_inverse` (mathtables.c): reciprocal table used by `FASTDIV`.
fn ff_inverse(d: u32) -> u32 {
    match d {
        0 => 0,
        1 => u32::MAX,
        _ => (((1u64 << 32) + d as u64 - 1) / d as u64) as u32,
    }
}

/// `FASTDIV(a, b)` = `((uint64_t)a * ff_inverse[b]) >> 32`.
#[inline]
fn fastdiv(a: u32, b: u32) -> u32 {
    ((a as u64 * ff_inverse(b) as u64) >> 32) as u32
}

// ---------------------------------------------------------------------------
// structures (vorbisdec.c)
// ---------------------------------------------------------------------------

/// Fields mirror upstream `vorbis_codebook`; `lookup_type`, `maxdepth` and
/// `nb_bits` are kept for header-parity even though decoding only needs the
/// VLC table and codevectors.
#[allow(dead_code)]
struct Codebook {
    dimensions: u32,
    lookup_type: u32,
    maxdepth: u32,
    vlc: VlcLe,
    codevectors: Vec<f32>,
    nb_bits: i32,
}

struct Floor0 {
    order: u32,
    rate: u32,
    bark_map_size: u32,
    map: [Vec<i32>; 2],
    map_size: [usize; 2],
    amplitude_bits: u32,
    amplitude_offset: u32,
    num_books: u32,
    book_list: Vec<u8>,
    lsp: Vec<f32>,
}

#[derive(Clone, Copy, Default)]
struct Floor1Entry {
    x: u16,
    sort: u16,
    low: u16,
    high: u16,
}

struct Floor1 {
    partitions: u32,
    partition_class: [u8; 32],
    class_dimensions: [u8; 16],
    class_subclasses: [u8; 16],
    class_masterbook: [u8; 16],
    subclass_books: [[i16; 8]; 16],
    multiplier: u32,
    x_list_dim: usize,
    list: Vec<Floor1Entry>,
}

enum Floor {
    T0(Floor0),
    T1(Floor1),
}

struct Residue {
    type_: u32,
    begin: u32,
    end: u32,
    partition_size: u32,
    classifications: u32,
    classbook: u32,
    books: [[i16; 8]; 64],
    maxpass: u8,
    ptns_to_read: u32,
    classifs: Vec<u8>,
}

struct Mapping {
    submaps: u32,
    coupling_steps: u32,
    magnitude: Vec<u8>,
    angle: Vec<u8>,
    mux: Vec<u8>,
    submap_floor: [u8; 16],
    submap_residue: [u8; 16],
}

#[allow(dead_code)]
struct Mode {
    blockflag: u8,
    windowtype: u16,
    transformtype: u16,
    mapping: u8,
}

// ---------------------------------------------------------------------------
// decoder context
// ---------------------------------------------------------------------------

struct VorbisContext {
    version: u32,
    channels: usize,
    sample_rate: u32,
    bitrate_maximum: u32,
    bitrate_nominal: u32,
    bitrate_minimum: u32,
    blocksize: [usize; 2],
    win: [Vec<f32>; 2],
    codebooks: Vec<Codebook>,
    floors: Vec<Floor>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,
    mode_number: usize,
    previous_window: i32,
    channel_residues: Vec<f32>,
    saved: Vec<f32>,
    first_frame: bool,
}

impl VorbisContext {
    fn new() -> Self {
        Self {
            version: 0,
            channels: 0,
            sample_rate: 0,
            bitrate_maximum: 0,
            bitrate_nominal: 0,
            bitrate_minimum: 0,
            blocksize: [0, 0],
            win: [Vec::new(), Vec::new()],
            codebooks: Vec::new(),
            floors: Vec::new(),
            residues: Vec::new(),
            mappings: Vec::new(),
            modes: Vec::new(),
            mode_number: 0,
            previous_window: -1,
            channel_residues: Vec::new(),
            saved: Vec::new(),
            first_frame: false,
        }
    }

    /// Upstream `vorbis_free` (all setup + id state).
    fn reset_stream(&mut self) {
        *self = Self::new();
    }

    // -- identification header ---------------------------------------------

    fn parse_id(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        for b in *b"vorbis" {
            if get_bits(gb, 8) != b as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        self.version = get_bits_long(gb, 32);
        self.channels = get_bits(gb, 8) as usize;
        if self.channels == 0 || self.channels > 8 {
            // >8 needs AVFrame.extended_data, which this workspace AVFrame
            // does not model (see module docs).
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_rate = get_bits_long(gb, 32);
        if self.sample_rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.bitrate_maximum = get_bits_long(gb, 32);
        self.bitrate_nominal = get_bits_long(gb, 32);
        self.bitrate_minimum = get_bits_long(gb, 32);
        let bl0 = get_bits(gb, 4) as i32;
        let bl1 = get_bits(gb, 4) as i32;
        if !(6..=13).contains(&bl0) || !(6..=13).contains(&bl1) || bl1 < bl0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.blocksize[0] = 1usize << bl0;
        self.blocksize[1] = 1usize << bl1;
        self.win[0] = vorbis_window(self.blocksize[0]);
        self.win[1] = vorbis_window(self.blocksize[1]);
        if get_bits1(gb) == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.channel_residues = vec![0f32; self.blocksize[1] / 2 * self.channels];
        self.saved = vec![0f32; self.blocksize[1] / 4 * self.channels];
        self.previous_window = -1;
        Ok(())
    }

    // -- setup header ------------------------------------------------------

    fn parse_setup(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        for b in *b"vorbis" {
            if get_bits(gb, 8) != b as u32 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        self.parse_setup_codebooks(gb)?;
        self.parse_setup_tdtransforms(gb)?;
        self.parse_setup_floors(gb)?;
        self.parse_setup_residues(gb)?;
        self.parse_setup_mappings(gb)?;
        self.parse_setup_modes(gb)?;
        if get_bits1(gb) == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn parse_setup_codebooks(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let count = get_bits(gb, 8) as usize + 1;
        let mut codebooks = Vec::with_capacity(count);
        for _ in 0..count {
            if get_bits(gb, 24) != 0x564342 {
                return Err(AVERROR_INVALIDDATA);
            }
            let dimensions = get_bits(gb, 16);
            if dimensions == 0 || dimensions > 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            let entries = get_bits(gb, 24) as usize;
            if entries > V_MAX_VLCS {
                return Err(AVERROR_INVALIDDATA);
            }
            let ordered = get_bits1(gb) != 0;
            let mut tmp_bits = vec![0u8; entries.max(1)];
            let mut used_entries;
            if !ordered {
                let sparse = get_bits1(gb) != 0;
                if sparse {
                    used_entries = 0usize;
                    for ce in 0..entries {
                        if get_bits1(gb) != 0 {
                            tmp_bits[ce] = (get_bits(gb, 5) + 1) as u8;
                            used_entries += 1;
                        } else {
                            tmp_bits[ce] = 0;
                        }
                    }
                } else {
                    used_entries = entries;
                    for ce in 0..entries {
                        tmp_bits[ce] = (get_bits(gb, 5) + 1) as u8;
                    }
                }
            } else {
                let mut current_entry = 0usize;
                let mut current_length = get_bits(gb, 5) + 1;
                used_entries = entries;
                while current_entry < used_entries && current_length <= 32 {
                    let number = get_bits(gb, ilog((entries - current_entry) as u32)) as usize;
                    let mut i = current_entry;
                    while i < number + current_entry {
                        if i < used_entries {
                            tmp_bits[i] = current_length as u8;
                        }
                        i += 1;
                    }
                    current_entry += number;
                    current_length += 1;
                }
                if current_entry > used_entries {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            let lookup_type = get_bits(gb, 4);
            let mut codevectors: Vec<f32> = Vec::new();
            let mut final_entries = entries;
            if lookup_type == 1 {
                let dim = dimensions as usize;
                let lookup_values = vorbis_nth_root(entries as u32, dimensions) as usize;
                let minimum = vorbisfloat2float(get_bits_long(gb, 32));
                let delta = vorbisfloat2float(get_bits_long(gb, 32));
                let value_bits = get_bits(gb, 4) + 1;
                let sequence_p = get_bits1(gb) != 0;
                if !minimum.is_finite() || !delta.is_finite() {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut multiplicands = vec![0u32; lookup_values.max(1)];
                for m in multiplicands.iter_mut().take(lookup_values) {
                    *m = get_bits(gb, value_bits as i32);
                }
                if used_entries > 0 {
                    codevectors = vec![0f32; used_entries * dim];
                }
                let mut j = 0usize;
                for i in 0..entries {
                    if tmp_bits[i] != 0 {
                        let mut last = 0f32;
                        let mut lookup_offset = i;
                        for k in 0..dim {
                            let mo = if lookup_values > 0 {
                                lookup_offset % lookup_values
                            } else {
                                0
                            };
                            let v = multiplicands[mo] as f32 * delta + minimum + last;
                            codevectors[j * dim + k] = v;
                            if sequence_p {
                                last = v;
                            }
                            lookup_offset /= lookup_values.max(1);
                        }
                        tmp_bits[j] = tmp_bits[i];
                        j += 1;
                    }
                }
                if j != used_entries {
                    return Err(AVERROR_INVALIDDATA);
                }
                final_entries = used_entries;
            } else if lookup_type >= 2 {
                // Upstream: "Codebook lookup type not supported."
                return Err(AVERROR_INVALIDDATA);
            }

            let mut codes = vec![0u32; final_entries.max(1)];
            vorbis_len2vlc(&tmp_bits, &mut codes, final_entries)?;
            let mut maxdepth = 0u8;
            for t in 0..final_entries {
                if tmp_bits[t] >= maxdepth {
                    maxdepth = tmp_bits[t];
                }
            }
            let nb_bits = if maxdepth as i32 > 3 * V_NB_BITS {
                V_NB_BITS2
            } else {
                V_NB_BITS
            };
            let maxdepth = (maxdepth as i32 + nb_bits - 1) / nb_bits;
            let vlc = VlcLe::build(nb_bits, &tmp_bits[..final_entries], &codes[..final_entries])?;
            codebooks.push(Codebook {
                dimensions,
                lookup_type,
                maxdepth: maxdepth as u32,
                vlc,
                codevectors,
                nb_bits,
            });
        }
        self.codebooks = codebooks;
        Ok(())
    }

    fn parse_setup_tdtransforms(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let count = get_bits(gb, 6) + 1;
        for _ in 0..count {
            if get_bits(gb, 16) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    fn parse_setup_floors(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let count = get_bits(gb, 6) as usize + 1;
        let mut floors = Vec::with_capacity(count);
        for _ in 0..count {
            let floor_type = get_bits(gb, 16);
            if floor_type == 1 {
                floors.push(Floor::T1(self.parse_floor1(gb)?));
            } else if floor_type == 0 {
                floors.push(Floor::T0(self.parse_floor0(gb)?));
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }
        self.floors = floors;
        Ok(())
    }

    fn parse_floor1(&mut self, gb: &mut GetBitContext) -> Result<Floor1, i32> {
        let mut f = Floor1 {
            partitions: get_bits(gb, 5),
            partition_class: [0; 32],
            class_dimensions: [0; 16],
            class_subclasses: [0; 16],
            class_masterbook: [0; 16],
            subclass_books: [[0; 8]; 16],
            multiplier: 0,
            x_list_dim: 0,
            list: Vec::new(),
        };
        let mut maximum_class: i32 = -1;
        for j in 0..f.partitions as usize {
            let c = get_bits(gb, 4) as u8;
            f.partition_class[j] = c;
            if c as i32 > maximum_class {
                maximum_class = c as i32;
            }
        }
        if maximum_class >= 0 {
            for j in 0..=maximum_class as usize {
                f.class_dimensions[j] = (get_bits(gb, 3) + 1) as u8;
                f.class_subclasses[j] = get_bits(gb, 2) as u8;
                if f.class_subclasses[j] != 0 {
                    let mb = get_bits(gb, 8);
                    if mb as usize >= self.codebooks.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    f.class_masterbook[j] = mb as u8;
                }
                for k in 0..(1usize << f.class_subclasses[j]) {
                    let bits = get_bits(gb, 8) as i32 - 1;
                    if bits != -1 && bits as usize >= self.codebooks.len() {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    f.subclass_books[j][k] = bits as i16;
                }
            }
        }
        f.multiplier = get_bits(gb, 2) + 1;
        f.x_list_dim = 2;
        for j in 0..f.partitions as usize {
            f.x_list_dim += f.class_dimensions[f.partition_class[j] as usize] as usize;
        }
        f.list = vec![Floor1Entry::default(); f.x_list_dim];
        let rangebits = get_bits(gb, 4);
        if rangebits == 0 && f.partitions != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rangemax = 1u32 << rangebits;
        if rangemax as usize > self.blocksize[1] / 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        f.list[0].x = 0;
        f.list[1].x = rangemax as u16;
        let mut floor1_values = 2usize;
        for j in 0..f.partitions as usize {
            for _ in 0..f.class_dimensions[f.partition_class[j] as usize] {
                if floor1_values >= f.list.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                f.list[floor1_values].x = get_bits(gb, rangebits as i32) as u16;
                floor1_values += 1;
            }
        }
        ready_floor1_list(&mut f.list)?;
        Ok(f)
    }

    fn parse_floor0(&mut self, gb: &mut GetBitContext) -> Result<Floor0, i32> {
        let order = get_bits(gb, 8);
        if order == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rate = get_bits(gb, 16);
        if rate == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let bark_map_size = get_bits(gb, 16);
        if bark_map_size == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let amplitude_bits = get_bits(gb, 6);
        let amplitude_offset = get_bits(gb, 8);
        let num_books = get_bits(gb, 4) + 1;
        let mut book_list = vec![0u8; num_books as usize];
        let mut max_codebook_dim = 0u32;
        for idx in 0..num_books as usize {
            let book_idx = get_bits(gb, 8);
            if book_idx as usize >= self.codebooks.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            book_list[idx] = book_idx as u8;
            let d = self.codebooks[book_idx as usize].dimensions;
            if d > max_codebook_dim {
                max_codebook_dim = d;
            }
        }
        let mut f = Floor0 {
            order,
            rate,
            bark_map_size,
            map: [Vec::new(), Vec::new()],
            map_size: [0, 0],
            amplitude_bits,
            amplitude_offset,
            num_books,
            book_list,
            lsp: vec![0f32; order as usize + 1 + max_codebook_dim as usize],
        };
        self.create_map(&mut f);
        Ok(f)
    }

    /// `create_map` from vorbisdec.c - BARK-scale index map per block size.
    fn create_map(&mut self, vf: &mut Floor0) {
        for blockflag in 0..2 {
            let n = self.blocksize[blockflag] / 2;
            let mut map = vec![0i32; n + 1];
            let bark_rate2 = bark(vf.rate as f32 / 2.0f32);
            let bark_scale = vf.bark_map_size as f32 / bark_rate2;
            for (idx, slot) in map.iter_mut().take(n).enumerate() {
                let arg = (vf.rate.wrapping_mul(idx as u32)) as f32 / (2.0f32 * n as f32);
                let mut v = (bark(arg) * bark_scale).floor() as i32;
                if (vf.bark_map_size as i32 - 1) < v {
                    v = vf.bark_map_size as i32 - 1;
                }
                *slot = v;
            }
            map[n] = -1;
            vf.map[blockflag] = map;
            vf.map_size[blockflag] = n;
        }
    }

    fn parse_setup_residues(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let count = get_bits(gb, 6) as usize + 1;
        let mut residues = Vec::with_capacity(count);
        for _ in 0..count {
            let type_ = get_bits(gb, 16);
            let begin = get_bits(gb, 24);
            let end = get_bits(gb, 24);
            let partition_size = get_bits(gb, 24) + 1;
            if begin > end || (end - begin) / partition_size > V_MAX_PARTITIONS.min(65535) {
                return Err(AVERROR_INVALIDDATA);
            }
            let classifications = get_bits(gb, 6) + 1;
            let classbook = get_bits(gb, 8);
            if classbook as usize >= self.codebooks.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            let ptns_to_read = (end - begin) / partition_size;
            let mut cascade = [0u8; 64];
            for c in cascade.iter_mut().take(classifications as usize) {
                let low_bits = get_bits(gb, 3);
                let high_bits = if get_bits1(gb) != 0 {
                    get_bits(gb, 5)
                } else {
                    0
                };
                *c = ((high_bits << 3) + low_bits) as u8;
            }
            let mut books = [[-1i16; 8]; 64];
            let mut maxpass = 0u8;
            for j in 0..classifications as usize {
                for k in 0..8usize {
                    if cascade[j] & (1 << k) != 0 {
                        let b = get_bits(gb, 8);
                        if b as usize >= self.codebooks.len() {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        books[j][k] = b as i16;
                        if k > maxpass as usize {
                            maxpass = k as u8;
                        }
                    }
                }
            }
            residues.push(Residue {
                type_,
                begin,
                end,
                partition_size,
                classifications,
                classbook,
                books,
                maxpass,
                ptns_to_read,
                classifs: vec![0u8; ptns_to_read as usize * self.channels],
            });
        }
        self.residues = residues;
        Ok(())
    }

    fn parse_setup_mappings(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let count = get_bits(gb, 6) as usize + 1;
        let mut mappings = Vec::with_capacity(count);
        for _ in 0..count {
            if get_bits(gb, 16) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut m = Mapping {
                submaps: 1,
                coupling_steps: 0,
                magnitude: Vec::new(),
                angle: Vec::new(),
                mux: Vec::new(),
                submap_floor: [0; 16],
                submap_residue: [0; 16],
            };
            if get_bits1(gb) != 0 {
                m.submaps = get_bits(gb, 4) + 1;
            }
            if get_bits1(gb) != 0 {
                m.coupling_steps = get_bits(gb, 8) + 1;
                if self.channels < 2 {
                    return Err(AVERROR_INVALIDDATA);
                }
                m.magnitude = vec![0u8; m.coupling_steps as usize];
                m.angle = vec![0u8; m.coupling_steps as usize];
                for j in 0..m.coupling_steps as usize {
                    let mag = get_bits(gb, ilog(self.channels as u32 - 1));
                    if mag as usize >= self.channels {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    m.magnitude[j] = mag as u8;
                    let ang = get_bits(gb, ilog(self.channels as u32 - 1));
                    if ang as usize >= self.channels {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    m.angle[j] = ang as u8;
                }
            }
            if get_bits(gb, 2) != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if m.submaps > 1 {
                m.mux = vec![0u8; self.channels];
                for slot in m.mux.iter_mut() {
                    *slot = get_bits(gb, 4) as u8;
                }
            }
            for j in 0..m.submaps as usize {
                let _ = get_bits(gb, 8); // reserved
                let fl = get_bits(gb, 8);
                if fl as usize >= self.floors.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                m.submap_floor[j] = fl as u8;
                let re = get_bits(gb, 8);
                if re as usize >= self.residues.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                m.submap_residue[j] = re as u8;
            }
            mappings.push(m);
        }
        self.mappings = mappings;
        Ok(())
    }

    fn parse_setup_modes(&mut self, gb: &mut GetBitContext) -> Result<(), i32> {
        let count = get_bits(gb, 6) as usize + 1;
        let mut modes = Vec::with_capacity(count);
        for _ in 0..count {
            let blockflag = get_bits1(gb) as u8;
            let windowtype = get_bits(gb, 16) as u16;
            let transformtype = get_bits(gb, 16) as u16;
            let mapping = get_bits(gb, 8);
            if mapping as usize >= self.mappings.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            modes.push(Mode {
                blockflag,
                windowtype,
                transformtype,
                mapping: mapping as u8,
            });
        }
        self.modes = modes;
        Ok(())
    }

    fn has_headers(&self) -> bool {
        !self.channel_residues.is_empty() && !self.modes.is_empty()
    }

    // -- audio packet ------------------------------------------------------

    fn decode_audio_packet(
        &mut self,
        gb: &mut GetBitContext,
        pts: i64,
    ) -> Result<Option<AVFrame>, i32> {
        if get_bits1(gb) != 0 {
            // packet type is not audio
            return Err(AVERROR_INVALIDDATA);
        }
        let mode_number = if self.modes.len() == 1 {
            0usize
        } else {
            let m = get_bits(gb, ilog(self.modes.len() as u32 - 1)) as usize;
            if m >= self.modes.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            m
        };
        self.mode_number = mode_number;
        let mapping_idx = self.modes[mode_number].mapping as usize;
        let blockflag = self.modes[mode_number].blockflag as usize;
        let blocksize = self.blocksize[blockflag];
        let vlen = blocksize / 2;
        let channels = self.channels;

        let mut previous_window = self.previous_window;
        if blockflag != 0 {
            let code = get_bits(gb, 2);
            if previous_window < 0 {
                previous_window = (code >> 1) as i32;
            }
        } else if previous_window < 0 {
            previous_window = 0;
        }
        let prev = previous_window as usize;

        for v in self.channel_residues.iter_mut().take(channels * vlen) {
            *v = 0.0;
        }
        // Upstream floor_ptr is the output frame plane, sized for the largest
        // block; overlap-add may write up to blocksize[1]/2 samples when the
        // previous block was longer than the current one.
        let max_vlen = self.blocksize[1] / 2;
        let mut floor_buf: Vec<Vec<f32>> = vec![vec![0f32; max_vlen]; channels];

        // ---- floor ----
        let mut no_residue = [0u8; 255];
        for i in 0..channels {
            let fi = if self.mappings[mapping_idx].submaps > 1 {
                self.mappings[mapping_idx].submap_floor[self.mappings[mapping_idx].mux[i] as usize]
                    as usize
            } else {
                self.mappings[mapping_idx].submap_floor[0] as usize
            };
            let r = {
                let codebooks = &self.codebooks;
                self.floors[fi].decode(gb, codebooks, blockflag, &mut floor_buf[i])?
            };
            no_residue[i] = r as u8;
        }

        // ---- nonzero vector propagate ----
        let mapping = &self.mappings[mapping_idx];
        for i in (0..mapping.coupling_steps as usize).rev() {
            let mag = mapping.magnitude[i] as usize;
            let ang = mapping.angle[i] as usize;
            if no_residue[mag] & no_residue[ang] == 0 {
                no_residue[mag] = 0;
                no_residue[ang] = 0;
            }
        }

        // ---- residue ----
        let mut res_chan = [0u8; 255];
        let mut do_not_decode = [0u8; 255];
        let mut res_num = 0usize;
        let mut ch_left = channels;
        let mut ch_res_ptr = 0usize;
        for i in 0..mapping.submaps as usize {
            let mut ch = 0usize;
            for j in 0..channels {
                if mapping.submaps == 1 || i == mapping.mux[j] as usize {
                    res_chan[j] = res_num as u8;
                    do_not_decode[ch] = if no_residue[j] != 0 { 1 } else { 0 };
                    ch += 1;
                    res_num += 1;
                }
            }
            let ri = mapping.submap_residue[i] as usize;
            if ch_left < ch {
                return Err(AVERROR_INVALIDDATA);
            }
            if ch > 0 {
                let codebooks = &self.codebooks;
                let residue = &mut self.residues[ri];
                residue_decode(
                    gb,
                    codebooks,
                    residue,
                    ch,
                    &mut do_not_decode,
                    &mut self.channel_residues[ch_res_ptr..],
                    vlen,
                    ch_left,
                )?;
            }
            ch_res_ptr += ch * vlen;
            ch_left -= ch;
        }
        if ch_left > 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        // ---- inverse coupling ----
        for i in (0..mapping.coupling_steps as usize).rev() {
            let mag = res_chan[mapping.magnitude[i] as usize] as usize;
            let ang = res_chan[mapping.angle[i] as usize] as usize;
            inverse_coupling(&mut self.channel_residues, mag * vlen, ang * vlen, vlen);
        }

        // ---- dot product + IMDCT ----
        for j in (0..channels).rev() {
            let off = res_chan[j] as usize * vlen;
            if no_residue[j] != 0 {
                for v in &mut self.channel_residues[off..off + vlen] {
                    *v = 0.0;
                }
                continue;
            }
            let mut input = vec![0f32; vlen];
            for i in 0..vlen {
                input[i] = floor_buf[j][i] * self.channel_residues[off + i];
            }
            let mut out = vec![0f32; vlen];
            imdct(&input, &mut out, -1.0);
            self.channel_residues[off..off + vlen].copy_from_slice(&out);
        }

        // ---- overlap/add ----
        let retlen = (blocksize + self.blocksize[prev]) / 4;
        let bs0 = self.blocksize[0];
        let bs1 = self.blocksize[1];
        for j in 0..channels {
            let res_off = res_chan[j] as usize * vlen;
            let saved_off = j * bs1 / 4;
            let win = &self.win[(blockflag & prev) & 1];
            if blockflag == prev {
                vector_fmul_window(
                    &mut floor_buf[j],
                    0,
                    &self.saved,
                    saved_off,
                    &self.channel_residues[res_off..res_off + vlen],
                    win,
                    blocksize / 4,
                );
            } else if blockflag > prev {
                vector_fmul_window(
                    &mut floor_buf[j],
                    0,
                    &self.saved,
                    saved_off,
                    &self.channel_residues[res_off..res_off + vlen],
                    win,
                    bs0 / 4,
                );
                let n = (bs1 - bs0) / 4;
                for i in 0..n {
                    floor_buf[j][bs0 / 2 + i] = self.channel_residues[res_off + bs0 / 4 + i];
                }
            } else {
                let n = (bs1 - bs0) / 4;
                for i in 0..n {
                    floor_buf[j][i] = self.saved[saved_off + i];
                }
                vector_fmul_window(
                    &mut floor_buf[j],
                    n,
                    &self.saved,
                    saved_off + n,
                    &self.channel_residues[res_off..res_off + vlen],
                    win,
                    bs0 / 4,
                );
            }
            let n = blocksize / 4;
            for i in 0..n {
                self.saved[saved_off + i] = self.channel_residues[res_off + blocksize / 4 + i];
            }
        }
        self.previous_window = blockflag as i32;
        if !self.first_frame {
            self.first_frame = true;
        }

        Ok(Some(self.make_frame(&floor_buf, retlen, pts)))
    }

    fn make_frame(&self, floor_buf: &[Vec<f32>], len: usize, pts: i64) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.format = AV_SAMPLE_FMT_FLTP;
        frame.nb_samples = len as i32;
        frame.sample_rate = self.sample_rate as i32;
        frame.channels = self.channels as i32;
        frame.pts = pts;
        frame.time_base = AVRational::new(1, self.sample_rate as i32);
        for i in 0..self.channels {
            let ch = if self.channels <= 8 {
                tables::FF_VORBIS_CHANNEL_LAYOUT_OFFSETS[self.channels - 1][i] as usize
            } else {
                i
            };
            let plane = &floor_buf[ch];
            let mut bytes = Vec::with_capacity(len * 4);
            for v in plane.iter().take(len) {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.data_offset[i] = 0;
            frame.linesize[i] = (len * 4) as i32;
        }
        frame
    }
}

// ---------------------------------------------------------------------------
// floor decode
// ---------------------------------------------------------------------------

impl Floor {
    /// Returns 1 for "channel unused / no residue", 0 when a vector was
    /// produced, negative error otherwise (upstream convention).
    fn decode(
        &mut self,
        gb: &mut GetBitContext,
        codebooks: &[Codebook],
        blockflag: usize,
        out: &mut [f32],
    ) -> Result<i32, i32> {
        match self {
            Floor::T0(f) => f.decode(gb, codebooks, blockflag, out),
            Floor::T1(f) => f.decode(gb, codebooks, out),
        }
    }
}

impl Floor1 {
    fn decode(
        &mut self,
        gb: &mut GetBitContext,
        codebooks: &[Codebook],
        out: &mut [f32],
    ) -> Result<i32, i32> {
        let range_v = [256u32, 128, 86, 64];
        let range = range_v[(self.multiplier - 1) as usize];
        let mut floor1_y = [0u16; 258];
        let mut floor1_y_final = [0u16; 258];
        let mut floor1_flag = [0i32; 258];

        if get_bits1(gb) == 0 {
            return Ok(1);
        }
        floor1_y[0] = get_bits(gb, ilog(range - 1)) as u16;
        floor1_y[1] = get_bits(gb, ilog(range - 1)) as u16;
        let mut offset = 2usize;
        for i in 0..self.partitions as usize {
            let partition_class = self.partition_class[i] as usize;
            let cdim = self.class_dimensions[partition_class] as usize;
            let cbits = self.class_subclasses[partition_class] as i32;
            let csub = (1u32 << cbits) - 1;
            let mut cval = 0i32;
            if cbits != 0 {
                cval = codebooks[self.class_masterbook[partition_class] as usize]
                    .vlc
                    .decode(gb);
            }
            for j in 0..cdim {
                let book = self.subclass_books[partition_class][(cval as u32 & csub) as usize];
                cval >>= cbits;
                if book > -1 {
                    let v = codebooks[book as usize].vlc.decode(gb);
                    if v < 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    if offset + j < floor1_y.len() {
                        floor1_y[offset + j] = v as u16;
                    }
                } else if offset + j < floor1_y.len() {
                    floor1_y[offset + j] = 0;
                }
            }
            offset += cdim;
        }

        floor1_flag[0] = 1;
        floor1_flag[1] = 1;
        floor1_y_final[0] = floor1_y[0];
        floor1_y_final[1] = floor1_y[1];
        for i in 2..self.x_list_dim {
            let low_neigh_offs = self.list[i].low as usize;
            let high_neigh_offs = self.list[i].high as usize;
            let dy = floor1_y_final[high_neigh_offs] as i32 - floor1_y_final[low_neigh_offs] as i32;
            let adx = self.list[high_neigh_offs].x as i32 - self.list[low_neigh_offs].x as i32;
            let ady = dy.abs();
            let err = ady * (self.list[i].x as i32 - self.list[low_neigh_offs].x as i32);
            let off = if adx != 0 { err / adx } else { 0 };
            let predicted = if dy < 0 {
                floor1_y_final[low_neigh_offs] as i32 - off
            } else {
                floor1_y_final[low_neigh_offs] as i32 + off
            };
            let val = floor1_y[i] as i32;
            let highroom = range as i32 - predicted;
            let lowroom = predicted;
            let room = if highroom < lowroom {
                highroom * 2
            } else {
                lowroom * 2
            };
            if val != 0 {
                floor1_flag[low_neigh_offs] = 1;
                floor1_flag[high_neigh_offs] = 1;
                floor1_flag[i] = 1;
                if val >= room {
                    floor1_y_final[i] = if highroom > lowroom {
                        av_clip_uint16(val - lowroom + predicted)
                    } else {
                        av_clip_uint16(predicted - val + highroom - 1)
                    };
                } else if val & 1 != 0 {
                    floor1_y_final[i] = av_clip_uint16(predicted - (val + 1) / 2);
                } else {
                    floor1_y_final[i] = av_clip_uint16(predicted + val / 2);
                }
            } else {
                floor1_flag[i] = 0;
                floor1_y_final[i] = av_clip_uint16(predicted);
            }
        }

        render_floor1_list(
            &self.list,
            self.x_list_dim,
            &floor1_y_final,
            &floor1_flag,
            self.multiplier as i32,
            out,
            self.list[1].x as usize,
        );
        Ok(0)
    }
}

impl Floor0 {
    fn decode(
        &mut self,
        gb: &mut GetBitContext,
        codebooks: &[Codebook],
        blockflag: usize,
        out: &mut [f32],
    ) -> Result<i32, i32> {
        if self.amplitude_bits == 0 {
            return Ok(1);
        }
        let amplitude = get_bits64(gb, self.amplitude_bits as i32);
        if amplitude == 0 {
            return Ok(1);
        }
        let mut last = 0f32;
        let mut lsp_len = 0usize;
        let mut book_idx = get_bits(gb, ilog(self.num_books)) as usize;
        if book_idx >= self.num_books as usize {
            book_idx = 0;
        }
        let codebook = &codebooks[self.book_list[book_idx] as usize];
        if codebook.codevectors.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        while lsp_len < self.order as usize {
            let vec_off = codebook.vlc.decode(gb);
            if vec_off < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let vec_off = vec_off as usize * codebook.dimensions as usize;
            let dim = codebook.dimensions as usize;
            for idx in 0..dim {
                self.lsp[lsp_len + idx] = codebook
                    .codevectors
                    .get(vec_off + idx)
                    .copied()
                    .unwrap_or(0.0)
                    + last;
            }
            last = self.lsp[lsp_len + dim - 1];
            lsp_len += dim;
        }

        let order = self.order as usize;
        // C: float wstep = M_PI / bark_map_size; (double division, rounded)
        let wstep = (std::f64::consts::PI / self.bark_map_size as f64) as f32;
        for v in self.lsp.iter_mut().take(order) {
            // C: lsp[i] = 2.0f * cos(lsp[i]); (cos is double)
            *v = (2.0 * (*v as f64).cos()) as f32;
        }
        let map = &self.map[blockflag];
        let map_size = self.map_size[blockflag];
        let mut i = 0usize;
        while i < map_size {
            let iter_cond = map[i];
            let mut p = 0.5f32;
            let mut q = 0.5f32;
            // C: 2.0f * cos(wstep * iter_cond) - the product is f32,
            // cos is double, then rounded back to f32.
            let two_cos_w = (2.0 * ((wstep * iter_cond as f32) as f64).cos()) as f32;
            let mut j = 0usize;
            while j + 1 < order {
                q *= self.lsp[j] - two_cos_w;
                p *= self.lsp[j + 1] - two_cos_w;
                j += 2;
            }
            if j == order {
                p *= p * (2.0f32 - two_cos_w);
                q *= q * (2.0f32 + two_cos_w);
            } else {
                q *= two_cos_w - self.lsp[j];
                p *= p * (4.0f32 - two_cos_w * two_cos_w);
                q *= q;
            }
            if p + q == 0.0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let denom = ((1u64 << self.amplitude_bits) - 1) as f64 * ((p + q) as f64).sqrt();
            let qv = (((amplitude as f64 * self.amplitude_offset as f64) / denom)
                - self.amplitude_offset as f64)
                * 0.11512925f64;
            let qv = qv.exp() as f32;
            loop {
                if i < out.len() {
                    out[i] = qv;
                }
                i += 1;
                if i >= map.len() || map[i] != iter_cond {
                    break;
                }
            }
        }
        Ok(0)
    }
}

// ---------------------------------------------------------------------------
// floor1 helpers (vorbis.c)
// ---------------------------------------------------------------------------

/// `ff_vorbis_ready_floor1_list`.
fn ready_floor1_list(list: &mut [Floor1Entry]) -> Result<(), i32> {
    let values = list.len();
    if values < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    list[0].sort = 0;
    list[1].sort = 1;
    for i in 2..values {
        list[i].low = 0;
        list[i].high = 1;
        list[i].sort = i as u16;
        for j in 2..i {
            let tmp = list[j].x;
            if tmp < list[i].x {
                if tmp > list[list[i].low as usize].x {
                    list[i].low = j as u16;
                }
            } else if tmp < list[list[i].high as usize].x {
                list[i].high = j as u16;
            }
        }
    }
    for i in 0..values - 1 {
        for j in i + 1..values {
            if list[i].x == list[j].x {
                return Err(AVERROR_INVALIDDATA);
            }
            if list[list[i].sort as usize].x > list[list[j].sort as usize].x {
                let tmp = list[i].sort;
                list[i].sort = list[j].sort;
                list[j].sort = tmp;
            }
        }
    }
    Ok(())
}

fn render_line_unrolled(x0: i32, y0: i32, x1: i32, sy: i32, ady: i32, adx: i32, buf: &mut [f32]) {
    let mut err = -adx;
    let mut x = x0 - (x1 - 1);
    let base = (x1 - 1) as isize;
    let mut y = y0;
    loop {
        x += 1;
        if x >= 0 {
            break;
        }
        err += ady;
        let mut xx = x;
        if err >= 0 {
            err += ady - adx;
            y += sy;
            let idx = base + xx as isize;
            if idx >= 0 {
                if let Some(slot) = buf.get_mut(idx as usize) {
                    *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
                }
            }
            xx += 1;
        }
        let idx = base + xx as isize;
        if idx >= 0 {
            if let Some(slot) = buf.get_mut(idx as usize) {
                *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
            }
        }
        x = xx;
    }
    if x <= 0 {
        if err + ady >= 0 {
            y += sy;
        }
        let idx = base + x as isize;
        if idx >= 0 {
            if let Some(slot) = buf.get_mut(idx as usize) {
                *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
            }
        }
    }
}

fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, buf: &mut [f32]) {
    let dy = y1 - y0;
    let adx = x1 - x0;
    if adx <= 0 {
        if let Some(slot) = buf.get_mut(x0.max(0) as usize) {
            *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y0) as usize];
        }
        return;
    }
    let ady = dy.abs();
    let sy = if dy < 0 { -1 } else { 1 };
    if let Some(slot) = buf.get_mut(x0 as usize) {
        *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y0) as usize];
    }
    if ady * 2 <= adx {
        render_line_unrolled(x0, y0, x1, sy, ady, adx, buf);
    } else {
        let base = dy / adx;
        let mut x = x0;
        let mut y = y0;
        let mut err = -adx;
        let ady = ady - base.abs() * adx;
        loop {
            x += 1;
            if x >= x1 {
                break;
            }
            y += base;
            err += ady;
            if err >= 0 {
                err -= adx;
                y += sy;
            }
            if x >= 0 {
                if let Some(slot) = buf.get_mut(x as usize) {
                    *slot = tables::FF_VORBIS_FLOOR1_INVERSE_DB_TABLE[av_clip_uint8(y) as usize];
                }
            }
        }
    }
}

/// `ff_vorbis_floor1_render_list`.
fn render_floor1_list(
    list: &[Floor1Entry],
    values: usize,
    y_list: &[u16],
    flag: &[i32],
    multiplier: i32,
    out: &mut [f32],
    samples: usize,
) {
    if values == 0 {
        return;
    }
    let mut lx = 0i32;
    let mut ly = y_list[0] as i32 * multiplier;
    for i in 1..values {
        let pos = list[i].sort as usize;
        if pos < flag.len() && flag[pos] != 0 {
            let x1 = list[pos].x as i32;
            let y1 = y_list[pos] as i32 * multiplier;
            if lx < samples as i32 {
                render_line(lx, ly, x1.min(samples as i32), y1, out);
            }
            lx = x1;
            ly = y1;
        }
        if lx >= samples as i32 {
            break;
        }
    }
    if lx < samples as i32 {
        render_line(lx, ly, samples as i32, ly, out);
    }
}

// ---------------------------------------------------------------------------
// residue decode
// ---------------------------------------------------------------------------

fn setup_classifs(
    gb: &mut GetBitContext,
    codebooks: &[Codebook],
    vr: &mut Residue,
    do_not_decode: &[u8],
    ch_used: usize,
    partition_count: usize,
    ptns_to_read: usize,
) -> Result<(), i32> {
    let codebook = &codebooks[vr.classbook as usize];
    let c_p_c = codebook.dimensions as usize;
    let inverse_class = ff_inverse(vr.classifications);
    let mut p = 0usize;
    for j in 0..ch_used {
        if do_not_decode[j] == 0 {
            let mut temp = codebook.vlc.decode(gb);
            if temp < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if vr.classifications == 1 {
                let mut i = partition_count + c_p_c;
                while i > partition_count {
                    i -= 1;
                    if i < ptns_to_read {
                        vr.classifs[p + i] = 0;
                    }
                }
            } else {
                let mut i = partition_count + c_p_c;
                while i > partition_count {
                    i -= 1;
                    let temp2 = ((temp as u64 * inverse_class as u64) >> 32) as i32;
                    if i < ptns_to_read {
                        vr.classifs[p + i] = (temp - temp2 * vr.classifications as i32) as u8;
                    }
                    temp = temp2;
                }
            }
        }
        p += ptns_to_read;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn residue_decode(
    gb: &mut GetBitContext,
    codebooks: &[Codebook],
    vr: &mut Residue,
    ch: usize,
    do_not_decode: &mut [u8],
    vec: &mut [f32],
    vlen: usize,
    ch_left: usize,
) -> Result<(), i32> {
    match vr.type_ {
        0 => residue_decode_internal(gb, codebooks, vr, ch, do_not_decode, vec, vlen, ch_left, 0),
        1 => residue_decode_internal(gb, codebooks, vr, ch, do_not_decode, vec, vlen, ch_left, 1),
        2 => residue_decode_internal(gb, codebooks, vr, ch, do_not_decode, vec, vlen, ch_left, 2),
        _ => Err(AVERROR_INVALIDDATA),
    }
}

#[allow(clippy::too_many_arguments)]
fn residue_decode_internal(
    gb: &mut GetBitContext,
    codebooks: &[Codebook],
    vr: &mut Residue,
    ch: usize,
    do_not_decode: &mut [u8],
    vec: &mut [f32],
    vlen: usize,
    ch_left: usize,
    vr_type: i32,
) -> Result<(), i32> {
    let c_p_c = codebooks[vr.classbook as usize].dimensions as usize;
    let mut ptns_to_read = vr.ptns_to_read as i32;
    let mut libvorbis_bug = false;
    let mut max_output: u64 = (ch as u64 - 1) * vlen as u64;
    let ch_used: usize;
    if vr_type == 2 {
        for j in 1..ch {
            do_not_decode[0] &= do_not_decode[j];
        }
        if do_not_decode[0] != 0 {
            return Ok(());
        }
        ch_used = 1;
        max_output += (vr.end / ch as u32) as u64;
    } else {
        ch_used = ch;
        max_output += vr.end as u64;
    }
    if max_output > ch_left as u64 * vlen as u64 {
        if max_output
            <= ch_left as u64 * vlen as u64
                + (vr.partition_size as u64 * ch_used as u64 / ch as u64)
        {
            ptns_to_read -= 1;
            libvorbis_bug = true;
        } else {
            return Err(AVERROR_INVALIDDATA);
        }
    }
    // C keeps a signed int: after the decrement above it may be -1, and every
    // subsequent loop comparison then does nothing. Clamp for safe indexing.
    let ptns_to_read = ptns_to_read.max(0) as usize;

    for pass in 0..=vr.maxpass as usize {
        let mut voffset = vr.begin as usize;
        let mut partition_count = 0usize;
        while partition_count < ptns_to_read {
            if pass == 0 {
                setup_classifs(
                    gb,
                    codebooks,
                    vr,
                    do_not_decode,
                    ch_used,
                    partition_count,
                    ptns_to_read,
                )?;
            }
            let mut i = 0usize;
            while i < c_p_c && partition_count < ptns_to_read {
                let mut j_times_ptns_to_read = 0usize;
                for j in 0..ch_used {
                    if do_not_decode[j] == 0 {
                        let vqclass = vr.classifs[j_times_ptns_to_read + partition_count] as usize;
                        let vqbook = vr.books[vqclass][pass];
                        if vqbook >= 0 && !codebooks[vqbook as usize].codevectors.is_empty() {
                            let codebook = &codebooks[vqbook as usize];
                            let dim = codebook.dimensions as usize;
                            let step = fastdiv(vr.partition_size << 1, (dim as u32) << 1) as usize;
                            if gb.bits_left() < 0 {
                                return Ok(());
                            }
                            match vr_type {
                                0 => {
                                    let voffs = voffset + j * vlen;
                                    for k in 0..step {
                                        let coffs = codebook.vlc.decode(gb);
                                        if coffs < 0 {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        let coffs = coffs as usize * dim;
                                        for l in 0..dim {
                                            let idx = voffs + k + l * step;
                                            if let Some(v) = vec.get_mut(idx) {
                                                *v += codebook
                                                    .codevectors
                                                    .get(coffs + l)
                                                    .copied()
                                                    .unwrap_or(0.0);
                                            }
                                        }
                                    }
                                }
                                1 => {
                                    let mut voffs = voffset + j * vlen;
                                    for _k in 0..step {
                                        let coffs = codebook.vlc.decode(gb);
                                        if coffs < 0 {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        let coffs = coffs as usize * dim;
                                        for l in 0..dim {
                                            if let Some(v) = vec.get_mut(voffs) {
                                                *v += codebook
                                                    .codevectors
                                                    .get(coffs + l)
                                                    .copied()
                                                    .unwrap_or(0.0);
                                            }
                                            voffs += 1;
                                        }
                                    }
                                }
                                2 if ch == 2 && (voffset & 1) == 0 && (dim & 1) == 0 => {
                                    // most frequent case optimized
                                    let mut voffs = voffset >> 1;
                                    if dim == 2 {
                                        for k in 0..step {
                                            let coffs = codebook.vlc.decode(gb);
                                            if coffs < 0 {
                                                return Err(AVERROR_INVALIDDATA);
                                            }
                                            let coffs = coffs as usize * 2;
                                            if let Some(v) = vec.get_mut(voffs + k) {
                                                *v += codebook.codevectors[coffs];
                                            }
                                            if let Some(v) = vec.get_mut(voffs + k + vlen) {
                                                *v += codebook.codevectors[coffs + 1];
                                            }
                                        }
                                    } else if dim == 4 {
                                        for _k in 0..step {
                                            let coffs = codebook.vlc.decode(gb);
                                            if coffs < 0 {
                                                return Err(AVERROR_INVALIDDATA);
                                            }
                                            let coffs = coffs as usize * 4;
                                            if let Some(v) = vec.get_mut(voffs) {
                                                *v += codebook.codevectors[coffs];
                                            }
                                            if let Some(v) = vec.get_mut(voffs + 1) {
                                                *v += codebook.codevectors[coffs + 2];
                                            }
                                            if let Some(v) = vec.get_mut(voffs + vlen) {
                                                *v += codebook.codevectors[coffs + 1];
                                            }
                                            if let Some(v) = vec.get_mut(voffs + vlen + 1) {
                                                *v += codebook.codevectors[coffs + 3];
                                            }
                                            voffs += 2;
                                        }
                                    } else {
                                        for _k in 0..step {
                                            let coffs = codebook.vlc.decode(gb);
                                            if coffs < 0 {
                                                return Err(AVERROR_INVALIDDATA);
                                            }
                                            let coffs = coffs as usize * dim;
                                            let mut l = 0usize;
                                            while l < dim {
                                                if let Some(v) = vec.get_mut(voffs) {
                                                    *v += codebook.codevectors[coffs + l];
                                                }
                                                if let Some(v) = vec.get_mut(voffs + vlen) {
                                                    *v += codebook.codevectors[coffs + l + 1];
                                                }
                                                voffs += 1;
                                                l += 2;
                                            }
                                        }
                                    }
                                }
                                2 => {
                                    let mut voffs_div = if ch == 1 {
                                        voffset
                                    } else {
                                        fastdiv(voffset as u32, ch as u32) as usize
                                    };
                                    let mut voffs_mod = voffset - voffs_div * ch;
                                    for _k in 0..step {
                                        let coffs = codebook.vlc.decode(gb);
                                        if coffs < 0 {
                                            return Err(AVERROR_INVALIDDATA);
                                        }
                                        let coffs = coffs as usize * dim;
                                        for l in 0..dim {
                                            let idx = voffs_div + voffs_mod * vlen;
                                            if let Some(v) = vec.get_mut(idx) {
                                                *v += codebook.codevectors[coffs + l];
                                            }
                                            voffs_mod += 1;
                                            if voffs_mod == ch {
                                                voffs_div += 1;
                                                voffs_mod = 0;
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    j_times_ptns_to_read += ptns_to_read;
                }
                partition_count += 1;
                voffset += vr.partition_size as usize;
                i += 1;
            }
        }
        if libvorbis_bug && pass == 0 {
            for j in 0..ch_used {
                if do_not_decode[j] == 0 {
                    let _ = codebooks[vr.classbook as usize].vlc.decode(gb);
                }
            }
        }
    }
    Ok(())
}

/// `vorbis_inverse_coupling` (vorbisdsp.c).
fn inverse_coupling(buf: &mut [f32], mag_off: usize, ang_off: usize, len: usize) {
    for i in 0..len {
        let angi = buf.get(ang_off + i).copied().unwrap_or(0.0);
        let magi = buf.get(mag_off + i).copied().unwrap_or(0.0);
        if magi > 0.0 {
            if angi > 0.0 {
                if let Some(v) = buf.get_mut(ang_off + i) {
                    *v = magi - angi;
                }
            } else {
                if let Some(v) = buf.get_mut(ang_off + i) {
                    *v = magi;
                }
                if let Some(v) = buf.get_mut(mag_off + i) {
                    *v = magi + angi;
                }
            }
        } else if angi > 0.0 {
            if let Some(v) = buf.get_mut(ang_off + i) {
                *v = magi + angi;
            }
        } else {
            if let Some(v) = buf.get_mut(ang_off + i) {
                *v = magi;
            }
            if let Some(v) = buf.get_mut(mag_off + i) {
                *v = magi - angi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MDCT / window / overlap helpers
// ---------------------------------------------------------------------------

/// Vorbis window slopes: `w[i] = sin(pi/2 * sin(pi*(i+0.5)/n)^2)`,
/// `i in 0..n/2` (upstream `ff_vorbis_vwin`, precomputed here).
fn vorbis_window(n: usize) -> Vec<f32> {
    let mut w = Vec::with_capacity(n / 2);
    for i in 0..n / 2 {
        let x = std::f64::consts::PI * (i as f64 + 0.5) / n as f64;
        w.push((std::f64::consts::FRAC_PI_2 * x.sin().powi(2)).sin() as f32);
    }
    w
}

/// Naive half-length inverse MDCT (tx_template.c `ff_tx_mdct_naive_inv`),
/// input and output both of length n, evaluated in f64.
fn imdct(input: &[f32], output: &mut [f32], scale: f64) {
    let n = input.len();
    let len = n / 2;
    if len == 0 || output.len() < n {
        return;
    }
    let len2 = n;
    let phase = std::f64::consts::PI / (4.0 * len2 as f64);
    for i in 0..len {
        let i_d = phase * (4.0 * len as f64 - 2.0 * i as f64 - 1.0);
        let i_u = phase * (3.0 * len2 as f64 + 2.0 * i as f64 + 1.0);
        let mut sum_d = 0f64;
        let mut sum_u = 0f64;
        for (j, &x) in input.iter().enumerate() {
            let a = (2 * j + 1) as f64;
            let val = x as f64;
            sum_d += (a * i_d).cos() * val;
            sum_u += (a * i_u).cos() * val;
        }
        output[i] = (sum_d * scale) as f32;
        output[i + len] = (-sum_u * scale) as f32;
    }
}

/// `vector_fmul_window` (float_dsp.c).
#[allow(clippy::too_many_arguments)]
fn vector_fmul_window(
    dst: &mut [f32],
    dst_off: usize,
    src0: &[f32],
    src0_off: usize,
    src1: &[f32],
    win: &[f32],
    len: usize,
) {
    for k in 0..len {
        let j = len - 1 - k;
        let s0 = src0.get(src0_off + k).copied().unwrap_or(0.0);
        let s1 = src1.get(j).copied().unwrap_or(0.0);
        // C advances `win` by len: wi = win[len + i] = win[k],
        // wj = win[len + j] = win[2*len - 1 - k].
        let wi = win.get(k).copied().unwrap_or(0.0);
        let wj = win.get(2 * len - 1 - k).copied().unwrap_or(0.0);
        if let Some(d) = dst.get_mut(dst_off + k) {
            *d = s0 * wj - s1 * wi;
        }
        if let Some(d) = dst.get_mut(dst_off + len + j) {
            *d = s0 * wi + s1 * wj;
        }
    }
}

// ---------------------------------------------------------------------------
// Xiph header splitting (libavcodec/xiph.c)
// ---------------------------------------------------------------------------

fn split_xiph_headers(extradata: &[u8]) -> Result<[&[u8]; 3], i32> {
    let size = extradata.len();
    if size >= 6 && u16::from_be_bytes([extradata[0], extradata[1]]) == 30 {
        let mut overall_len = 6usize;
        let mut p = 0usize;
        let mut starts = [0usize; 3];
        let mut lens = [0usize; 3];
        for i in 0..3 {
            if p + 2 > size {
                return Err(AVERROR_INVALIDDATA);
            }
            let hl = u16::from_be_bytes([extradata[p], extradata[p + 1]]) as usize;
            p += 2;
            starts[i] = p;
            lens[i] = hl;
            if overall_len > size.saturating_sub(hl) {
                return Err(AVERROR_INVALIDDATA);
            }
            overall_len += hl;
            p += hl;
        }
        Ok([
            extradata.get(starts[0]..starts[0] + lens[0]).unwrap_or(&[]),
            extradata.get(starts[1]..starts[1] + lens[1]).unwrap_or(&[]),
            extradata.get(starts[2]..starts[2] + lens[2]).unwrap_or(&[]),
        ])
    } else if size >= 3 && extradata[0] == 2 {
        let mut overall_len = 3usize;
        let mut p = 1usize;
        let mut lens = [0usize; 3];
        for l in lens.iter_mut().take(2) {
            let mut hl = 0usize;
            while overall_len < size && extradata.get(p).copied().unwrap_or(0) == 0xff {
                hl += 0xff;
                overall_len += 0x100;
                p += 1;
            }
            let last = extradata.get(p).copied().unwrap_or(0) as usize;
            hl += last;
            overall_len += last;
            p += 1;
            if overall_len > size {
                return Err(AVERROR_INVALIDDATA);
            }
            *l = hl;
        }
        lens[2] = size - overall_len;
        let h0 = extradata.get(p..p + lens[0]).unwrap_or(&[]);
        let h1 = extradata
            .get(p + lens[0]..p + lens[0] + lens[1])
            .unwrap_or(&[]);
        let h2 = extradata
            .get(p + lens[0] + lens[1]..p + lens[0] + lens[1] + lens[2])
            .unwrap_or(&[]);
        Ok([h0, h1, h2])
    } else {
        Err(AVERROR_INVALIDDATA)
    }
}

// ---------------------------------------------------------------------------
// public decoder
// ---------------------------------------------------------------------------

/// Vorbis I audio decoder (upstream `ff_vorbis_decoder`).
pub struct VorbisDecoder {
    ctx: Option<VorbisContext>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl VorbisDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: None,
            queue: VecDeque::new(),
            flushed: false,
        }
    }
}

impl Default for VorbisDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for VorbisDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let headers = split_xiph_headers(&par.extradata)?;
        let mut ctx = VorbisContext::new();
        {
            let mut gb = GetBitContext::init_get_bits(headers[0]);
            if get_bits(&mut gb, 8) != 1 {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.parse_id(&mut gb)?;
        }
        {
            let mut gb = GetBitContext::init_get_bits(headers[2]);
            if get_bits(&mut gb, 8) != 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            ctx.parse_setup(&mut gb)?;
        }
        self.ctx = Some(ctx);
        self.flushed = false;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        let pkt = match packet {
            None => {
                self.flushed = true;
                return Ok(());
            }
            Some(p) => p,
        };
        let data = pkt.data();
        if data.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let ctx = self.ctx.as_mut().ok_or(AVERROR_INVALIDDATA)?;

        // Header packets may appear mid-stream (chained Ogg): mirror
        // vorbis_decode_frame's handling.
        if data[0] == 1 && data.len() > 7 {
            ctx.reset_stream();
            let mut gb = GetBitContext::init_get_bits(&data[1..]);
            ctx.parse_id(&mut gb)?;
            return Ok(());
        }
        if data[0] == 3 && data.len() > 7 {
            return Ok(()); // comment header
        }
        if data[0] == 5
            && data.len() > 7
            && !ctx.channel_residues.is_empty()
            && ctx.modes.is_empty()
        {
            let mut gb = GetBitContext::init_get_bits(&data[1..]);
            ctx.parse_setup(&mut gb)?;
            return Ok(());
        }
        if !ctx.has_headers() {
            return Err(AVERROR_INVALIDDATA);
        }
        let pts = pkt.pts;
        let mut gb = GetBitContext::init_get_bits(data);
        if let Some(frame) = ctx.decode_audio_packet(&mut gb, pts)? {
            self.queue.push_back(frame);
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        if let Some(ctx) = self.ctx.as_mut() {
            for v in &mut ctx.saved {
                *v = 0.0;
            }
            ctx.previous_window = -1;
            ctx.first_frame = false;
        }
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_VORBIS
    }

    fn name(&self) -> &'static str {
        "vorbis"
    }
}

// ---------------------------------------------------------------------------
// unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn len2vlc_simple() {
        // lengths [1,1]: LSB-first codes 0 and 1 (complete tree).
        let bits = [1u8, 1];
        let mut codes = [0u32; 2];
        vorbis_len2vlc(&bits, &mut codes, 2).unwrap();
        assert_eq!(codes, [0, 1]);
        let vlc = VlcLe::build(8, &bits, &codes).unwrap();
        // stream LSB-first: code1 = bit 1, then code0 = bit 0
        let data = [0b0000_0001u8];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(vlc.decode(&mut gb), 1);
        assert_eq!(vlc.decode(&mut gb), 0);
    }

    #[test]
    fn vlc_multilevel() {
        // complete tree: 0 (len1), 10 (len2), 110 (len3), 111 (len3)
        let bits = [1u8, 2, 3, 3];
        let mut codes = [0u32; 4];
        vorbis_len2vlc(&bits, &mut codes, 4).unwrap();
        assert_eq!(codes, [0, 1, 3, 7]);
        let vlc = VlcLe::build(2, &bits, &codes).unwrap();
        // pack codes LSB-first: code0=0 len1, code1=1 len2, code2=3 len3, code3=7 len3
        let mut bits_out: Vec<bool> = Vec::new();
        for (v, n) in [(0u32, 1usize), (1, 2), (3, 3), (7, 3)] {
            for i in 0..n {
                bits_out.push(((v >> i) & 1) != 0);
            }
        }
        let mut data = vec![0u8; 2];
        for (i, b) in bits_out.iter().enumerate() {
            if *b {
                data[i / 8] |= 1 << (i % 8);
            }
        }
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(vlc.decode(&mut gb), 0);
        assert_eq!(vlc.decode(&mut gb), 1);
        assert_eq!(vlc.decode(&mut gb), 2);
        assert_eq!(vlc.decode(&mut gb), 3);
    }

    #[test]
    fn window_matches_upstream_first_values() {
        let w = vorbis_window(64);
        assert_eq!(w.len(), 32);
        let expect = [0.0009460463f32, 0.0085006468, 0.0235352254, 0.0458950567];
        for (a, b) in w.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    fn lace(n: usize, out: &mut Vec<u8>) {
        let mut n = n;
        while n >= 255 {
            out.push(255);
            n -= 255;
        }
        out.push(n as u8);
    }

    #[test]
    fn xiph_header_split_both_forms() {
        let h0 = vec![1u8; 300];
        let h1 = vec![3u8; 10];
        let h2 = vec![5u8; 7];

        // 0x02 lacing form (Ogg / Matroska codec private).
        let mut ex = vec![2u8];
        lace(h0.len(), &mut ex);
        lace(h1.len(), &mut ex);
        ex.extend_from_slice(&h0);
        ex.extend_from_slice(&h1);
        ex.extend_from_slice(&h2);
        let [a, b, c] = split_xiph_headers(&ex).unwrap();
        assert_eq!(a, &h0[..]);
        assert_eq!(b, &h1[..]);
        assert_eq!(c, &h2[..]);

        // 16-bit big-endian length form (first_header_size == 30):
        // upstream layout interleaves [len][header] triples.
        let mut ex = Vec::new();
        ex.extend_from_slice(&30u16.to_be_bytes());
        ex.extend_from_slice(&h0[..30]);
        ex.extend_from_slice(&(h1.len() as u16).to_be_bytes());
        ex.extend_from_slice(&h1);
        ex.extend_from_slice(&(h2.len() as u16).to_be_bytes());
        ex.extend_from_slice(&h2);
        let [a, b, c] = split_xiph_headers(&ex).unwrap();
        assert_eq!(a, &h0[..30]);
        assert_eq!(b, &h1[..]);
        assert_eq!(c, &h2[..]);

        // Truncated / unknown extradata is rejected without panicking.
        assert!(split_xiph_headers(&[2, 0xff]).is_err());
        assert!(split_xiph_headers(&[0, 0]).is_err());
    }
}
