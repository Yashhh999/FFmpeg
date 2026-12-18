//! Resolume DXV encoder - literal port of `libavcodec/dxvenc.c`, including
//! the Robin Hood open-addressing hash table it uses
//! (`libavcodec/hashtable.c`).
//!
//! The frame is DXT1-compressed with the shared texture compressor
//! ([`crate::texturedspenc`]), then a word-oriented LZ pass replaces repeated
//! 32-bit words with back-references. The output packet is byte-identical to
//! FFmpeg's for the same input frame.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_DXV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Encoder};
use rustmpeg_util::crc::{av_crc, av_crc_get_table, AvCrcId};
use rustmpeg_util::{AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

use crate::texturedspenc::{dxt1_block, Block};

/// `DXV_HEADER_LENGTH`.
const DXV_HEADER_LENGTH: usize = 12;
/// `DXV_FMT_DXT1` = MKBETAG('D','X','T','1').
const DXV_FMT_DXT1: u32 = 0x4458_5431;
/// `LOOKBACK_HT_ELEMS` / `LOOKBACK_WORDS`.
const LOOKBACK_HT_ELEMS: usize = 0x20202;
const LOOKBACK_WORDS: u32 = 0x20202;
/// `TEXTURE_BLOCK_W`/`H` from texturedsp.h.
const TEXTURE_BLOCK_W: usize = 4;
const TEXTURE_BLOCK_H: usize = 4;

fn dxv_align(x: i32) -> i32 {
    (x + 15) & !15
}

// ------------------------------------------------------------- hashtable

#[derive(Clone, Copy, Default)]
struct HashEntry {
    psl: usize,
    key: u64,
    val: u32,
}

/// `FFHashtableContext` (Robin Hood open addressing, key equality by bytes,
/// home slot = CRC-32/IEEE(key) % max_entries).
struct Hashtable {
    key_size: usize,
    max_entries: usize,
    nb_entries: usize,
    table: Vec<HashEntry>,
}

impl Hashtable {
    fn new(key_size: usize, max_entries: usize) -> Self {
        Self {
            key_size,
            max_entries,
            nb_entries: 0,
            table: vec![HashEntry::default(); max_entries],
        }
    }

    fn hash_key(&self, key: u64) -> usize {
        let crc = av_crc_get_table(AvCrcId::Crc32Ieee).expect("crc table");
        let bytes = key.to_le_bytes();
        av_crc(crc, 0, &bytes[..self.key_size]) as usize % self.max_entries
    }

    fn key_matches(&self, a: u64, b: u64) -> bool {
        if self.key_size == 8 {
            a == b
        } else {
            (a as u32) == (b as u32)
        }
    }

    /// `ff_hashtable_get()`.
    fn get(&self, key: u64, val: &mut u32) -> bool {
        if self.nb_entries == 0 {
            return false;
        }
        let hash = self.hash_key(key);
        for psl in 1..=self.max_entries {
            let wrapped_index = (hash + psl) % self.max_entries;
            let entry = &self.table[wrapped_index];
            if entry.psl < psl {
                return false;
            }
            if self.key_matches(entry.key, key) {
                *val = entry.val;
                return true;
            }
        }
        false
    }

    /// `ff_hashtable_set()`.
    fn set(&mut self, key: u64, val: u32) -> bool {
        let mut swapping = false;
        let mut psl = 1usize;
        let hash = self.hash_key(key);
        let mut wrapped_index = hash % self.max_entries;

        let mut set_key = key;
        let mut set_val = val;
        let key_size = self.key_size;
        let matches = |a: u64, b: u64| {
            if key_size == 8 {
                a == b
            } else {
                (a as u32) == (b as u32)
            }
        };

        for _ in 0..self.max_entries {
            wrapped_index += 1;
            if wrapped_index == self.max_entries {
                wrapped_index = 0;
            }
            let empty = self.table[wrapped_index].psl == 0;
            if empty || (!swapping && matches(self.table[wrapped_index].key, set_key)) {
                if empty {
                    self.nb_entries += 1;
                }
                let entry = &mut self.table[wrapped_index];
                entry.psl = psl;
                entry.key = set_key;
                entry.val = set_val;
                return true;
            }
            if self.table[wrapped_index].psl < psl {
                if self.nb_entries == self.max_entries {
                    return false;
                }
                swapping = true;
                let entry = &mut self.table[wrapped_index];
                std::mem::swap(&mut entry.key, &mut set_key);
                std::mem::swap(&mut entry.val, &mut set_val);
                std::mem::swap(&mut psl, &mut entry.psl);
            }
            psl += 1;
        }
        false
    }

    /// `ff_hashtable_delete()`.
    fn delete(&mut self, key: u64) -> bool {
        if self.nb_entries == 0 {
            return false;
        }
        let hash = self.hash_key(key);
        let mut wrapped_index = hash % self.max_entries;

        let mut psl = 1usize;
        while psl <= self.max_entries {
            wrapped_index += 1;
            if wrapped_index == self.max_entries {
                wrapped_index = 0;
            }
            if self.table[wrapped_index].psl < psl {
                return false;
            }
            if self.key_matches(self.table[wrapped_index].key, key) {
                let mut entry_idx = wrapped_index;
                self.table[entry_idx].psl = 0;
                psl += 1;
                while psl <= self.max_entries {
                    wrapped_index += 1;
                    if wrapped_index == self.max_entries {
                        wrapped_index = 0;
                    }
                    if self.table[wrapped_index].psl <= 1 {
                        break;
                    }
                    self.table[entry_idx] = self.table[wrapped_index];
                    self.table[entry_idx].psl -= 1;
                    self.table[wrapped_index].psl = 0;
                    entry_idx = wrapped_index;
                    psl += 1;
                }
                self.nb_entries -= 1;
                return true;
            }
            psl += 1;
        }
        false
    }

    fn clear(&mut self) {
        self.table.iter_mut().for_each(|e| *e = HashEntry::default());
        self.nb_entries = 0;
    }
}

// ---------------------------------------------------------------- encoder

/// `AV_RL32(tex + off)` with zero padding past the end.
fn word(tex: &[u8], off: usize) -> u32 {
    let mut v = 0u32;
    for i in 0..4 {
        v |= u32::from(tex.get(off + i).copied().unwrap_or(0)) << (8 * i);
    }
    v
}

fn key4(tex: &[u8], off: usize) -> u64 {
    u64::from(word(tex, off))
}

fn key8(tex: &[u8], off: usize) -> u64 {
    u64::from(word(tex, off)) | (u64::from(word(tex, off + 4)) << 32)
}

/// `PUSH_OP(2)` from `dxvenc.c`: emit one 2-bit opcode into the current
/// 32-bit checkpoint word (allocating a new word every 16 ops).
fn push_op(
    out: &mut Vec<u8>,
    state: &mut u32,
    value: &mut usize,
    max_size: usize,
    idx: u32,
) -> Result<(), i32> {
    const X: u32 = 2;
    if *state == 16 {
        if out.len() + 4 > max_size {
            return Err(AVERROR_INVALIDDATA);
        }
        *value = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        *state = 0;
    }
    let op: u32;
    if idx >= 0x102 * X {
        op = 3;
        out.extend_from_slice(&(((idx / X) - 0x102) as u16).to_le_bytes());
    } else if idx >= 2 * X {
        op = 2;
        out.push(((idx / X) - 2) as u8);
    } else if idx == X {
        op = 1;
    } else {
        op = 0;
    }
    let v = u32::from_le_bytes(out[*value..*value + 4].try_into().unwrap());
    let v = v | (op << (*state * 2));
    out[*value..*value + 4].copy_from_slice(&v.to_le_bytes());
    *state += 1;
    Ok(())
}

/// `dxv_compress_dxt1()`.
fn compress_dxt1(
    tex: &[u8],
    out: &mut Vec<u8>,
    max_size: usize,
    color_ht: &mut Hashtable,
    lut_ht: &mut Hashtable,
    combo_ht: &mut Hashtable,
) -> Result<(), i32> {
    let tex_size = tex.len();
    color_ht.clear();
    lut_ht.clear();
    combo_ht.clear();

    let mut pos: u32 = 0;
    combo_ht.set(key8(tex, 0), pos);
    out.extend_from_slice(&tex[0..4]);
    color_ht.set(key4(tex, 0), pos);
    pos += 1;
    out.extend_from_slice(&tex[4..8]);
    lut_ht.set(key4(tex, 4), pos);
    pos += 1;

    let mut state: u32 = 16;
    let mut value: usize = 0;

    while (pos as usize) + 2 <= tex_size / 4 {
        let mut prev_pos = 0u32;

        let combo_idx = if combo_ht.get(key8(tex, pos as usize * 4), &mut prev_pos) {
            pos - prev_pos
        } else {
            0
        };
        let mut idx = combo_idx;
        push_op(out, &mut state, &mut value, max_size, idx)?;

        if pos >= LOOKBACK_WORDS {
            let old_pos = pos - LOOKBACK_WORDS;
            if combo_ht.get(key8(tex, old_pos as usize * 4), &mut prev_pos)
                && prev_pos <= old_pos
            {
                combo_ht.delete(key8(tex, old_pos as usize * 4));
            }
        }
        combo_ht.set(key8(tex, pos as usize * 4), pos);

        if combo_idx == 0 {
            idx = if color_ht.get(key4(tex, pos as usize * 4), &mut prev_pos) {
                pos - prev_pos
            } else {
                0
            };
            push_op(out, &mut state, &mut value, max_size, idx)?;
            if idx == 0 {
                out.extend_from_slice(&word(tex, pos as usize * 4).to_le_bytes());
            }
        }
        if pos >= LOOKBACK_WORDS {
            let old_pos = pos - LOOKBACK_WORDS;
            if color_ht.get(key4(tex, old_pos as usize * 4), &mut prev_pos)
                && prev_pos <= old_pos
            {
                color_ht.delete(key4(tex, old_pos as usize * 4));
            }
        }
        color_ht.set(key4(tex, pos as usize * 4), pos);
        pos += 1;

        if combo_idx == 0 {
            idx = if lut_ht.get(key4(tex, pos as usize * 4), &mut prev_pos) {
                pos - prev_pos
            } else {
                0
            };
            push_op(out, &mut state, &mut value, max_size, idx)?;
            if idx == 0 {
                out.extend_from_slice(&word(tex, pos as usize * 4).to_le_bytes());
            }
        }
        if pos >= LOOKBACK_WORDS {
            let old_pos = pos - LOOKBACK_WORDS;
            if lut_ht.get(key4(tex, old_pos as usize * 4), &mut prev_pos)
                && prev_pos <= old_pos
            {
                lut_ht.delete(key4(tex, old_pos as usize * 4));
            }
        }
        lut_ht.set(key4(tex, pos as usize * 4), pos);
        pos += 1;
    }

    Ok(())
}

/// Resolume DXV encoder (DXT1 texture format only, like upstream).
pub struct DxvEncoder {
    width: i32,
    height: i32,
    format: i32,
    opened: bool,
    queue: VecDeque<AVPacket>,
    flushed: bool,
    color_ht: Hashtable,
    lut_ht: Hashtable,
    combo_ht: Hashtable,
}

impl Default for DxvEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DxvEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            format: DXV_FMT_DXT1 as i32,
            opened: false,
            queue: VecDeque::new(),
            flushed: false,
            color_ht: Hashtable::new(4, LOOKBACK_HT_ELEMS),
            lut_ht: Hashtable::new(4, LOOKBACK_HT_ELEMS),
            combo_ht: Hashtable::new(8, LOOKBACK_HT_ELEMS),
        }
    }

    /// `format` option (`dxt1` only, like upstream's option range).
    pub fn set_format(&mut self, format: i32) -> Result<(), i32> {
        if format != DXV_FMT_DXT1 as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.format = format;
        Ok(())
    }

    fn encode_frame(&mut self, frame: &AVFrame) -> Result<AVPacket, i32> {
        if frame.width != self.width || frame.height != self.height {
            return Err(AVERROR_INVALIDDATA);
        }
        const AV_PIX_FMT_RGBA: i32 = 26;
        if frame.format != AV_PIX_FMT_RGBA {
            return Err(AVERROR_INVALIDDATA);
        }
        let wi = self.width as usize;
        let hi = self.height as usize;
        let wa = dxv_align(self.width) as usize;
        let ha = dxv_align(self.height) as usize;

        // `av_image_alloc(..., DXV_ALIGN(w), DXV_ALIGN(h), pix_fmt, 1)` when the
        // dimensions are not aligned, with the frame copied in and the right /
        // bottom padding zeroed.
        let (safe, safe_stride);
        if wi != wa || hi != ha {
            let stride = wa * 4;
            let mut buf = vec![0u8; stride * ha];
            let plane = frame.plane(0);
            let src_stride = frame.linesize[0] as usize;
            for y in 0..hi {
                let n = wi * 4;
                if y * src_stride + n > plane.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                buf[y * stride..y * stride + n].copy_from_slice(&plane[y * src_stride..y * src_stride + n]);
            }
            safe = buf;
            safe_stride = stride;
        } else {
            safe = frame.plane(0).to_vec();
            safe_stride = frame.linesize[0] as usize;
        }
        if safe.len() < safe_stride * ha {
            return Err(AVERROR_INVALIDDATA);
        }

        let tex_size = wa / TEXTURE_BLOCK_W * ha / TEXTURE_BLOCK_H * 8;
        let mut tex = vec![0u8; tex_size];
        let w_block = wa / TEXTURE_BLOCK_W;
        let h_block = ha / TEXTURE_BLOCK_H;
        for y in 0..h_block {
            for x in 0..w_block {
                let base = (y * TEXTURE_BLOCK_H) as isize * safe_stride as isize
                    + (x * TEXTURE_BLOCK_W) as isize * 4;
                let block = Block::new(&safe, base, safe_stride as isize);
                let off = (y * w_block + x) * 8;
                dxt1_block(&mut tex[off..off + 8], &block);
            }
        }

        let max_size = DXV_HEADER_LENGTH + tex_size + (tex_size - 8).div_ceil(128) * 12;
        let mut out = Vec::with_capacity(max_size);
        out.extend_from_slice(&(self.format as u32).to_le_bytes());
        out.extend_from_slice(&[4, 0, 0, 0]);
        out.extend_from_slice(&0u32.to_le_bytes()); // compressed size, filled below

        compress_dxt1(
            &tex,
            &mut out,
            max_size,
            &mut self.color_ht,
            &mut self.lut_ht,
            &mut self.combo_ht,
        )?;

        let csize = (out.len() - DXV_HEADER_LENGTH) as u32;
        out[8..12].copy_from_slice(&csize.to_le_bytes());

        Ok(AVPacket::new(&out))
    }
}

impl Encoder for DxvEncoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let w = par.width;
        let h = par.height;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = w;
        self.height = h;
        self.opened = true;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&AVFrame>) -> Result<(), i32> {
        match frame {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(f) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pkt = self.encode_frame(f)?;
                self.queue.push_back(pkt);
                Ok(())
            }
        }
    }

    fn receive_packet(&mut self) -> Result<AVPacket, i32> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_DXV
    }

    fn name(&self) -> &'static str {
        "dxv"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Robin Hood probing must behave like a plain map: overwrites, collision
    /// chains, deletion with backward shifting and capacity exhaustion.
    #[test]
    fn hashtable_matches_map_model() {
        let max = 8usize;
        let mut ht = Hashtable::new(4, max);
        let mut model: HashMap<u64, u32> = HashMap::new();

        // Fill and overflow the table; a full table rejects inserts.
        let mut inserted = 0;
        for k in 0u64..16 {
            let ok = ht.set(k, k as u32 * 3);
            if model.len() < max {
                assert!(ok, "insert {k} should fit");
                model.insert(k, k as u32 * 3);
                inserted += 1;
            } else {
                assert!(!ok, "insert {k} should be rejected when full");
            }
        }
        assert_eq!(inserted, max);

        // Every stored key is found with its value.
        for (&k, &v) in &model {
            let mut got = 0;
            assert!(ht.get(k, &mut got), "get {k}");
            assert_eq!(got, v);
        }

        // Overwrite keeps the key count and updates the value.
        let first = *model.keys().next().unwrap();
        assert!(ht.set(first, 0xDEAD_BEEF));
        model.insert(first, 0xDEAD_BEEF);
        let mut got = 0;
        assert!(ht.get(first, &mut got));
        assert_eq!(got, 0xDEAD_BEEF);

        // Deleting one key shifts the rest of its probe cluster back.
        assert!(ht.delete(first));
        model.remove(&first);
        let mut got = 0;
        assert!(!ht.get(first, &mut got));
        for (&k, &v) in &model {
            assert!(ht.get(k, &mut got), "get {k} after delete");
            assert_eq!(got, v);
        }

        // A freed slot accepts a new key again.
        assert!(ht.set(100, 7));
        model.insert(100, 7);
        assert!(ht.get(100, &mut got));
        assert_eq!(got, 7);

        ht.clear();
        assert!(!ht.get(100, &mut got));
    }
}
