//! `libavcodec/hashtable.c` - literal port of the fixed-size Robin Hood
//! open-addressing hash table.
//!
//! The C context stores a flexible `swapbuf[]` after the struct; the Rust
//! struct keeps it as a `Vec<u8>` of the same `2 * (key_size + val_size)`
//! bytes. Table bytes are manipulated exactly like C (`size_t` PSL header
//! written with native endianness, key and value copied verbatim).
//!
//! # Documented limits
//!
//! * The `sizeof(FFHashtableContext)` term of the allocation overflow check
//!   uses the C layout size (`7 * sizeof(size_t)`: five `size_t` fields and
//!   two pointers) rather than `size_of` of the Rust struct.
//! * Allocation failures are reported as error codes instead of `NULL`;
//!   Rust `Vec` allocation is done through `try_reserve` so an oversized
//!   request returns `AVERROR(ENOMEM)` instead of aborting.
//!
//! # Traps
//!
//! * `max_entries == 0` is undefined in C (`% 0`); the port keeps the same
//!   precondition (`hash_key` debug-asserts). Always pass a positive size.
//! * `ff_hashtable_set` starts probing at `hash % max_entries` but
//!   pre-increments before the first probe, so the home slot itself is only
//!   visited at the end of the wrap-around.
//! * `ff_hashtable_get`/`delete` stop as soon as a PSL smaller than the probe
//!   distance is seen; `set` keeps the displaced entry and continues.

use rustmpeg_util::crc::{av_crc, av_crc_get_table, AvCrcId};
use rustmpeg_util::error::AVERROR_BUG;

/// `AVERROR(ERANGE)` (POSIX ERANGE = 34).
pub const AVERROR_ERANGE: i32 = -34;
/// `AVERROR(ENOMEM)` (POSIX ENOMEM = 12).
pub const AVERROR_ENOMEM: i32 = -12;

/// `FFHashtableContext`.
pub struct FFHashtableContext {
    key_size: usize,
    val_size: usize,
    entry_size: usize,
    max_entries: usize,
    nb_entries: usize,
    crc: &'static [u32; 1024],
    table: Vec<u8>,
    swapbuf: Vec<u8>,
}

#[inline]
fn entry_psl(entry: &[u8]) -> usize {
    let n = std::mem::size_of::<usize>();
    let mut word = [0u8; std::mem::size_of::<usize>()];
    word.copy_from_slice(&entry[..n]);
    usize::from_ne_bytes(word)
}

#[inline]
fn set_entry_psl(entry: &mut [u8], psl: usize) {
    let bytes = psl.to_ne_bytes();
    entry[..bytes.len()].copy_from_slice(&bytes);
}

#[inline]
fn align_up(x: usize, a: usize) -> usize {
    // FFALIGN for the power-of-two alignment of size_t.
    (x + a - 1) & !(a - 1)
}

impl FFHashtableContext {
    /// C `ctx->nb_entries` (Rust-only accessor for tests/introspection).
    #[must_use]
    pub fn nb_entries(&self) -> usize {
        self.nb_entries
    }

    /// C `ctx->max_entries` (Rust-only accessor).
    #[must_use]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// `hash_key()`: CRC-32/IEEE of the key modulo the table size.
    fn hash_key(&self, key: &[u8]) -> usize {
        debug_assert!(self.max_entries > 0, "C divides by zero for max_entries == 0");
        (av_crc(self.crc, 0, &key[..self.key_size]) as usize) % self.max_entries
    }

    fn entry(&self, index: usize) -> &[u8] {
        &self.table[index * self.entry_size..(index + 1) * self.entry_size]
    }

    fn entry_mut(&mut self, index: usize) -> &mut [u8] {
        let es = self.entry_size;
        &mut self.table[index * es..(index + 1) * es]
    }

    /// `KEYS_EQUAL(entry, key)`.
    fn keys_equal(&self, entry: &[u8], key: &[u8]) -> bool {
        let key_ptr = &entry[std::mem::size_of::<usize>()..][..self.key_size];
        key_ptr == &key[..self.key_size]
    }
}

/// `ff_hashtable_alloc()`.
///
/// Returns 0 on success (storing the context in `ctx`), otherwise
/// `AVERROR(ERANGE)`, `AVERROR_BUG` or `AVERROR(ENOMEM)`.
pub fn ff_hashtable_alloc(
    ctx: &mut Option<FFHashtableContext>,
    key_size: usize,
    val_size: usize,
    max_entries: usize,
) -> i32 {
    let align = std::mem::align_of::<usize>();
    let word = std::mem::size_of::<usize>();
    let keyval_size = key_size.wrapping_add(val_size);

    // C: sizeof(FFHashtableContext) = 5 size_t + 2 pointers (flexible array
    // member contributes nothing).
    let c_ctx_size = 7 * word;
    let limit1 = usize::MAX - word - (align - 1);
    let limit2 = (usize::MAX - c_ctx_size) / 2;
    if keyval_size < key_size || keyval_size > limit1.min(limit2) {
        return AVERROR_ERANGE;
    }

    let Some(crc) = av_crc_get_table(AvCrcId::Crc32Ieee) else {
        return AVERROR_BUG;
    };

    let entry_size = align_up(word + keyval_size, align);
    let table_size = match max_entries.checked_mul(entry_size) {
        Some(n) => n,
        None => return AVERROR_ENOMEM,
    };
    let mut table = Vec::new();
    if table.try_reserve_exact(table_size).is_err() {
        return AVERROR_ENOMEM;
    }
    table.resize(table_size, 0);

    let mut swapbuf = Vec::new();
    if swapbuf.try_reserve_exact(2 * keyval_size).is_err() {
        return AVERROR_ENOMEM;
    }
    swapbuf.resize(2 * keyval_size, 0);

    *ctx = Some(FFHashtableContext {
        key_size,
        val_size,
        entry_size,
        max_entries,
        nb_entries: 0,
        crc,
        table,
        swapbuf,
    });
    0
}

/// `ff_hashtable_get()`: 1 if found (value copied to `val`), else 0.
pub fn ff_hashtable_get(ctx: &FFHashtableContext, key: &[u8], val: &mut [u8]) -> i32 {
    if ctx.nb_entries == 0 {
        return 0;
    }

    let hash = ctx.hash_key(key);

    for psl in 1..=ctx.max_entries {
        let wrapped_index = hash.wrapping_add(psl) % ctx.max_entries;
        let entry = ctx.entry(wrapped_index);
        if entry_psl(entry) < psl {
            // When PSL stops increasing it means there are no further
            // entries with the same key hash.
            return 0;
        }
        if ctx.keys_equal(entry, key) {
            let val_ptr = &entry[std::mem::size_of::<usize>() + ctx.key_size..];
            val[..ctx.val_size].copy_from_slice(&val_ptr[..ctx.val_size]);
            return 1;
        }
    }
    0
}

/// `ff_hashtable_set()`: 1 if written, 0 when the table is full.
pub fn ff_hashtable_set(ctx: &mut FFHashtableContext, key: &[u8], val: &[u8]) -> i32 {
    let mut swapping = false;
    let mut psl: usize = 1;
    // C keeps two rotating pointers into swapbuf; Rust models them as two
    // byte buffers and swaps their roles.
    let keyval_size = ctx.key_size + ctx.val_size;
    let mut set = ctx.swapbuf[..keyval_size].to_vec();
    let mut tmp = ctx.swapbuf[keyval_size..].to_vec();

    let hash = ctx.hash_key(key);
    let mut wrapped_index = hash % ctx.max_entries;

    set[..ctx.key_size].copy_from_slice(&key[..ctx.key_size]);
    set[ctx.key_size..].copy_from_slice(&val[..ctx.val_size]);

    for _ in 0..ctx.max_entries {
        wrapped_index += 1;
        if wrapped_index == ctx.max_entries {
            wrapped_index = 0;
        }
        // The key lives right after the PSL word.
        let entry_psl_val = entry_psl(ctx.entry(wrapped_index));
        let keys_equal = ctx.keys_equal(ctx.entry(wrapped_index), &set);
        if entry_psl_val == 0 || (!swapping && keys_equal) {
            if entry_psl_val == 0 {
                ctx.nb_entries += 1;
            }
            let key_off = std::mem::size_of::<usize>();
            let entry = ctx.entry_mut(wrapped_index);
            set_entry_psl(entry, psl);
            entry[key_off..key_off + keyval_size].copy_from_slice(&set);
            return 1;
        }
        if entry_psl_val < psl {
            // When PSL stops increasing it means there are no further
            // entries with the same key hash. We can only hope to find an
            // unoccupied entry.
            if ctx.nb_entries == ctx.max_entries {
                // The table is full so inserts are impossible.
                return 0;
            }
            // Robin Hood hash tables "steal from the rich" by minimizing
            // the PSL of the inserted entry.
            swapping = true;
            // set needs to swap with entry
            let key_off = std::mem::size_of::<usize>();
            let entry = ctx.entry_mut(wrapped_index);
            tmp.copy_from_slice(&entry[key_off..key_off + keyval_size]);
            entry[key_off..key_off + keyval_size].copy_from_slice(&set);
            std::mem::swap(&mut set, &mut tmp);
            let old_psl = entry_psl(entry);
            set_entry_psl(entry, psl);
            psl = old_psl;
        }
        psl += 1;
    }
    0
}

/// `ff_hashtable_delete()`: 1 if deleted, 0 if the key was not present.
pub fn ff_hashtable_delete(ctx: &mut FFHashtableContext, key: &[u8]) -> i32 {
    if ctx.nb_entries == 0 {
        return 0;
    }

    let hash = ctx.hash_key(key);
    let mut wrapped_index = hash % ctx.max_entries;

    let mut psl: usize = 1;
    while psl <= ctx.max_entries {
        wrapped_index += 1;
        if wrapped_index == ctx.max_entries {
            wrapped_index = 0;
        }
        if entry_psl(ctx.entry(wrapped_index)) < psl {
            // When PSL stops increasing it means there are no further
            // entries with the same key hash.
            return 0;
        }
        if ctx.keys_equal(ctx.entry(wrapped_index), key) {
            set_entry_psl(ctx.entry_mut(wrapped_index), 0);
            let mut entry_index = wrapped_index;
            // Shift each following entry that will benefit from a reduced
            // PSL.
            psl += 1;
            while psl <= ctx.max_entries {
                wrapped_index += 1;
                if wrapped_index == ctx.max_entries {
                    wrapped_index = 0;
                }
                let next_psl = entry_psl(ctx.entry(wrapped_index));
                if next_psl <= 1 {
                    break;
                }
                let next = ctx.entry(wrapped_index).to_vec();
                let entry = ctx.entry_mut(entry_index);
                entry.copy_from_slice(&next);
                let p = entry_psl(entry);
                set_entry_psl(entry, p - 1);
                set_entry_psl(ctx.entry_mut(wrapped_index), 0);
                entry_index = wrapped_index;
                psl += 1;
            }
            ctx.nb_entries -= 1;
            return 1;
        }
        psl += 1;
    }
    0
}

/// `ff_hashtable_clear()`.
pub fn ff_hashtable_clear(ctx: &mut FFHashtableContext) {
    ctx.table.fill(0);
    ctx.nb_entries = 0;
}

/// `ff_hashtable_freep()`.
pub fn ff_hashtable_freep(ctx: &mut Option<FFHashtableContext>) {
    *ctx = None;
}
