//! `mlz.c` - MLZ (LZ-style) dictionary decompression used by the DTS-HD XLL
//! decoder (`dca_xll.c`).
//!
//! Literal port of `libavcodec/mlz.c` / `mlz.h`. The bit reader is the shared
//! checked [`GetBitContext`]: `input_code()` assembles each code LSB-first from
//! `get_bits1()` calls, exactly like C.
//!
//! Oracle: `tests/mlz/goldens.txt` holds outputs of the real upstream C file
//! compiled with gcc, over random bit noise and structured code streams (see
//! `tests/oracle_audio_batch19.rs`).

use rustmpeg_bitstream::GetBitContext;

/// `CODE_UNSET`.
pub const CODE_UNSET: i32 = -1;
/// `CODE_BIT_INIT`.
pub const CODE_BIT_INIT: i32 = 9;
/// `DIC_INDEX_INIT`.
pub const DIC_INDEX_INIT: i32 = 512;
/// `DIC_INDEX_MAX`.
pub const DIC_INDEX_MAX: i32 = 32768;
/// `FLUSH_CODE`.
pub const FLUSH_CODE: u32 = 256;
/// `FREEZE_CODE`.
pub const FREEZE_CODE: u32 = 257;
/// `FIRST_CODE`.
pub const FIRST_CODE: i32 = 258;
/// `MAX_CODE`.
pub const MAX_CODE: i32 = 32767;
/// `TABLE_SIZE` (prime).
pub const TABLE_SIZE: usize = 35023;

/// `MLZDict`.
#[derive(Debug, Clone, Copy, Default)]
struct MlzDict {
    string_code: i32,
    parent_code: i32,
    char_code: i32,
    match_len: i32,
}

/// `MLZ`.
#[derive(Debug, Clone)]
pub struct Mlz {
    dic_code_bit: i32,
    current_dic_index_max: i32,
    bump_code: u32,
    flush_code: u32,
    next_code: i32,
    freeze_flag: i32,
    dict: Vec<MlzDict>,
}

impl Default for Mlz {
    fn default() -> Self {
        Self::new()
    }
}

impl Mlz {
    /// Allocate the (zeroed) dictionary; equivalent to `ff_mlz_init_dict()`
    /// minus the C `AVERROR(ENOMEM)` path.
    #[must_use]
    pub fn new() -> Self {
        let mut s = Self {
            dic_code_bit: 0,
            current_dic_index_max: 0,
            bump_code: 0,
            flush_code: 0,
            next_code: 0,
            freeze_flag: 0,
            dict: vec![MlzDict::default(); TABLE_SIZE],
        };
        s.init_dict();
        s
    }

    /// `ff_mlz_init_dict()` (the dictionary is already allocated).
    pub fn init_dict(&mut self) {
        self.flush_code = FLUSH_CODE;
        self.current_dic_index_max = DIC_INDEX_INIT;
        self.dic_code_bit = CODE_BIT_INIT;
        self.bump_code = DIC_INDEX_INIT as u32 - 1;
        self.next_code = FIRST_CODE;
        self.freeze_flag = 0;
    }

    /// `ff_mlz_flush_dict()`.
    pub fn flush_dict(&mut self) {
        for e in &mut self.dict {
            e.string_code = CODE_UNSET;
            e.parent_code = CODE_UNSET;
            e.match_len = 0;
        }
        self.current_dic_index_max = DIC_INDEX_INIT;
        self.dic_code_bit = CODE_BIT_INIT;
        self.bump_code = self.current_dic_index_max as u32 - 1;
        self.next_code = FIRST_CODE;
        self.freeze_flag = 0;
    }

    /// `ff_mlz_decompression()`: returns the number of bytes written to
    /// `buff` (at most `size`).
    pub fn decompression(
        &mut self,
        gb: &mut GetBitContext<'_>,
        size: usize,
        buff: &mut [u8],
    ) -> usize {
        // C requires the caller's buffer to hold `size` bytes; clamp instead of
        // indexing out of bounds so short buffers can never panic.
        let size = size.min(buff.len());
        let mut output_chars: usize = 0;
        let mut string_code: i32;
        let mut last_string_code: i32 = -1;
        let mut char_code: i32 = -1;

        while output_chars < size {
            string_code = input_code(gb, self.dic_code_bit);
            if string_code == FLUSH_CODE as i32 || string_code == MAX_CODE {
                self.flush_dict();
                char_code = -1;
                last_string_code = -1;
            } else if string_code == FREEZE_CODE as i32 {
                self.freeze_flag = 1;
            } else {
                // C `default:` arm; `break` in it exits the switch only, so the
                // arm is a labelled block and `break 'arm` skips the trailing
                // last_string_code update exactly like C.
                'arm: {
                    if string_code > self.current_dic_index_max {
                        return output_chars;
                    }
                    if string_code == self.bump_code as i32 {
                        self.dic_code_bit += 1;
                        self.current_dic_index_max *= 2;
                        self.bump_code = self.current_dic_index_max as u32 - 1;
                    } else {
                        if string_code >= self.next_code {
                            if string_code > self.next_code || last_string_code == CODE_UNSET {
                                return output_chars;
                            }
                            let ret = decode_string(
                                &self.dict,
                                &mut buff[output_chars..size],
                                last_string_code,
                                &mut char_code,
                            );
                            if ret > size - output_chars {
                                return output_chars;
                            }
                            output_chars += ret;
                            let ret = decode_string(
                                &self.dict,
                                &mut buff[output_chars..size],
                                char_code,
                                &mut char_code,
                            );
                            if ret > size - output_chars {
                                return output_chars;
                            }
                            output_chars += ret;
                            set_new_entry_dict(
                                &mut self.dict,
                                self.next_code,
                                last_string_code,
                                char_code,
                            );
                            if self.next_code >= TABLE_SIZE as i32 - 1 {
                                return output_chars;
                            }
                            self.next_code += 1;
                        } else {
                            let ret = decode_string(
                                &self.dict,
                                &mut buff[output_chars..size],
                                string_code,
                                &mut char_code,
                            );
                            if ret > size - output_chars {
                                return output_chars;
                            }
                            output_chars += ret;
                            if output_chars <= size && self.freeze_flag == 0 {
                                if last_string_code != -1 {
                                    set_new_entry_dict(
                                        &mut self.dict,
                                        self.next_code,
                                        last_string_code,
                                        char_code,
                                    );
                                    if self.next_code >= TABLE_SIZE as i32 - 1 {
                                        return output_chars;
                                    }
                                    self.next_code += 1;
                                }
                            } else {
                                break 'arm;
                            }
                        }
                        last_string_code = string_code;
                    }
                }
            }
        }
        output_chars
    }
}

/// `set_new_entry_dict()`.
fn set_new_entry_dict(dict: &mut [MlzDict], string_code: i32, parent_code: i32, char_code: i32) {
    let idx = string_code as usize;
    if idx >= dict.len() {
        return;
    }
    dict[idx].parent_code = parent_code;
    dict[idx].string_code = string_code;
    dict[idx].char_code = char_code;
    if parent_code < FIRST_CODE {
        dict[idx].match_len = 2;
    } else {
        let plen = dict.get(parent_code as usize).map_or(0, |e| e.match_len);
        dict[idx].match_len = plen + 1;
    }
}

/// `decode_string()`.
fn decode_string(
    dict: &[MlzDict],
    buff: &mut [u8],
    string_code: i32,
    first_char_code: &mut i32,
) -> usize {
    let bufsize = buff.len();
    let mut count: usize = 0;
    let mut current_code = string_code;
    *first_char_code = CODE_UNSET;

    while count < bufsize {
        if current_code == CODE_UNSET {
            return count;
        }
        if current_code < FIRST_CODE {
            *first_char_code = current_code;
            buff[0] = current_code as u8;
            count += 1;
            return count;
        }
        let Some(entry) = dict.get(current_code as usize) else {
            return count;
        };
        let mut offset = entry.match_len - 1;
        let tmp_code = entry.char_code;
        if offset as usize >= bufsize {
            return count;
        }
        buff[offset as usize] = tmp_code as u8;
        count += 1;

        current_code = entry.parent_code;
        if !(0..=DIC_INDEX_MAX - 1).contains(&current_code) {
            return count;
        }
        if current_code > FIRST_CODE {
            let Some(e) = dict.get(current_code as usize) else {
                return count;
            };
            let parent_code = e.parent_code;
            offset = e.match_len - 1;
            if !(0..=DIC_INDEX_MAX - 1).contains(&parent_code) {
                return count;
            }
            if offset > DIC_INDEX_MAX - 1 {
                return count;
            }
        }
    }
    count
}

/// `input_code()`: assemble a code LSB-first from single bits.
fn input_code(gb: &mut GetBitContext<'_>, len: i32) -> i32 {
    let mut tmp_code: i32 = 0;
    for i in 0..len.max(0) {
        tmp_code |= (gb.get_bits1() as i32) << i;
    }
    tmp_code
}

