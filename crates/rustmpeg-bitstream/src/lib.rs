//! `rustmpeg-bitstream` — zero-copy bit/byte readers and writers.
//!
//! Ports of the `libavcodec/get_bits.h` / `put_bits.h` cache machines and
//! the Exp-Golomb readers in `golomb.h`, with upstream-exact checked-mode
//! clamping/zero-fill semantics. A two-level VLC decode (`vlc.rs`) lands
//! with the first codec wave; the table construction rules are documented
//! in `.rustmpeg/contexts/ctx_bitstream.md`.

#![forbid(unsafe_code)]

pub mod golomb;
pub mod inflate;
pub mod golomb_tables;
pub mod rangecoder;
pub mod reader;
pub mod writer;

pub use golomb::{
    dirac_get_se_golomb, dirac_se_from_ue, get_interleaved_se_golomb, get_interleaved_ue_golomb,
    get_se_golomb, get_se_golomb_long, get_ue_golomb, get_ue_golomb_31, get_ue_golomb_long,
    put_se_golomb, put_ue_golomb, se_from_ue,
};
pub use reader::{sign_extend32, GetBitContext};
pub use rangecoder::{
    ff_build_rac_states, ff_rac_terminate, get_rac, get_rac_count, put_rac, refill,
    renorm_encoder, RangeCoder, MAX_OVERREAD,
};
pub use writer::{ff_copy_bits, ff_put_string, PutBitContext, BUF_BITS};

pub use inflate::{deflate_zlib_fixed, deflate_zlib_stored, inflate_raw, inflate_zlib};

pub mod vlc;
pub use vlc::{
    ff_init_vlc, ff_init_vlc_from_codes, ff_mjpeg_build_vlc, ff_vlc_init_from_lengths,
    ff_vlc_init_sparse, get_vlc2, get_vlc2_e, vlc_max_depth, VlcCode, VlcElem, VlcTable,
    VLC_DEFAULT_BITS, VLC_INVALID_ELEM, VLC_MAX_CODEBITS,
};
