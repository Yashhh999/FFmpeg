//! `rustmpeg-codecs-audio` — audio codec implementations (PCM family).

#![forbid(unsafe_code)]

pub mod aac;
pub mod aac_swb;
pub mod aac_tables;
pub mod adpcm;
pub mod flac;
pub mod flac_enc;
pub mod g711;
pub mod pcm;

pub use pcm::{pcm_desc, PcmDecoder, PcmEncoder, PCM_TABLE};

pub use adpcm::{AdpcmDecoder, AdpcmEncoder};
pub use g711::{G711Decoder, G711Encoder};

pub use aac::AacDecoder;

pub use flac::FlacDecoder;
pub use flac_enc::FlacEncoder;
