//! `rustmpeg-codecs-audio` — audio codec implementations (PCM family).

#![forbid(unsafe_code)]

pub mod adpcm;
pub mod g711;
pub mod pcm;

pub use pcm::{pcm_desc, PcmDecoder, PcmEncoder, PCM_TABLE};

pub use adpcm::{AdpcmDecoder, AdpcmEncoder};
pub use g711::{G711Decoder, G711Encoder};
