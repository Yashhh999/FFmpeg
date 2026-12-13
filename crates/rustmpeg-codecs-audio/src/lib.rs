//! `rustmpeg-codecs-audio` — audio codec implementations (PCM family).

#![forbid(unsafe_code)]

pub mod pcm;

pub use pcm::{pcm_desc, PcmDecoder, PcmEncoder, PCM_TABLE};
