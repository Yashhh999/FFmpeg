//! `rustmpeg-codecs-audio` — audio codec implementations (PCM family).

#![forbid(unsafe_code)]

pub mod aac;
pub mod aac_swb;
pub mod aac_tables;
pub mod adpcm;
pub mod adx;
pub mod dfpwm;
pub mod qoa;
pub mod ac3;
pub mod ac3_tables;
pub mod mp3;
pub mod mp3_tables;
pub mod tta;
pub mod wavpack;
pub mod wavpack_tables;
pub mod flac;
pub mod flac_enc;
pub mod g711;
pub mod aptx;
pub mod nellymoser;
pub mod ra144;
pub mod ra144_tables;
pub mod nellymoser_tables;
pub mod cng;
pub mod dsd;
pub mod sbc;
pub mod sbc_tables;
pub mod aptx_tables;
pub mod g728;
pub mod twinvq;
pub mod eightsvx;
pub mod interplayacm;
pub mod evrc;
pub mod evrc_tables;
pub mod g729;
pub mod g729_tables;
pub mod qcelp;
pub mod qcelp_tables;
pub mod sipr;
pub mod sipr_tables;
pub mod atrac1;
pub mod amrnb;
pub mod amrnb_tables;
pub mod twinvq_tables;
pub mod g728_tables;
pub mod gsm;
pub mod gsm_tables;
pub mod g722;
pub mod shorten;
pub mod g726;
pub mod pcm;

pub use pcm::{pcm_desc, PcmDecoder, PcmEncoder, PCM_TABLE};

pub use adpcm::{AdpcmDecoder, AdpcmEncoder};
pub use adx::AdxDecoder;
pub use dfpwm::DfpwmDecoder;
pub use qoa::QoaDecoder;
pub use aptx::AptxDecoder;
pub use nellymoser::NellymoserDecoder;
pub use ra144::Ra144Decoder;
pub use cng::CngDecoder;
pub use dsd::DsdDecoder;
pub use sbc::SbcDecoder;
pub use g728::G728Decoder;
pub use twinvq::TwinVqDecoder;
pub use eightsvx::EightSvxDecoder;
pub use interplayacm::InterplayAcmDecoder;
pub use evrc::EvrcDecoder;
pub use g729::G729Decoder;
pub use qcelp::QcelpDecoder;
pub use sipr::SiprDecoder;
pub use gsm::GsmDecoder;
pub use g711::{G711Decoder, G711Encoder};
pub use g722::G722Decoder;
pub use shorten::ShortenDecoder;
pub use g726::G726Decoder;

pub use aac::AacDecoder;

pub use ac3::Ac3Decoder;
pub use flac::FlacDecoder;
pub use mp3::Mp3Decoder;
pub use tta::TtaDecoder;
pub use wavpack::WavpackDecoder;
pub use flac_enc::FlacEncoder;
