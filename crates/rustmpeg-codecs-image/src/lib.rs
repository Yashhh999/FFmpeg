//! `rustmpeg-codecs-image` — image codecs (PNG).

#![forbid(unsafe_code)]

pub mod aliaspix;
pub mod dpx;
pub mod jpegls;
pub mod ljpeg;
pub mod pcx;
pub mod png;
pub mod pnm;
pub mod webp;
pub mod qoi;
pub mod vbn;
pub mod xface;
pub mod xface_tables;
pub mod xwd;

pub use png::{decode_png, encode_png, PngDecoder, PngEncoder};
pub use webp::{
    decode_webp, WebpAnimDecoder, WebpAnimReader, WebpDecoder, WebpImage, WebpParser,
};

pub mod bmp;
pub mod cga_data;
pub mod exif;
pub mod gif;
pub mod hdr;
pub mod wbmp;
pub mod jpeg2000;
pub mod jpeg2000ht;
mod jpeg2000ht_tables;
pub mod j2kenc;
mod j2kenc_dwt;
pub mod mjpegenc_common;
pub mod tiff;
pub mod exr;
pub mod exrenc;
pub mod texturedspenc;
pub mod sgi;
pub mod sunrast;
pub mod xbm;
pub mod pixlet;
pub mod brenderpix;
pub mod vble;
pub mod yuv4;
pub mod fits;
pub mod psd;
pub mod qdrw;
pub mod txd;
pub mod vqc;
pub mod ylc;
pub mod rasc;
pub mod sga;
pub mod png_parser;
pub mod photocd;
pub mod qtrle;
pub mod iff;
pub mod xl;
pub mod fic;
pub mod rscc;
pub mod dxtory;
pub mod mwsc;
pub mod cpia;
pub mod wcmv;
pub mod mvha;
pub mod imm4;
pub mod imm5;
pub mod midivid;
pub mod cri;
pub mod mss4;
pub mod hapenc;
pub mod lzwenc;

pub mod faxcompr;
pub mod jfdctint;
pub mod jfdctfst;
pub mod jpegapp;
pub mod jpegxl_parse;
pub mod flashsv_enc;
pub mod flashsv2_enc;
pub mod scpr;
pub mod scpr3;
pub mod rw2;
pub mod dxvenc;
pub mod magicyuvenc;
pub mod proresenc_anatoliy;
pub mod cbs_jpeg;
pub mod jpegtables;
pub mod jpegquanttables;
pub mod lclenc;
pub mod png_common;
pub mod hap_common;
pub mod mqc;
pub mod mqcenc;
pub mod rle;
pub mod vc2enc_dwt;
pub mod pngdsp;
pub mod flvenc;
pub mod dvbsubenc;

mod inflate_safe;

// Image parsers (split arbitrary byte streams into complete image packets).
pub mod parse_context;
pub mod bmp_parser;
pub mod cri_parser;
pub mod dpx_parser;
pub mod gif_parser;
pub mod hdr_parser;
pub mod jpeg2000_parser;
pub mod jpegxs_parser;
pub mod mjpeg_parser;
pub mod mjpegdec_common;
pub mod prores_parser;
pub mod prores_raw_parser;
pub mod pnm_parser;
pub mod qoi_parser;
pub mod rw2_parser;
pub mod xbm_parser;
pub mod xwd_parser;

// MJPEG encoder Huffman table generation (package merge).
pub mod mjpegenc_huffman;

pub use bmp::{decode_bmp, encode_bmp, BmpDecoder, BmpEncoder};
pub use pixlet::{decode_pixlet, PixletDecoder};
pub use gif::{decode_gif, GifDecoder};
pub use sgi::SgiDecoder;
pub use aliaspix::AliasPixEncoder;
pub use dpx::DpxDecoder;
pub use dpx::DpxEncoder;
pub use jpegls::JpeglsEncoder;
pub use pcx::PcxDecoder;
pub use pnm::{PamEncoder, PnmDecoder, PnmEncoder};
pub use qoi::QoiEncoder;
pub use ljpeg::LjpegEncoder;
pub use vbn::{VbnDecoder, VbnEncoder};
pub use wbmp::{WbmpDecoder, WbmpEncoder};
pub use hdr::HdrEncoder;
pub use exrenc::{ExrEncoder, ExrEncoderOptions};
pub use xface::XfaceDecoder;
pub use xwd::XwdDecoder;
pub use sunrast::SunrastDecoder;
pub use xbm::XbmDecoder;
pub use brenderpix::BrenderPixDecoder;
pub use vble::VbleDecoder;
pub use yuv4::Yuv4Encoder;
pub use fits::FitsEncoder;
pub use psd::PsdDecoder;
pub use qdrw::QdrwDecoder;
pub use txd::TxdDecoder;
pub use vqc::VqcDecoder;
pub use ylc::YlcDecoder;
pub use rasc::RascDecoder;
pub use sga::SgaDecoder;
pub use png_parser::PngParser;
pub use photocd::PhotocdDecoder;
pub use qtrle::{QtrleDecoder, QtrleEncoder};
pub use iff::IffDecoder;
pub use xl::XlDecoder;
pub use fic::FicDecoder;
pub use rscc::RsccDecoder;
pub use dxtory::DxtoryDecoder;
pub use mwsc::MwscDecoder;
pub use cpia::CpiaDecoder;
pub use wcmv::WcmvDecoder;
pub use mvha::MvhaDecoder;
pub use imm4::Imm4Decoder;
pub use imm5::Imm5Decoder;
pub use midivid::MidiVidDecoder;
pub use cri::CriDecoder;
pub use mss4::Mss4Decoder;
pub use scpr::ScprDecoder;
pub use rw2::Rw2Decoder;
pub use flashsv_enc::FlashSvEncoder;
pub use flashsv2_enc::FlashSv2Encoder;
pub use jfdctfst::{ff_fdct_ifast, ff_fdct_ifast248};
pub use j2kenc::{J2kEncOptions, J2kEncoder};
pub use jpegapp::JpegAppFilter;
pub use jpegxl_parse::{
    ff_jpegxl_collect_codestream_header, ff_jpegxl_parse_codestream_header, JxlMetadata,
};
pub use dxvenc::DxvEncoder;
pub use hapenc::HapEncoder;
pub use lzwenc::{LzwEncoder, LzwMode};

pub use parse_context::{CombineResult, ParseContext, END_NOT_FOUND};
pub use bmp_parser::BmpParser;
pub use dpx_parser::DpxParser;
pub use gif_parser::GifParser;
pub use hdr_parser::HdrParser;
pub use jpeg2000_parser::Jpeg2000Parser;
pub use jpegxs_parser::{JpegXsParser, JxsPixelFormat};
pub use mjpeg_parser::MjpegParser;
pub use mjpegdec_common::ff_mjpeg_build_vlc;
pub use prores_parser::{ProresParser, ProresParserParams};
pub use prores_raw_parser::{ProresRawParser, ProresRawParserParams};
pub use mjpegenc_huffman::MJpegEncHuffmanContext;
pub use pnm_parser::{pnm_decode_header, PnmHeaderCtx, PnmParser};
pub use qoi_parser::QoiParser;
pub use xbm_parser::XbmParser;
pub use xwd_parser::XwdParser;
pub use cbs_jpeg::{
    assemble_fragment, read_unit as cbs_jpeg_read_unit, split_fragment as cbs_jpeg_split_fragment,
    write_unit as cbs_jpeg_write_unit, JpegRawComment, JpegRawFrameHeader,
    JpegRawHuffmanTable, JpegRawHuffmanTableSpecification, JpegRawQuantisationTable,
    JpegRawQuantisationTableSpecification, JpegRawScan, JpegRawScanHeader, JpegUnit,
    JpegUnitContent,
};
pub use lclenc::LclEncoder;
pub use png_common::{ff_png_get_nb_channels, ff_png_pass_row_size};
pub use hap_common::{
    ff_hap_free_context, ff_hap_parse_section_header, ff_hap_set_chunk_count, GetByteContext,
    HapChunk, HapContext,
};
pub use mqc::{ff_mqc_init_contexts, MqcState};
pub use mqcenc::MqcEncoder;
pub use rle::{ff_rle_count_pixels, ff_rle_encode};



