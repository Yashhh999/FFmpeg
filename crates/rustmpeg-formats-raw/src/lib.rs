//! `rustmpeg-formats-raw` — rawvideo container (demux/mux) and the
//! PPM image2 pipe codec used by the oracle differential tests
//! (upstream: `libavformat/rawdec.c` ff_rawvideo_demuxer,
//! `rawenc.c` ff_rawvideo_muxer, `libavcodec/ppmenc.c` image2 P6 writer).
//!
//! Also hosts a batch of small audio containers ported 1:1 from
//! FFmpeg release/9.1: MSF, PVF, RSO (demux + mux), SoX (demux + mux),
//! SIFF, VQF (TwinVQ), WSD (DSD), SMJPEG (demux + mux), FWSE (Capcom MT
//! Framework), SDX (Sample Dump eXchange) and TMV (8088flex).
//!
//! Small demuxers added in the same style: Konami XMD, Chronomaster DFA,
//! Westwood Studios AUD (demux + mux) and THP.
//!
//! Further small demuxers: 4X Technologies (4xm), MTV, BRSTM/BFSTM
//! (Nintendo/Binary Cafe streams) and the NC camera feed.
//!
//! Small audio/video containers with a muxer too: AST (Audio Stream), MD
//! STUDIO audio (AEA) and Adobe Filmstrip (demux + mux each).
//!
//! More small demuxers: Metal Gear Solid: The Twin Snakes (MGSTS), Eurocom
//! MUSX, Renderware TeXture Dictionary (TXD) and Konami PS2 MTAF.
//!
//! WADY (Marble), Sega DC STR and MIDI Sample Dump Standard (SDS) demuxers.
//!
//! D-Cinema audio (DAUD, demux + mux), iLBC storage (demux + mux) and Xilam
//! DERF demuxer.
//!
//! Berkeley/IRCAM/CARL (demux + mux), AFC and Sony PS2 ADS.
//!
//! More small demuxers: GameCube RSD, RedSpark and Black Ops Audio (Boa),
//! plus the Sony OpenMG (OMA) muxer.
//!
//! Motion Pixels MVI, Bitmap Brothers JV and LucasArts Smush demuxers.
//!
//! Interplay ACM, Electronic Arts cdata, Megalux Frame and QOA demuxers.
//!
//! Macintosh HCOM, raw OSQ and LVF demuxers.
//!
//! Plus the CRC testing muxer.
//!
//! Pro Pinball Series Soundbank (pp_bnk), MCA Audio Format and LRC lyrics
//! (demux + mux) in the same style.
//!
//! Deluxe Paint Animation (ANM), SER astronomy video and RCWT closed
//! captions (demux + mux).
//!
//! Ubisoft Rayman 2 APM (demux + mux), Sony PS2 VPK audio and Gremlin
//! Digital Video demuxers.
//!
//! CRI ADX (demux + raw mux), TechnoTrend PVA and MxPEG clip demuxers.
//!
//! LAF (Limitless Audio Format), Microsoft Windows ICO (demux + mux) and
//! Delphine Software International CIN demuxers.
//!
//! Funcom ISS audio, Digital Pictures SGA and HDMV PGS SUP (demux + mux)
//! complete the small-container batch; SUP's muxer splits multi-segment
//! packets the way mkvmerge stores them.
//!
//! Later additions: Cryo HNM4 (Cryo HNM v4), Simbiosis game IMX and GENH
//! ("GENeric Header") demuxers, plus the MIME multipart JPEG muxer.
//!
//! CRI audio containers HCA and AIX (demuxers) and KTX 1.0 ASTC textures
//! (demux + byte-identical mux) complete the batch.

#![forbid(unsafe_code)]

pub mod aa3;
pub mod acm;
pub mod adp;
pub mod ads;
pub mod adx;
pub mod aix;
pub mod amr;
pub mod anm;
pub mod apm;
pub mod alp;
pub mod apc;
pub mod aptx;
pub mod afc;
pub mod aea;
pub mod ast;
pub mod avr;
mod avio_ext;
pub mod bfi;
pub mod bit;
pub mod bmv;
pub mod boadec;
pub mod brstm;
pub mod cdg;
pub mod cdxl;
pub mod c93;
pub mod crc;
pub mod daud;
pub mod dcstr;
pub mod derf;
pub mod dfpwm;
pub mod dfa;
pub mod dxa;
pub mod dsicin;
pub mod eacdata;
pub mod epaf;
pub mod filmstrip;
pub mod fits;
pub mod flic;
pub mod fourxm;
pub mod frm;
pub mod fwse;
pub mod gdv;
pub mod g722;
pub mod g723_1;
pub mod gsm;
pub mod hca;
pub mod hcom;
pub mod hnm;
pub mod ico;
pub mod imx;
pub mod idroq;
mod idx;
pub mod shorten;
pub mod g726;
pub mod genh;
pub mod ilbc;
pub mod ircam;
pub mod iss;
pub mod iv8;pub mod jv;
pub mod kvag;
pub mod ktx;
pub mod laf;
pub mod lrc;
pub mod lvf;
pub mod mca;
pub mod mgsts;
pub mod mm;
pub mod mods;
mod muxio;
pub mod mpjpeg;
pub mod msf;
pub mod msp;
pub mod mtaf;
pub mod mtv;
pub mod musx;
pub mod mvi;
pub mod mxg;
pub mod nc;
pub mod nistsphere;
pub mod nsp;
pub mod oma;
pub mod omaenc;
pub mod osq;
mod pcm;
pub mod pdv;
pub mod pmp;
pub mod pp_bnk;
pub mod ppm;
pub mod pva;
pub mod pvf;
pub mod qcp;
pub mod qoa;
pub mod rawvideo;
pub mod rcwt;
pub mod redspark;
pub mod rka;
pub mod rl2;
pub mod rsd;
pub mod rso;
pub mod sds;
pub mod sdns;
pub mod sdr2;
pub mod sdx;
pub mod ser;
pub mod sga;
pub mod sol;
pub mod sox;
pub mod siff;
pub mod smjpeg;
pub mod smush;
pub mod sup;
pub mod svag;
pub mod svs;
pub mod tak;
pub mod thp;
pub mod threedostr;
pub mod tmv;
pub mod txd;
pub mod vag;
pub mod vc1test;
pub mod vpk;
pub mod vqf;
pub mod wady;
pub mod xa;
pub mod xvag;
pub mod wavarc;
pub mod westwood_aud;
pub mod wsd;
pub mod wve;
pub mod xmd;
pub mod yop;
pub mod yuv4mpeg;

pub use aa3::Aa3Demuxer;
pub use acm::AcmDemuxer;
pub use adp::AdpDemuxer;
pub use ads::AdsDemuxer;
pub use adx::{AdxDemuxer, AdxMuxer};
pub use aix::AixDemuxer;
pub use amr::{AmrDemuxer, AmrMuxer};
pub use anm::AnmDemuxer;
pub use apm::{ApmDemuxer, ApmMuxer};
pub use alp::{AlpDemuxer, AlpMuxer, AlpType};
pub use apc::ApcDemuxer;
pub use aptx::{AptxDemuxer, AptxKind, AptxMuxer};
pub use afc::AfcDemuxer;
pub use aea::{AeaDemuxer, AeaMuxer};
pub use ast::{AstDemuxer, AstMuxer};
pub use avr::AvrDemuxer;
pub use bfi::BfiDemuxer;
pub use bit::{BitDemuxer, BitMuxer};
pub use bmv::BmvDemuxer;
pub use boadec::BoaDemuxer;
pub use brstm::BrstmDemuxer;
pub use cdxl::CdxlDemuxer;
pub use cdg::CdgDemuxer;
pub use crc::CrcMuxer;
pub use daud::{DaudDemuxer, DaudMuxer};
pub use dcstr::DcstrDemuxer;
pub use c93::C93Demuxer;
pub use derf::DerfDemuxer;
pub use dfpwm::DfpwmDemuxer;
pub use dfa::DfaDemuxer;
pub use dxa::DxaDemuxer;
pub use dsicin::DsicinDemuxer;
pub use eacdata::EacdataDemuxer;
pub use epaf::EpafDemuxer;
pub use filmstrip::{FilmstripDemuxer, FilmstripMuxer};
pub use fits::{FitsDemuxer, FitsMuxer};
pub use flic::FlicDemuxer;
pub use fourxm::FourxmDemuxer;
pub use frm::FrmDemuxer;
pub use g722::{G722Demuxer, G722Muxer};
pub use g723_1::G7231Demuxer;
pub use gsm::GsmDemuxer;
pub use hcom::HcomDemuxer;
pub use hca::HcaDemuxer;
pub use hnm::HnmDemuxer;
pub use ico::{IcoDemuxer, IcoMuxer};
pub use imx::ImxDemuxer;
pub use idroq::{RoqDemuxer, RoqMuxer};
pub use fwse::FwseDemuxer;
pub use gdv::GdvDemuxer;
pub use shorten::{ShortenDemuxer, ShortenMuxer};
pub use g726::{G726Demuxer, G726Muxer};
pub use genh::GenhDemuxer;
pub use ilbc::{IlbcDemuxer, IlbcMuxer};
pub use ircam::{IrcamDemuxer, IrcamMuxer};
pub use iss::IssDemuxer;
pub use iv8::Iv8Demuxer;
pub use jv::JvDemuxer;
pub use kvag::KvagDemuxer;
pub use ktx::{KtxDemuxer, KtxMuxer, KtxOrientation};
pub use laf::LafDemuxer;
pub use lrc::{LrcDemuxer, LrcMuxer};
pub use lvf::LvfDemuxer;
pub use mca::McaDemuxer;
pub use mgsts::MgstsDemuxer;
pub use mm::MmDemuxer;
pub use mods::ModsDemuxer;
pub use msf::MsfDemuxer;
pub use msp::MspDemuxer;
pub use mtaf::MtafDemuxer;
pub use muxio::AvioWriteSeek;
pub use mpjpeg::MpjpegMuxer;
pub use mtv::MtvDemuxer;
pub use musx::MusxDemuxer;
pub use mvi::MviDemuxer;
pub use mxg::MxgDemuxer;
pub use nc::NcDemuxer;
pub use nistsphere::NistsphereDemuxer;
pub use nsp::NspDemuxer;
pub use oma::OmaDemuxer;
pub use omaenc::OmaMuxer;
pub use osq::OsqDemuxer;
pub use pdv::{PdvDemuxer, PdvIndexEntry, PdvMuxer};
pub use pmp::PmpDemuxer;
pub use pp_bnk::PpBnkDemuxer;
pub use pvf::PvfDemuxer;
pub use qcp::QcpDemuxer;
pub use qoa::QoaDemuxer;
pub use redspark::RedSparkDemuxer;
pub use rka::RkaDemuxer;
pub use rl2::Rl2Demuxer;
pub use rsd::RsdDemuxer;
pub use rso::{RsoDemuxer, RsoMuxer};
pub use sds::SdsDemuxer;
pub use sdns::SdnsDemuxer;
pub use sdr2::Sdr2Demuxer;
pub use sdx::SdxDemuxer;
pub use ser::SerDemuxer;
pub use sga::SgaDemuxer;
pub use sol::SolDemuxer;
pub use sox::{SoxDemuxer, SoxMuxer};
pub use siff::SiffDemuxer;
pub use smjpeg::{SmjpegDemuxer, SmjpegMuxer};
pub use smush::SmushDemuxer;
pub use sup::{SupDemuxer, SupMuxer};
pub use svag::SvagDemuxer;
pub use svs::SvsDemuxer;
pub use tak::TakDemuxer;
pub use thp::ThpDemuxer;
pub use threedostr::ThreeDoStrDemuxer;
pub use tmv::TmvDemuxer;
pub use txd::TxdDemuxer;
pub use vag::VagDemuxer;
pub use vc1test::{Vc1tDemuxer, Vc1tMuxer};
pub use vpk::VpkDemuxer;
pub use vqf::VqfDemuxer;
pub use xa::XaDemuxer;
pub use xvag::XvagDemuxer;
pub use wady::WadyDemuxer;
pub use wavarc::WavArcDemuxer;
pub use westwood_aud::{WsaudDemuxer, WsaudMuxer};
pub use wsd::WsdDemuxer;
pub use wve::WveDemuxer;
pub use xmd::XmdDemuxer;
pub use yop::YopDemuxer;
pub use ppm::{ppm_mux_packet, ppm_parse_header, PpmHeader};
pub use pva::PvaDemuxer;
pub use rawvideo::{RawvideoDemuxer, RawvideoMuxer};
pub use rcwt::{RcwtDemuxer, RcwtMuxer};
pub use yuv4mpeg::{Yuv4mpegDemuxer, Yuv4mpegHeader, Yuv4mpegMuxer};
