//! Unified media transcode routing (wave-9): container probing by magic
//! (WAV / Matroska / MP4), packet copy or decode→re-encode for audio
//! streams (PCM/AAC/ADPCM/G.711), output muxing to WAV/MP4/MKV by
//! extension or -f. Video stream copy supported (rawvideo packets
//! passthrough); video re-encode limited to rawvideo→rawvideo/PPM/PNG
//! handled in videotrans.rs.

use crate::opts::ParsedCommand;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_audio::aac::AacDecoder;
use rustmpeg_codecs_audio::flac::FlacDecoder;
use rustmpeg_codecs_audio::FlacEncoder;
use rustmpeg_codecs_audio::adpcm::AdpcmDecoder;
use rustmpeg_codecs_audio::g711::G711Decoder;
use rustmpeg_codecs_audio::pcm::{PcmDecoder, PcmEncoder};
use rustmpeg_format_core::avio::{AvioRead, MemoryIo};
use rustmpeg_format_core::context::{InputFormat, OutputFormat, AVFormatContext};
use rustmpeg_formats_wav::{WavDemuxer, WavMuxer};
use rustmpeg_swresample::context::SwrContext;
use rustmpeg_util::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Container {
    Wav,
    Matroska,
    Mp4,
    Flac,
    Ac3,
    Mp3,
    Tta,
    G726,
    G726Le,
    G722,
    Wavpack,
    Shorten,
    Avi,
    Unknown,
}

pub fn probe_container(data: &[u8]) -> Container {
    if WavDemuxer::probe_bytes(data) > 0 {
        Container::Wav
    } else if rustmpeg_formats_matroska::demux::MatroskaDemuxer::probe_bytes(data) > 0 {
        Container::Matroska
    } else if rustmpeg_formats_mp4::demux::MovDemuxer::probe_bytes(data) > 0 {
        Container::Mp4
    } else if rustmpeg_formats_flac::FlacDemuxer::probe_bytes(data) > 0 {
        Container::Flac
    } else if rustmpeg_formats_ac3::Ac3Demuxer::probe_bytes(data) > 0 {
        Container::Ac3
    } else if rustmpeg_formats_wavpack::probe_bytes(data) > 0 {
        // exact "wvpk" magic (score 100) must beat the loose mp3 probe
        Container::Wavpack
    } else if rustmpeg_formats_mp3::probe_bytes(data) > 0 {
        Container::Mp3
    } else if rustmpeg_formats_tta::probe_bytes(data) > 0 {
        Container::Tta
    } else if rustmpeg_formats_raw::shorten::probe_bytes(data) > 0 {
        Container::Shorten
    } else if rustmpeg_formats_avi::demux::AviDemuxer::probe_bytes(data) > 0 {
        Container::Avi
    } else {
        Container::Unknown
    }
}

fn demux_all(
    container: Container,
    data: &[u8],
    ctx: &mut AVFormatContext,
    g726_code_size: i32,
    g726_sample_rate: i32,
) -> Result<(Box<dyn InputFormat>, Vec<AVPacket>), i32> {
    let mut io = MemoryIo::from_slice(data);
    let mut demux: Box<dyn InputFormat> = match container {
        Container::Wav => Box::new(WavDemuxer::new()),
        Container::Matroska => Box::new(rustmpeg_formats_matroska::MatroskaDemuxer::new()),
        Container::Mp4 => Box::new(rustmpeg_formats_mp4::MovDemuxer::new()),
        Container::Flac => Box::new(rustmpeg_formats_flac::FlacDemuxer::new()),
        Container::Ac3 => Box::new(rustmpeg_formats_ac3::Ac3Demuxer::new()),
        Container::Mp3 => Box::new(rustmpeg_formats_mp3::Mp3Demuxer::new()),
        Container::Tta => Box::new(rustmpeg_formats_tta::TtaDemuxer::new()),
        Container::G726 => Box::new(rustmpeg_formats_raw::G726Demuxer::new(g726_code_size, g726_sample_rate, false)),
        Container::G726Le => Box::new(rustmpeg_formats_raw::G726Demuxer::new(g726_code_size, g726_sample_rate, true)),
        Container::Wavpack => Box::new(rustmpeg_formats_wavpack::WavpackDemuxer::new()),
        Container::G722 => Box::new(rustmpeg_formats_raw::G722Demuxer::new()),
        Container::Shorten => Box::new(rustmpeg_formats_raw::ShortenDemuxer::new()),
        Container::Avi => Box::new(rustmpeg_formats_avi::demux::AviDemuxer::new()),
        Container::Unknown => return Err(AVERROR_INVALIDDATA),
    };
    demux.read_header(ctx, &mut io)?;
    let mut pkts = Vec::new();
    loop {
        match demux.read_packet(ctx, &mut io) {
            Ok(p) => pkts.push(p),
            Err(e) if e == AVERROR_EOF => break,
            Err(e) => return Err(e),
        }
    }
    Ok((demux, pkts))
}

/// Drop `lead` samples from the front and `trail` from the back of the
/// decoded frame sequence (sample-accurate, across frame boundaries).
/// Planes keep their buffers; only offsets/counts change.
fn trim_frame_padding(frames: &mut Vec<AVFrame>, lead: i32, trail: i32) {
    if lead <= 0 && trail <= 0 {
        return;
    }
    let total: i64 = frames.iter().map(|f| i64::from(f.nb_samples)).sum();
    let keep_from = i64::from(lead.max(0));
    let keep_to = total - i64::from(trail.max(0));
    if keep_to <= keep_from {
        frames.clear();
        return;
    }
    let mut pos: i64 = 0;
    let mut out: Vec<AVFrame> = Vec::with_capacity(frames.len());
    for mut f in frames.drain(..) {
        let n = i64::from(f.nb_samples);
        let seg_lo = pos;
        let seg_hi = pos + n;
        pos = seg_hi;
        let c_lo = keep_from.max(seg_lo);
        let c_hi = keep_to.min(seg_hi);
        if c_hi <= c_lo {
            continue;
        }
        let skip = (c_lo - seg_lo) as usize;
        let keep = (c_hi - c_lo) as i32;
        if skip > 0 {
            let bps = av_get_bytes_per_sample(f.format).max(1) as usize;
            let planar = av_sample_fmt_is_planar(f.format);
            let nch = f.channels.max(1) as usize;
            for p in 0..8 {
                if f.buf[p].is_some() {
                    f.data_offset[p] += skip * bps * if planar { 1 } else { nch };
                }
            }
        }
        f.nb_samples = keep;
        out.push(f);
    }
    *frames = out;
}

pub(crate) fn make_decoder(codec_id: i32) -> Option<Box<dyn Decoder>> {
    match codec_id {
        AV_CODEC_ID_AAC => Some(Box::new(AacDecoder::new())),
        AV_CODEC_ID_PCM_S16LE | AV_CODEC_ID_PCM_S16BE | AV_CODEC_ID_PCM_S32LE | AV_CODEC_ID_PCM_S32BE
        | AV_CODEC_ID_PCM_U8 | AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F32BE | AV_CODEC_ID_PCM_S24LE
        | AV_CODEC_ID_PCM_S24BE | AV_CODEC_ID_PCM_S64LE | AV_CODEC_ID_PCM_S64BE
        | AV_CODEC_ID_PCM_F64LE | AV_CODEC_ID_PCM_F64BE | AV_CODEC_ID_PCM_S16LE_PLANAR
        | AV_CODEC_ID_PCM_S32LE_PLANAR => PcmDecoder::new(codec_id).map(|d| Box::new(d) as Box<dyn Decoder>),
        AV_CODEC_ID_ADPCM_IMA_WAV | AV_CODEC_ID_ADPCM_IMA_QT | AV_CODEC_ID_ADPCM_MS | AV_CODEC_ID_ADPCM_YAMAHA => {
            Some(Box::new(AdpcmDecoder::new(codec_id)))
        }
        AV_CODEC_ID_PCM_ALAW | AV_CODEC_ID_PCM_MULAW => Some(Box::new(G711Decoder::new(codec_id))),
        AV_CODEC_ID_FLAC => Some(Box::new(FlacDecoder::new())),
        AV_CODEC_ID_AC3 => Some(Box::new(rustmpeg_codecs_audio::ac3::Ac3Decoder::new())),
        AV_CODEC_ID_EAC3 => Some(Box::new(rustmpeg_codecs_audio::ac3::Ac3Decoder::new_eac3())),
        AV_CODEC_ID_ILBC => Some(Box::new(rustmpeg_codecs_audio::ilbcdec::IlbcDecoder::new())),
        AV_CODEC_ID_MP3 | AV_CODEC_ID_MP2 | AV_CODEC_ID_MP1 => Some(Box::new(rustmpeg_codecs_audio::mp3::Mp3Decoder::new())),
        AV_CODEC_ID_TTA => Some(Box::new(rustmpeg_codecs_audio::tta::TtaDecoder::new())),
        AV_CODEC_ID_ADPCM_G726 | AV_CODEC_ID_ADPCM_G726LE => Some(Box::new(rustmpeg_codecs_audio::g726::G726Decoder::new(codec_id))),
        AV_CODEC_ID_WAVPACK => Some(Box::new(rustmpeg_codecs_audio::wavpack::WavpackDecoder::new())),
        AV_CODEC_ID_SBC => Some(Box::new(rustmpeg_codecs_audio::sbc::SbcDecoder::new())),
        AV_CODEC_ID_RA_144 => Some(Box::new(rustmpeg_codecs_audio::ra144::Ra144Decoder::new())),
        AV_CODEC_ID_G728 => Some(Box::new(rustmpeg_codecs_audio::g728::G728Decoder::new())),
        AV_CODEC_ID_NELLYMOSER => Some(Box::new(rustmpeg_codecs_audio::nellymoser::NellymoserDecoder::new())),
        AV_CODEC_ID_TWINVQ => Some(Box::new(rustmpeg_codecs_audio::twinvq::TwinVqDecoder::new())),
        AV_CODEC_ID_8SVX_FIB => Some(Box::new(rustmpeg_codecs_audio::eightsvx::EightSvxDecoder::new())),
        AV_CODEC_ID_INTERPLAY_ACM => Some(Box::new(rustmpeg_codecs_audio::interplayacm::InterplayAcmDecoder::new())),
        AV_CODEC_ID_EVRC => Some(Box::new(rustmpeg_codecs_audio::evrc::EvrcDecoder::new())),
        AV_CODEC_ID_G729 => Some(Box::new(rustmpeg_codecs_audio::g729::G729Decoder::new())),
        AV_CODEC_ID_QCELP => Some(Box::new(rustmpeg_codecs_audio::qcelp::QcelpDecoder::new())),
        AV_CODEC_ID_SIPR => Some(Box::new(rustmpeg_codecs_audio::sipr::SiprDecoder::new())),
        AV_CODEC_ID_ATRAC1 => Some(Box::new(rustmpeg_codecs_audio::atrac1::Atrac1Decoder::new())),
        AV_CODEC_ID_AMR_NB => Some(Box::new(rustmpeg_codecs_audio::amrnb::AmrNbDecoder::new())),
        AV_CODEC_ID_G723_1 => Some(Box::new(rustmpeg_codecs_audio::g723_1::G723Decoder::new())),
        AV_CODEC_ID_APTX => Some(Box::new(rustmpeg_codecs_audio::aptx::AptxDecoder::new())),
        AV_CODEC_ID_APTX_HD => Some(Box::new(rustmpeg_codecs_audio::aptx::AptxDecoder::new())),
        AV_CODEC_ID_COMFORT_NOISE => Some(Box::new(rustmpeg_codecs_audio::cng::CngDecoder::new())),
        AV_CODEC_ID_DSD_MSBF => Some(Box::new(rustmpeg_codecs_audio::dsd::DsdDecoder::new())),
        AV_CODEC_ID_GSM => Some(Box::new(rustmpeg_codecs_audio::gsm::GsmDecoder::new())),
        AV_CODEC_ID_GSM_MS => Some(Box::new(rustmpeg_codecs_audio::gsm::GsmDecoder::new())),
        AV_CODEC_ID_ADPCM_G722 => Some(Box::new(rustmpeg_codecs_audio::g722::G722Decoder::new())),
        AV_CODEC_ID_SHORTEN => Some(Box::new(rustmpeg_codecs_audio::shorten::ShortenDecoder::new())),
        AV_CODEC_ID_MJPEG => Some(Box::new(rustmpeg_codecs_video::MjpegDecoder::new())),
        AV_CODEC_ID_SP5X => Some(Box::new(rustmpeg_codecs_video::sp5x::Sp5xDecoder::new())),
        AV_CODEC_ID_ESCAPE130 => Some(Box::new(rustmpeg_codecs_video::escape130::Escape130Decoder::new())),
        AV_CODEC_ID_MOTIONPIXELS => Some(Box::new(rustmpeg_codecs_video::motionpixels::MotionPixelsDecoder::new())),
        AV_CODEC_ID_XAN_WC4 => Some(Box::new(rustmpeg_codecs_video::xxan::XxanDecoder::new())),
        AV_CODEC_ID_AMV => Some(Box::new(rustmpeg_codecs_video::sp5x::Sp5xDecoder::new())),
        AV_CODEC_ID_UTVIDEO => Some(Box::new(rustmpeg_codecs_video::utvideo::UtvideoDecoder::new())),
        AV_CODEC_ID_HUFFYUV | AV_CODEC_ID_FFVHUFF | AV_CODEC_ID_HYMT => Some(Box::new(rustmpeg_codecs_video::huffyuv::HuffyuvDecoder::new(codec_id))),
        AV_CODEC_ID_QOI => Some(Box::new(rustmpeg_codecs_video::qoi::QoiDecoder::new())),
        AV_CODEC_ID_ALIAS_PIX => Some(Box::new(rustmpeg_codecs_video::aliaspix::AliasPixDecoder::new())),
        AV_CODEC_ID_MSRLE => Some(Box::new(rustmpeg_codecs_video::msrle::MsrleDecoder::new())),
        AV_CODEC_ID_MSZH | AV_CODEC_ID_ZLIB => Some(Box::new(rustmpeg_codecs_video::lcl::LclDecoder::new(codec_id))),
        AV_CODEC_ID_ADPCM_ADX => Some(Box::new(rustmpeg_codecs_audio::adx::AdxDecoder::new())),
        AV_CODEC_ID_DFPWM => Some(Box::new(rustmpeg_codecs_audio::dfpwm::DfpwmDecoder::new())),
        AV_CODEC_ID_R210 | AV_CODEC_ID_R10K | AV_CODEC_ID_AVRP => Some(Box::new(rustmpeg_codecs_video::r210::R210Decoder::new(codec_id))),
        AV_CODEC_ID_CLJR => Some(Box::new(rustmpeg_codecs_video::cljr::CljrDecoder::new())),
        AV_CODEC_ID_AVUI => Some(Box::new(rustmpeg_codecs_video::avui::AvuiDecoder::new())),
        AV_CODEC_ID_BITPACKED => Some(Box::new(rustmpeg_codecs_video::bitpacked::BitpackedDecoder::new())),
        AV_CODEC_ID_FITS => Some(Box::new(rustmpeg_codecs_video::fits::FitsDecoder::new())),
        AV_CODEC_ID_QOA => Some(Box::new(rustmpeg_codecs_audio::qoa::QoaDecoder::new())),
        AV_CODEC_ID_DVAUDIO => Some(Box::new(rustmpeg_codecs_audio::dvaudio::DvAudioDecoder::new())),
        AV_CODEC_ID_AMR_WB => Some(Box::new(rustmpeg_codecs_audio::amrwb::AmrWbDecoder::new())),
        AV_CODEC_ID_DST => Some(Box::new(rustmpeg_codecs_audio::dst::DstDecoder::new())),
        AV_CODEC_ID_TAK => Some(Box::new(rustmpeg_codecs_audio::tak::TakDecoder::new())),
        AV_CODEC_ID_KGV1 => Some(Box::new(rustmpeg_codecs_video::kgv1::Kgv1Decoder::new())),
        AV_CODEC_ID_LSCR => Some(Box::new(rustmpeg_codecs_video::lscr::LscrDecoder::new())),
        AV_CODEC_ID_ASV1 | AV_CODEC_ID_ASV2 => Some(Box::new(rustmpeg_codecs_video::asv::AsvDecoder::new(codec_id))),
        AV_CODEC_ID_JV => Some(Box::new(rustmpeg_codecs_video::jv::JvDecoder::new())),
        AV_CODEC_ID_GEM => Some(Box::new(rustmpeg_codecs_video::gem::GemDecoder::new())),
        AV_CODEC_ID_PICTOR => Some(Box::new(rustmpeg_codecs_video::pictor::PictorDecoder::new())),
        AV_CODEC_ID_ROQ => Some(Box::new(rustmpeg_codecs_video::roq::RoqDecoder::new())),
        AV_CODEC_ID_MDEC => Some(Box::new(rustmpeg_codecs_video::mdec::MdecDecoder::new())),
        AV_CODEC_ID_LEAD => Some(Box::new(rustmpeg_codecs_video::lead::LeadDecoder::new())),
        AV_CODEC_ID_8BPS => Some(Box::new(rustmpeg_codecs_video::eightbps::EightBpsDecoder::new())),
        AV_CODEC_ID_CDXL => Some(Box::new(rustmpeg_codecs_video::cdxl::CdxlDecoder::new())),
        AV_CODEC_ID_ANM => Some(Box::new(rustmpeg_codecs_video::anm::AnmDecoder::new())),
        AV_CODEC_ID_FLIC => Some(Box::new(rustmpeg_codecs_video::flic::FlicDecoder::new())),
        AV_CODEC_ID_CINEPAK => Some(Box::new(rustmpeg_codecs_video::cinepak::CinepakDecoder::new())),
        AV_CODEC_ID_LOCO => Some(Box::new(rustmpeg_codecs_video::loco::LocoDecoder::new())),
        AV_CODEC_ID_C93 => Some(Box::new(rustmpeg_codecs_video::c93::C93Decoder::new())),
        AV_CODEC_ID_DXA => Some(Box::new(rustmpeg_codecs_video::dxa::DxaDecoder::new())),
        AV_CODEC_ID_ESCAPE124 => Some(Box::new(rustmpeg_codecs_video::escape124::Escape124Decoder::new())),
        AV_CODEC_ID_TMV => Some(Box::new(rustmpeg_codecs_video::tmv::TmvDecoder::new())),
        AV_CODEC_ID_PTX => Some(Box::new(rustmpeg_codecs_video::ptx::PtxDecoder::new())),
        AV_CODEC_ID_AURA2 => Some(Box::new(rustmpeg_codecs_video::aura2::Aura2Decoder::new())),
        AV_CODEC_ID_BFI => Some(Box::new(rustmpeg_codecs_video::bfi::BfiDecoder::new())),
        AV_CODEC_ID_V210 => Some(Box::new(rustmpeg_codecs_video::v210::V210Decoder::new())),
        AV_CODEC_ID_RPZA => Some(Box::new(rustmpeg_codecs_video::rpza::RpzaDecoder::new())),
        AV_CODEC_ID_CDGRAPHICS => Some(Box::new(rustmpeg_codecs_video::cdg::CdgDecoder::new())),
        AV_CODEC_ID_RL2 => Some(Box::new(rustmpeg_codecs_video::rl2::Rl2Decoder::new())),
        AV_CODEC_ID_ULTI => Some(Box::new(rustmpeg_codecs_video::ulti::UltiDecoder::new())),
        AV_CODEC_ID_YOP => Some(Box::new(rustmpeg_codecs_video::yop::YopDecoder::new())),
        AV_CODEC_ID_DFA => Some(Box::new(rustmpeg_codecs_video::dfa::DfaDecoder::new())),
        AV_CODEC_ID_AVS => Some(Box::new(rustmpeg_codecs_video::avs::AvsDecoder::new())),
        AV_CODEC_ID_NUV => Some(Box::new(rustmpeg_codecs_video::nuv::NuvDecoder::new())),
        AV_CODEC_ID_ZMBV => Some(Box::new(rustmpeg_codecs_video::zmbv::ZmbvDecoder::new())),
        AV_CODEC_ID_PRORES => Some(Box::new(rustmpeg_codecs_video::prores::ProresDecoder::new())),
        AV_CODEC_ID_MAGICYUV => Some(Box::new(rustmpeg_codecs_video::magicyuv::MagicyuvDecoder::new())),
        AV_CODEC_ID_DXV => Some(Box::new(rustmpeg_codecs_video::dxv::DxvDecoder::new())),
        AV_CODEC_ID_FRAPS => Some(Box::new(rustmpeg_codecs_video::fraps::FrapsDecoder::new())),
        AV_CODEC_ID_TSCC => Some(Box::new(rustmpeg_codecs_video::tscc::TsccDecoder::new())),
        AV_CODEC_ID_LAGARITH => Some(Box::new(rustmpeg_codecs_video::lagarith::LagarithDecoder::new())),
        AV_CODEC_ID_DNXHD => Some(Box::new(rustmpeg_codecs_video::dnxhd::DnxhdDecoder::new())),
        AV_CODEC_ID_XAN_WC3 => Some(Box::new(rustmpeg_codecs_video::xan::XanDecoder::new())),
        AV_CODEC_ID_HNM4_VIDEO => Some(Box::new(rustmpeg_codecs_video::hnm4::Hnm4Decoder::new())),
        AV_CODEC_ID_VMDVIDEO => Some(Box::new(rustmpeg_codecs_video::vmd::VmdDecoder::new())),
        AV_CODEC_ID_INDEO3 => Some(Box::new(rustmpeg_codecs_video::indeo3::Indeo3Decoder::new())),
        AV_CODEC_ID_SMACKVIDEO => Some(Box::new(rustmpeg_codecs_video::smacker::SmackerDecoder::new())),
        AV_CODEC_ID_FFV1 => Some(Box::new(rustmpeg_codecs_video::ffv1dec::Ffv1Decoder::new())),
        AV_CODEC_ID_4XM => Some(Box::new(rustmpeg_codecs_video::fourxm::FourXDecoder::new())),
        AV_CODEC_ID_HAP => Some(Box::new(rustmpeg_codecs_video::hap::HapDecoder::new())),
        AV_CODEC_ID_012V => Some(Box::new(rustmpeg_codecs_video::zero12v::Zero12vDecoder::new())),
        AV_CODEC_ID_TSCC2 => Some(Box::new(rustmpeg_codecs_video::tscc2::Tscc2Decoder::new())),
        AV_CODEC_ID_BINKVIDEO => Some(Box::new(rustmpeg_codecs_video::bink::BinkDecoder::new())),
        AV_CODEC_ID_AASC => Some(Box::new(rustmpeg_codecs_video::aasc::AascDecoder::new())),
        AV_CODEC_ID_WNV1 => Some(Box::new(rustmpeg_codecs_video::wnv1::Wnv1Decoder::new())),
        AV_CODEC_ID_ZEROCODEC => Some(Box::new(rustmpeg_codecs_video::zerocodec::ZeroCodecDecoder::new())),
        AV_CODEC_ID_MMVIDEO => Some(Box::new(rustmpeg_codecs_video::mmvideo::MmVideoDecoder::new())),
        AV_CODEC_ID_MSS1 => Some(Box::new(rustmpeg_codecs_video::mss1::Mss1Decoder::new())),
        AV_CODEC_ID_BINTEXT => Some(Box::new(rustmpeg_codecs_video::bintext::BinTextDecoder::new())),
        AV_CODEC_ID_XBIN => Some(Box::new(rustmpeg_codecs_video::bintext::BinTextDecoder::new())),
        AV_CODEC_ID_IDF => Some(Box::new(rustmpeg_codecs_video::bintext::BinTextDecoder::new())),
        AV_CODEC_ID_SCREENPRESSO => Some(Box::new(rustmpeg_codecs_video::screenpresso::ScreenpressoDecoder::new())),
        AV_CODEC_ID_PGX => Some(Box::new(rustmpeg_codecs_video::pgx::PgxDecoder::new())),
        AV_CODEC_ID_RADIANCE_HDR => Some(Box::new(rustmpeg_codecs_video::hdr::HdrDecoder::new())),
        AV_CODEC_ID_MXPEG => Some(Box::new(rustmpeg_codecs_video::mxpeg::MxpegDecoder::new())),
        AV_CODEC_ID_MSP2 => Some(Box::new(rustmpeg_codecs_video::msp2::Msp2Decoder::new())),
        AV_CODEC_ID_VMIX => Some(Box::new(rustmpeg_codecs_video::vmix::VmixDecoder::new())),
        AV_CODEC_ID_EIA_608 => Some(Box::new(rustmpeg_codecs_video::subtitles::CcDecoder::new())),
        AV_CODEC_ID_TEXT => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::new())),
        AV_CODEC_ID_VPLAYER => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_VPLAYER))),
        AV_CODEC_ID_STL => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_STL))),
        AV_CODEC_ID_PJS => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_PJS))),
        AV_CODEC_ID_SUBVIEWER1 => Some(Box::new(rustmpeg_codecs_video::subtitles::TextFamilyDecoder::with_id(AV_CODEC_ID_SUBVIEWER1))),
        AV_CODEC_ID_HDMV_PGS_SUBTITLE => Some(Box::new(rustmpeg_codecs_video::pgssub::PgsSubDecoder::new())),
        AV_CODEC_ID_DVB_SUBTITLE => Some(Box::new(rustmpeg_codecs_video::dvbsub::DvbSubDecoder::new())),
        AV_CODEC_ID_DVD_SUBTITLE => Some(Box::new(rustmpeg_codecs_video::dvdsub::DvdSubDecoder::new())),
        AV_CODEC_ID_MOV_TEXT => Some(Box::new(rustmpeg_codecs_video::movtext::MovTextDecoder::new())),
        AV_CODEC_ID_XSUB => Some(Box::new(rustmpeg_codecs_video::xsub::XsubDecoder::new())),
        AV_CODEC_ID_YUV4 => Some(Box::new(rustmpeg_codecs_video::yuv4dec::Yuv4Decoder::new())),
        AV_CODEC_ID_PDV => Some(Box::new(rustmpeg_codecs_video::pdvdec::PdvDecoder::new())),
        AV_CODEC_ID_DDS => Some(Box::new(rustmpeg_codecs_video::dds::DdsDecoder::new())),
        AV_CODEC_ID_VMNC => Some(Box::new(rustmpeg_codecs_video::vmnc::VmncDecoder::new())),
        AV_CODEC_ID_TDSC => Some(Box::new(rustmpeg_codecs_video::tdsc::TdscDecoder::new())),
        AV_CODEC_ID_TARGA => Some(Box::new(rustmpeg_codecs_video::targa::TargaDecoder::new())),
        AV_CODEC_ID_XPM => Some(Box::new(rustmpeg_codecs_video::xpm::XpmDecoder::new())),
        AV_CODEC_ID_ASS => Some(Box::new(rustmpeg_codecs_video::subtitles::AssSubtitleDecoder::new())),
        AV_CODEC_ID_SUBVIEWER => Some(Box::new(rustmpeg_codecs_video::subtitles::SubViewerDecoder::new())),
        AV_CODEC_ID_REALTEXT => Some(Box::new(rustmpeg_codecs_video::subtitles::RealTextDecoder::new())),
        AV_CODEC_ID_MPL2 => Some(Box::new(rustmpeg_codecs_video::subtitles::Mpl2Decoder::new())),
        AV_CODEC_ID_SUBRIP => Some(Box::new(rustmpeg_codecs_video::subtitles::SrtSubtitleDecoder::new())),
        AV_CODEC_ID_MICRODVD => Some(Box::new(rustmpeg_codecs_video::subtitles::MicroDvdDecoder::new())),
        AV_CODEC_ID_WEBVTT => Some(Box::new(rustmpeg_codecs_video::subtitles::WebVttDecoder::new())),
        AV_CODEC_ID_JACOSUB => Some(Box::new(rustmpeg_codecs_video::subtitles::JacoSubDecoder::new())),
        AV_CODEC_ID_SAMI => Some(Box::new(rustmpeg_codecs_video::subtitles::SamiDecoder::new())),
        AV_CODEC_ID_CLEARVIDEO => Some(Box::new(rustmpeg_codecs_video::clearvideo::ClearVideoDecoder::new())),
        AV_CODEC_ID_INTERPLAY_VIDEO => Some(Box::new(rustmpeg_codecs_video::interplay::InterplayDecoder::new())),
        AV_CODEC_ID_TARGA_Y216 => Some(Box::new(rustmpeg_codecs_video::y216::Y216Decoder::new())),
        AV_CODEC_ID_Y41P => Some(Box::new(rustmpeg_codecs_video::y41p::Y41pDecoder::new())),
        AV_CODEC_ID_AVRN => Some(Box::new(rustmpeg_codecs_video::avrn::AvrnDecoder::new())),
        AV_CODEC_ID_SGIRLE => Some(Box::new(rustmpeg_codecs_video::sgirle::SgiRleDecoder::new())),
        AV_CODEC_ID_BETHSOFTVID => Some(Box::new(rustmpeg_codecs_video::bethsoft::BethsoftDecoder::new())),
        AV_CODEC_ID_FLASHSV => Some(Box::new(rustmpeg_codecs_video::flashsv::FlashSvDecoder::new())),
        AV_CODEC_ID_FLASHSV2 => Some(Box::new(rustmpeg_codecs_video::flashsv::FlashSvDecoder::new_v2())),
        AV_CODEC_ID_INDEO2 => Some(Box::new(rustmpeg_codecs_video::indeo2::Indeo2Decoder::new())),
        AV_CODEC_ID_INDEO4 => Some(Box::new(rustmpeg_codecs_video::indeo4::Indeo4Decoder::new())),
        AV_CODEC_ID_INDEO5 => Some(Box::new(rustmpeg_codecs_video::indeo5::Indeo5Decoder::new())),
        AV_CODEC_ID_RAWVIDEO => Some(Box::new(rustmpeg_codecs_video::RawvideoDecoder::new())),
        AV_CODEC_ID_APE => Some(Box::new(rustmpeg_codecs_audio::ApeDecoder::new())),
        AV_CODEC_ID_VORBIS => Some(Box::new(rustmpeg_codecs_audio::vorbis::VorbisDecoder::new())),
        AV_CODEC_ID_WMAV1 | AV_CODEC_ID_WMAV2 => {
            Some(Box::new(rustmpeg_codecs_audio::wma::WmaDecoder::new()))
        }
        AV_CODEC_ID_DTS => Some(Box::new(rustmpeg_codecs_audio::dca::DcaDecoder::new())),
        AV_CODEC_ID_H263 | AV_CODEC_ID_H263P => {
            Some(Box::new(rustmpeg_codecs_video::h263::H263Decoder::new()))
        }
        AV_CODEC_ID_H261 => Some(Box::new(rustmpeg_codecs_video::h261::H261Decoder::new())),
        AV_CODEC_ID_JPEG2000 => Some(Box::new(rustmpeg_codecs_image::jpeg2000::Jpeg2000Decoder::new())),
        AV_CODEC_ID_MPEG1VIDEO | AV_CODEC_ID_MPEG2VIDEO => {
            Some(Box::new(rustmpeg_codecs_video::mpeg12::Mpeg12Decoder::new()))
        }
        AV_CODEC_ID_MPEG4 => Some(Box::new(rustmpeg_codecs_video::mpeg4::Mpeg4Decoder::new())),
        AV_CODEC_ID_WMAPRO => Some(Box::new(rustmpeg_codecs_audio::wmapro::WmaProDecoder::new())),
        AV_CODEC_ID_ALAC => Some(Box::new(rustmpeg_codecs_audio::alac::AlacDecoder::new())),
        AV_CODEC_ID_SPEEDHQ => Some(Box::new(rustmpeg_codecs_video::speedhq::SpeedHqDecoder::new())),
        AV_CODEC_ID_JPEGLS => Some(Box::new(rustmpeg_codecs_video::jpegls::JpegLsDecoder::new())),
        AV_CODEC_ID_EXR => Some(Box::new(rustmpeg_codecs_image::exr::ExrDecoder::new())),
        AV_CODEC_ID_TIFF => Some(Box::new(rustmpeg_codecs_image::tiff::TiffDecoder::new())),
        AV_CODEC_ID_THEORA | AV_CODEC_ID_VP3 | AV_CODEC_ID_VP4 => {
            Some(Box::new(rustmpeg_codecs_video::vp3::Vp3Decoder::new()))
        }
        AV_CODEC_ID_MLP | AV_CODEC_ID_TRUEHD => {
            Some(Box::new(rustmpeg_codecs_audio::mlp::MlpDecoder::new()))
        }
        _ => None,
    }
}

fn target_pcm(codec_name: &str) -> Option<(i32, i32)> {
    Some(match codec_name {
        "pcm_s16le" => (AV_CODEC_ID_PCM_S16LE, AV_SAMPLE_FMT_S16),
        "pcm_s32le" => (AV_CODEC_ID_PCM_S32LE, AV_SAMPLE_FMT_S32),
        "pcm_u8" => (AV_CODEC_ID_PCM_U8, AV_SAMPLE_FMT_U8),
        "pcm_f32le" => (AV_CODEC_ID_PCM_F32LE, AV_SAMPLE_FMT_FLT),
        "pcm_s24le" => (AV_CODEC_ID_PCM_S24LE, AV_SAMPLE_FMT_S32),
        "pcm_s64le" => (AV_CODEC_ID_PCM_S64LE, AV_SAMPLE_FMT_S64),
        "pcm_f64le" => (AV_CODEC_ID_PCM_F64LE, AV_SAMPLE_FMT_DBL),
        _ => return None,
    })
}

/// Streaming rate conversion of decoded frames to `out_fmt` at
/// `target_rate` (packed or planar), incl. sinc tail flush. Uniform
/// input format assumed (true for decoded streams).
fn convert_resample_stream(
    frames: &[AVFrame],
    out_fmt: i32,
    target_rate: i32,
    out: &mut Vec<AVFrame>,
) -> Result<(), String> {
    let first = frames.first().ok_or("no frames")?;
    let ch = first.channels.max(1);
    let in_fmt = first.format;
    let in_rate = first.sample_rate.max(1);
    let in_planar = av_sample_fmt_is_planar(in_fmt);
    let out_planar = av_sample_fmt_is_planar(out_fmt);
    let out_bps = av_get_bytes_per_sample(out_fmt) as usize;
    let mut swr = SwrContext::alloc_set_opts(
        (1u64 << ch) - 1,
        out_fmt,
        target_rate,
        (1u64 << ch) - 1,
        in_fmt,
        in_rate,
    )
    .map_err(|c| av_err2str(c))?;
    let make_frame = |pts: i64, produced: i32, planes: Vec<Vec<u8>>| -> AVFrame {
        let mut nf = AVFrame::new();
        nf.format = out_fmt;
        nf.nb_samples = produced;
        nf.channels = ch;
        nf.sample_rate = target_rate;
        nf.channel_layout = first.channel_layout;
        nf.pts = pts;
        nf.time_base = AVRational::new(1, target_rate);
        nf.pkt_duration = produced as i64;
        if out_planar {
            for c in 0..ch as usize {
                nf.linesize[c] = planes[c].len() as i32;
                nf.buf[c] = Some(AVBuffer::from_bytes(&planes[c]));
            }
        } else {
            let buf = planes.into_iter().next().unwrap_or_default();
            nf.linesize[0] = buf.len() as i32;
            nf.buf[0] = Some(AVBuffer::from_bytes(&buf));
        }
        nf
    };
    for f in frames {
        let n = f.nb_samples.max(0) as i64;
        let cap = (swr.get_out_samples(n) + 8192).max(0) as usize;
        let in_slices: Vec<&[u8]> = if in_planar {
            (0..ch as usize).map(|c| f.plane(c)).collect()
        } else {
            vec![f.plane(0)]
        };
        let mut planes: Vec<Vec<u8>> = if out_planar {
            vec![vec![0u8; cap * out_bps]; ch as usize]
        } else {
            vec![vec![0u8; cap * ch as usize * out_bps]]
        };
        let produced = {
            let mut dst: Vec<&mut [u8]> = planes.iter_mut().map(|v| v.as_mut_slice()).collect();
            swr.convert(&mut dst, cap as i32, &in_slices, f.nb_samples)
                .map_err(|c| av_err2str(c))?
        };
        if produced <= 0 {
            continue;
        }
        for v in planes.iter_mut() {
            let keep = if out_planar {
                produced as usize * out_bps
            } else {
                produced as usize * ch as usize * out_bps
            };
            v.truncate(keep);
        }
        out.push(make_frame(f.pts, produced, planes));
    }
    // flush sinc tail
    loop {
        let cap = 16384usize;
        let mut planes: Vec<Vec<u8>> = if out_planar {
            vec![vec![0u8; cap * out_bps]; ch as usize]
        } else {
            vec![vec![0u8; cap * ch as usize * out_bps]]
        };
        let produced = {
            let mut dst: Vec<&mut [u8]> = planes.iter_mut().map(|v| v.as_mut_slice()).collect();
            swr.flush_convert(&mut dst, cap as i32)
                .map_err(|c| av_err2str(c))?
        };
        if produced <= 0 {
            break;
        }
        for v in planes.iter_mut() {
            let keep = if out_planar {
                produced as usize * out_bps
            } else {
                produced as usize * ch as usize * out_bps
            };
            v.truncate(keep);
        }
        let last_pts = out.last().map(|f| f.pts + f.pkt_duration).unwrap_or(0);
        out.push(make_frame(last_pts, produced, planes));
    }
    Ok(())
}

pub fn run_media_transcode(cmd: &ParsedCommand) -> Result<i32, String> {
    let input = &cmd.inputs[0];
    let output = &cmd.outputs[0];
    let out_path = std::path::Path::new(&output.url);
    if out_path.exists() && !cmd.overwrite {
        return Err(format!("{}: File exists, aborting.\nTo overwrite, use '-y' option.", output.url));
    }
    let data = std::fs::read(&input.url)
        .map_err(|e| format!("{}: {}", input.url, crate::transcode::io_error_string_pub(&e)))?;
    // Explicit input format (-f) wins over content probing, like upstream.
    let forced = match input.format.as_deref() {
        Some("g726") => Some(Container::G726),
        Some("g726le") => Some(Container::G726Le),
        Some("g722") => Some(Container::G722),
        _ => None,
    };
    let container = forced.unwrap_or_else(|| probe_container(&data));
    if container == Container::Unknown {
        return Err(format!("{}: Invalid data found when processing input", input.url));
    }
    let g726_code_size: i32 = input
        .options
        .get("code_size")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let g726_sample_rate: i32 = input
        .options
        .get("sample_rate")
        .or_else(|| input.options.get("ar"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(8000);
    let _ = &container;
    let mut in_ctx = AVFormatContext::new(&input.url);
    let (_demux, pkts) = demux_all(container, &data, &mut in_ctx, g726_code_size, g726_sample_rate)
        .map_err(|c| format!("{}: {}", input.url, av_err2str(c)))?;
    if in_ctx.streams.is_empty() {
        return Err(format!("{}: Invalid data found when processing input", input.url));
    }
    // audio stream selection: first audio stream (auto-selection subset)
    let audio_idx = in_ctx
        .streams
        .iter()
        .position(|s| s.codecpar.codec_type == AVMEDIA_TYPE_AUDIO);
    let audio_idx = match audio_idx {
        Some(i) => i,
        None => {
            // no audio: stream copy all packets to matching output container if possible
            return stream_copy(cmd, container, &in_ctx, &pkts);
        }
    };
    let in_par = in_ctx.streams[audio_idx].codecpar.clone();
    let codec_opt = output
        .codecs
        .get("a")
        .or_else(|| output.codecs.get("s"))
        .cloned();
    let codec_name = codec_opt.as_deref().unwrap_or("copy");
    let is_copy = codec_name == "copy";

    // output format by -f or extension
    let out_fmt_name = output.format.clone().unwrap_or_default();
    let out_url_l = output.url.to_lowercase();
    let out_container = if !out_fmt_name.is_empty() {
        match out_fmt_name.as_str() {
            "wav" => Container::Wav,
            "matroska" | "webm" => Container::Matroska,
            "mp4" | "mov" | "m4a" => Container::Mp4,
            "flac" => Container::Flac,
            "ac3" | "eac3" => Container::Ac3,
            "mp3" | "mp2" | "mpa" | "m2a" => Container::Mp3,
            "tta" => Container::Tta,
            "g726" => Container::G726,
            "g726le" => Container::G726Le,
            "wv" => Container::Wavpack,
            _ => Container::Unknown,
        }
    } else if out_url_l.ends_with(".wav") {
        Container::Wav
    } else if out_url_l.ends_with(".mkv") || out_url_l.ends_with(".webm") {
        Container::Matroska
    } else if out_url_l.ends_with(".mp4") || out_url_l.ends_with(".m4a") || out_url_l.ends_with(".mov") {
        Container::Mp4
    } else if out_url_l.ends_with(".flac") {
        Container::Flac
    } else if out_url_l.ends_with(".ac3") || out_url_l.ends_with(".eac3") {
        Container::Ac3
    } else if out_url_l.ends_with(".mp3") || out_url_l.ends_with(".mp2") || out_url_l.ends_with(".mpa") || out_url_l.ends_with(".m2a") {
        Container::Mp3
    } else if out_url_l.ends_with(".tta") {
        Container::Tta
    } else {
        Container::Wav
    };
    if out_container == Container::Unknown {
        return Err(format!("Unknown format '{}'", out_fmt_name));
    }

    if is_copy {
        return stream_copy_to(cmd, container, out_container, &in_ctx, &pkts, Some(audio_idx));
    }

    // decode audio -> frames
    let mut dec = match make_decoder(in_par.codec_id) {
        Some(d) => d,
        None => {
            return Err(format!(
                "Decoder (codec {}) not supported in rustmpeg wave",
                in_par.codec_id
            ))
        }
    };
    dec.open(&in_par).map_err(|c| format!("Error opening decoder for stream #0:0: {}", av_err2str(c)))?;
    let mut frames: Vec<AVFrame> = Vec::new();
    for p in pkts.iter().filter(|p| p.stream_index == audio_idx as i32) {
        dec.send_packet(Some(p)).map_err(|c| format!("Error submitting packet: {}", av_err2str(c)))?;
        loop {
            match dec.receive_frame() {
                Ok(f) => frames.push(f),
                Err(e) if e == rustmpeg_codec_core::traits::AVERROR_EAGAIN => break,
                Err(e) if e == AVERROR_EOF => break,
                Err(e) => return Err(format!("Error decoding: {}", av_err2str(e))),
            }
        }
    }
    dec.send_packet(None).ok();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(_) => break,
        }
    }
    // Trim priming/trailing padding declared by the demuxer (e.g. MP3
    // LAME gapless info: initial_padding includes decoder delay).
    trim_frame_padding(&mut frames, in_par.initial_padding, in_par.trailing_padding);

    // FLAC encode: lossless re-encode of decoded frames (16-bit encoder;
    // frames converted to s16p planes via swresample when needed, then
    // FlacEncoder emits a complete fLaC stream).
    if codec_name == "flac" {
        let out_rate_req: Option<i32> = output.options.get("ar").and_then(|s| s.parse().ok());
        let rate = frames.first().map(|f| f.sample_rate).unwrap_or(in_par.sample_rate);
        if let Some(r) = out_rate_req {
            if r != rate && rate > 0 {
                // resample to s16p at target rate first (sinc + flush)
                let mut rs: Vec<AVFrame> = Vec::new();
                convert_resample_stream(&frames, AV_SAMPLE_FMT_S16P, r, &mut rs)?;
                frames = rs;
            }
        }
        let rate = frames.first().map(|f| f.sample_rate).unwrap_or(in_par.sample_rate);
        let ch = in_par.ch_layout.nb_channels.max(1) as usize;
        if ch > 2 {
            return Err("FlacEncoder: only 1|2 channels supported (16-bit subset)".to_string());
        }
        let mut by_ch: Vec<Vec<i16>> = vec![Vec::new(); ch];
        for f in &frames {
            let n = f.nb_samples.max(0) as usize;
            if f.format == AV_SAMPLE_FMT_S16P {
                for c in 0..ch {
                    let plane = f.plane(c);
                    for i in 0..n {
                        by_ch[c].push(i16::from_le_bytes([
                            plane.get(2 * i).copied().unwrap_or(0),
                            plane.get(2 * i + 1).copied().unwrap_or(0),
                        ]));
                    }
                }
            } else {
                let mut swr = SwrContext::alloc_set_opts(
                    (1u64 << ch) - 1,
                    AV_SAMPLE_FMT_S16P,
                    f.sample_rate.max(1),
                    (1u64 << ch) - 1,
                    f.format,
                    f.sample_rate.max(1),
                )
                .map_err(|c| av_err2str(c))?;
                let in_planar = av_sample_fmt_is_planar(f.format);
                let mut planes: Vec<Vec<u8>> = vec![vec![0u8; n * 2]; ch];
                if in_planar {
                    let src: Vec<&[u8]> = (0..ch).map(|c| f.plane(c)).collect();
                    let mut dst: Vec<&mut [u8]> = planes.iter_mut().map(|v| v.as_mut_slice()).collect();
                    swr.convert(&mut dst, n as i32, &src, n as i32)
                        .map_err(|c| av_err2str(c))?;
                } else {
                    let mut dst: Vec<&mut [u8]> = planes.iter_mut().map(|v| v.as_mut_slice()).collect();
                    swr.convert(&mut dst, n as i32, &[f.plane(0)], n as i32)
                        .map_err(|c| av_err2str(c))?;
                }
                for c in 0..ch {
                    for i in 0..n {
                        by_ch[c].push(i16::from_le_bytes([
                            planes[c][2 * i],
                            planes[c][2 * i + 1],
                        ]));
                    }
                }
            }
        }
        let src_planar: Vec<i16> = by_ch.concat();
        let stream = FlacEncoder::new()
            .try_encode(&src_planar, ch, rate.max(1))
            .map_err(|c| av_err2str(c))?;
        std::fs::write(&output.url, &stream)
            .map_err(|e| format!("{}: {}", output.url, crate::transcode::io_error_string_pub(&e)))?;
        return Ok(0);
    }

    // target pcm codec
    let (out_codec_id, out_fmt) = match target_pcm(codec_name) {
        Some(v) => v,
        None => return Err(format!("Unknown encoder '{}'", codec_name)),
    };
    let _ = out_codec_id;

    // resample/convert frames to out_fmt at target rate (-ar via the
    // Kaiser sinc resampler in SwrContext, with flush tail matching
    // C's delayed-output semantics).
    let out_rate_req: Option<i32> = output.options.get("ar").and_then(|s| s.parse().ok());
    let in_rate = frames.first().map(|f| f.sample_rate).unwrap_or(in_par.sample_rate);
    let target_rate = out_rate_req.unwrap_or(in_rate);
    let mut conv_frames: Vec<AVFrame> = Vec::new();
    if target_rate == in_rate {
        for f in &frames {
            if f.format == out_fmt {
                conv_frames.push(f.clone_ref());
                continue;
            }
            let ch = f.channels.max(1);
            let mut swr = SwrContext::alloc_set_opts(
                (1u64 << ch) - 1,
                out_fmt,
                f.sample_rate.max(1),
                (1u64 << ch) - 1,
                f.format,
                f.sample_rate.max(1),
            )
            .map_err(|c| av_err2str(c))?;
            let out_bps = av_get_bytes_per_sample(out_fmt) as usize;
            let n = f.nb_samples.max(0) as usize;
            let mut buf = vec![0u8; n * ch as usize * out_bps];
            let produced_planar = av_sample_fmt_is_planar(f.format);
            if produced_planar {
                let in_bps = av_get_bytes_per_sample(f.format) as usize;
                let mut packed_planes: Vec<Vec<u8>> = Vec::new();
                for c in 0..ch as usize {
                    let mut pb = vec![0u8; n * out_bps];
                    rustmpeg_swresample::convert_buffer(
                        av_get_packed_sample_fmt(out_fmt),
                        av_get_packed_sample_fmt(f.format),
                        f.plane(c),
                        in_bps,
                        &mut pb,
                        out_bps,
                        n,
                    );
                    packed_planes.push(pb);
                }
                for i in 0..n {
                    for c in 0..ch as usize {
                        let off = (i * ch as usize + c) * out_bps;
                        buf[off..off + out_bps]
                            .copy_from_slice(&packed_planes[c][i * out_bps..(i + 1) * out_bps]);
                    }
                }
            } else {
                swr.convert(&mut [&mut buf], f.nb_samples, &[f.plane(0)], f.nb_samples)
                    .map_err(|c| av_err2str(c))?;
            }
            let mut nf = AVFrame::new();
            nf.format = out_fmt;
            nf.nb_samples = f.nb_samples;
            nf.channels = ch;
            nf.sample_rate = f.sample_rate;
            nf.channel_layout = f.channel_layout;
            nf.pts = f.pts;
            nf.time_base = f.time_base;
            nf.pkt_duration = f.pkt_duration;
            nf.buf[0] = Some(AVBuffer::from_bytes(&buf));
            nf.linesize[0] = buf.len() as i32;
            conv_frames.push(nf);
        }
    } else {
        convert_resample_stream(&frames, out_fmt, target_rate, &mut conv_frames)?;
    }

    // encode via PCM encoder then mux by container
    let mut enc_par = in_par.clone();
    enc_par.codec_id = out_codec_id;
    enc_par.format = out_fmt;
    enc_par.sample_rate = target_rate;
    let mut enc = PcmEncoder::new(out_codec_id).ok_or("Unknown encoder")?;
    use rustmpeg_codec_core::traits::Encoder as _;
    enc.open(&enc_par).map_err(|c| av_err2str(c))?;
    let mut out_pkts: Vec<AVPacket> = Vec::new();
    for f in &conv_frames {
        enc.send_frame(Some(f)).map_err(|c| av_err2str(c))?;
        loop {
            match enc.receive_packet() {
                Ok(p) => out_pkts.push(p),
                Err(e) if e == rustmpeg_codec_core::traits::AVERROR_EAGAIN => break,
                Err(_) => break,
            }
        }
    }
    enc.send_frame(None).ok();
    loop {
        match enc.receive_packet() {
            Ok(p) => out_pkts.push(p),
            Err(_) => break,
        }
    }

    mux_packets(cmd, out_container, &in_ctx, audio_idx, &out_pkts, out_codec_id, out_fmt, target_rate)
}

fn stream_copy(
    cmd: &ParsedCommand,
    container: Container,
    in_ctx: &AVFormatContext,
    pkts: &[AVPacket],
) -> Result<i32, String> {
    stream_copy_to(cmd, container, probe_output_container(cmd), in_ctx, pkts, None)
}

fn probe_output_container(cmd: &ParsedCommand) -> Container {
    let output = &cmd.outputs[0];
    let f = output.format.as_deref().unwrap_or("");
    let url = output.url.to_lowercase();
    match f {
        "wav" => Container::Wav,
        "matroska" | "webm" => Container::Matroska,
        "mp4" | "mov" | "m4a" => Container::Mp4,
        "flac" => Container::Flac,
        "ac3" | "eac3" => Container::Ac3,
        "mp3" | "mp2" | "mpa" | "m2a" => Container::Mp3,
        "tta" => Container::Tta,
        "g726" => Container::G726,
        "g726le" => Container::G726Le,
        "wv" => Container::Wavpack,
        _ => {
            if url.ends_with(".mkv") || url.ends_with(".webm") {
                Container::Matroska
            } else if url.ends_with(".mp4") || url.ends_with(".m4a") || url.ends_with(".mov") {
                Container::Mp4
            } else if url.ends_with(".flac") {
                Container::Flac
            } else if url.ends_with(".ac3") || url.ends_with(".eac3") {
                Container::Ac3
            } else if url.ends_with(".mp3") || url.ends_with(".mp2") || url.ends_with(".mpa") || url.ends_with(".m2a") {
                Container::Mp3
            } else if url.ends_with(".tta") {
                Container::Tta
            } else {
                Container::Wav
            }
        }
    }
}

fn stream_copy_to(
    cmd: &ParsedCommand,
    _in_container: Container,
    out_container: Container,
    in_ctx: &AVFormatContext,
    pkts: &[AVPacket],
    only_audio: Option<usize>,
) -> Result<i32, String> {
    let sel: Vec<AVPacket> = pkts
        .iter()
        .filter(|p| only_audio.map_or(true, |ai| p.stream_index == ai as i32))
        .cloned()
        .collect();
    let audio_idx = only_audio.unwrap_or(0);
    let par = in_ctx.streams.get(audio_idx).map(|s| s.codecpar.clone());
    let (codec_id, fmt) = par
        .as_ref()
        .map(|p| (p.codec_id, p.format))
        .unwrap_or((AV_CODEC_ID_PCM_S16LE, AV_SAMPLE_FMT_S16));
    mux_packets(cmd, out_container, in_ctx, audio_idx, &sel, codec_id, fmt, par.as_ref().map(|p| p.sample_rate).unwrap_or(0))
}

fn mux_packets(
    cmd: &ParsedCommand,
    out_container: Container,
    in_ctx: &AVFormatContext,
    audio_idx: usize,
    pkts: &[AVPacket],
    out_codec_id: i32,
    out_fmt: i32,
    out_rate: i32,
) -> Result<i32, String> {
    let output = &cmd.outputs[0];
    let in_par = &in_ctx.streams[audio_idx].codecpar;
    let mut out_ctx = AVFormatContext::new(&output.url);
    {
        let st = out_ctx.new_stream();
        st.codecpar.codec_id = out_codec_id;
        st.codecpar.codec_type = AVMEDIA_TYPE_AUDIO;
        st.codecpar.format = out_fmt;
        st.codecpar.sample_rate = if out_rate > 0 { out_rate } else { in_par.sample_rate };
        st.codecpar.ch_layout = in_par.ch_layout;
        st.codecpar.codec_tag = wav_tag_for(out_codec_id);
        st.codecpar.extradata = in_par.extradata.clone();
        let bps = av_get_bytes_per_sample(out_fmt);
        st.codecpar.block_align = bps * in_par.ch_layout.nb_channels.max(1);
        st.time_base = if out_rate > 0 && out_rate != in_par.sample_rate {
            AVRational::new(1, out_rate)
        } else {
            in_ctx.streams[audio_idx].time_base
        };
        if st.time_base.den == 0 {
            st.time_base = AVRational::new(1, st.codecpar.sample_rate.max(1));
        }
    }
    out_ctx.duration = in_ctx.duration;
    let mut oio = MemoryIo::new_writable();
    let mut bytes: Vec<u8>;
    match out_container {
        Container::Wav => {
            let mut mux = WavMuxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
            // patch sizes (data pos = find "data" box content start)
            let data_pos = find_data_pos(&bytes);
            if let Some(dp) = data_pos {
                if bytes.len() >= 8 {
                    let fs = (bytes.len() as u32).saturating_sub(8);
                    bytes[4..8].copy_from_slice(&fs.to_le_bytes());
                }
                let off = dp - 4;
                let ds = (bytes.len() as i64 - dp as i64).max(0) as u32;
                if off + 4 <= bytes.len() {
                    bytes[off..off + 4].copy_from_slice(&ds.to_le_bytes());
                }
            }
            bytes = fix_wav_fmt_chunk(bytes);
        }
        Container::Matroska => {
            let mut mux = rustmpeg_formats_matroska::MatroskaMuxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
            let dur_ms = ctx_duration_ms(in_ctx, pkts);
            rustmpeg_formats_matroska::mux::finish_buffer(&mut bytes, &mux, dur_ms);
        }
        Container::Mp4 => {
            let mut mux = rustmpeg_formats_mp4::MovMuxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                let mut q = p.clone();
                if q.stream_index < 0 {
                    q.stream_index = 0;
                }
                mux.write_packet(&mut out_ctx, &mut oio, &q).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
            rustmpeg_formats_mp4::mux::finish_buffer(&mut bytes, &out_ctx, &mux);
        }
        Container::Flac => {
            let mut mux = rustmpeg_formats_flac::FlacMuxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::Ac3 => {
            let mut mux = rustmpeg_formats_ac3::Ac3Muxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::Mp3 => {
            let mut mux = rustmpeg_formats_mp3::Mp3Muxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::Tta => {
            let mut mux = rustmpeg_formats_tta::TtaMuxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::G726 | Container::G726Le => {
            let mut mux = rustmpeg_formats_raw::G726Muxer::new(out_container == Container::G726Le);
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::Wavpack => {
            let mut mux = rustmpeg_formats_wavpack::WavpackMuxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::G722 => {
            let mut mux = rustmpeg_formats_raw::G722Muxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::Shorten => {
            let mut mux = rustmpeg_formats_raw::ShortenMuxer::new();
            mux.write_header(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            for p in pkts {
                mux.write_packet(&mut out_ctx, &mut oio, p).map_err(|c| av_err2str(c))?;
            }
            mux.write_trailer(&mut out_ctx, &mut oio).map_err(|c| av_err2str(c))?;
            bytes = oio.into_bytes();
        }
        Container::Unknown | Container::Avi => return Err("Unknown output format".to_string()),
    }
    std::fs::write(&output.url, &bytes)
        .map_err(|e| format!("{}: {}", output.url, crate::transcode::io_error_string_pub(&e)))?;
    Ok(0)
}

fn wav_tag_for(codec_id: i32) -> u32 {
    match codec_id {
        AV_CODEC_ID_PCM_F32LE | AV_CODEC_ID_PCM_F64LE => 0x0003,
        _ => 0x0001,
    }
}

fn ctx_duration_ms(ctx: &AVFormatContext, pkts: &[AVPacket]) -> f64 {
    if ctx.duration != AV_NOPTS_VALUE && ctx.duration > 0 {
        return ctx.duration as f64 / 1000.0;
    }
    let _ = pkts;
    0.0
}

fn find_data_pos(buf: &[u8]) -> Option<usize> {
    // walk sub-boxes after RIFF/WAVE (12-byte header) to find data content start (v2)
    let mut pos = 12usize;
    while pos + 8 <= buf.len() {
        // RIFF chunks are id(4) + size(4) (not MP4 size-first)
        let sz = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &buf[pos..pos + 4] == b"data" {
            return Some(pos + 8);
        }
        if sz < 8 { break; }
        pos += 8 + sz + (sz & 1);
    }
    None
}

fn fix_wav_fmt_chunk(buf: Vec<u8>) -> Vec<u8> {
    // WavMuxer emits canonical fmt (size before payload) after wave-4 fix; verify heuristic no-op mostly.
    // Reuse formats-wav behavior: nothing to fix (kept for parity with transcode.rs helper).
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_probe_heuristics() {
        assert_eq!(probe_container(b"RIFF....WAVE"), Container::Unknown); // too short for wav probe (>32 needed)
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&[0u8; 4]);
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&[0u8; 24]);
        assert_eq!(probe_container(&wav), Container::Wav);
    }
}
