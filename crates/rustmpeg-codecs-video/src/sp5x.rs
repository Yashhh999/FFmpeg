//! SP5X / AMV decoder (sp5xdec.c): recodes the packet into a JPEG stream
//! (synthetic DQT/DHT/SOF/SOS headers) and decodes via the MJPEG decoder.

use crate::mjpeg::MjpegDecoder;
use crate::sp5x_tables as T;
use rustmpeg_codec_core::codec_id::{AV_CODEC_ID_AMV, AV_CODEC_ID_SP5X};
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{AVFrame, AVPacket, AVERROR_INVALIDDATA};

pub struct Sp5xDecoder {
    inner: MjpegDecoder,
    width: i32,
    height: i32,
    is_amv: bool,
}

impl Default for Sp5xDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Sp5xDecoder {
    pub fn new() -> Self {
        Sp5xDecoder { inner: MjpegDecoder::new(), width: 0, height: 0, is_amv: false }
    }

    fn recode(&self, buf: &[u8], out: &mut Vec<u8>) {
        out.push(0xFF);
        out.push(0xD8);
        // DQT with qscale-5 tables patched in
        let mut dqt = T::SP5X_DQT.to_vec();
        if dqt.len() >= 70 + 64 {
            dqt[5..5 + 64].copy_from_slice(&T::SP5X_QSCALE5[0]);
            dqt[70..70 + 64].copy_from_slice(&T::SP5X_QSCALE5[1]);
        }
        out.extend_from_slice(&dqt);
        out.extend_from_slice(T::SP5X_DHT);
        let mut sof = T::SP5X_SOF.to_vec();
        if sof.len() >= 9 {
            sof[5] = (self.height >> 8) as u8;
            sof[6] = self.height as u8;
            sof[7] = (self.width >> 8) as u8;
            sof[8] = self.width as u8;
        }
        out.extend_from_slice(&sof);
        out.extend_from_slice(T::SP5X_SOS);
        if self.is_amv {
            if buf.len() > 4 {
                out.extend_from_slice(&buf[2..buf.len() - 2]);
            }
        } else {
            let mut i = 14usize;
            while i < buf.len() {
                out.push(buf[i]);
                if buf[i] == 0xFF {
                    out.push(0);
                }
                i += 1;
            }
        }
        out.push(0xFF);
        out.push(0xD9);
    }
}

impl Decoder for Sp5xDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.is_amv = par.codec_id == AV_CODEC_ID_AMV;
        self.inner.open(par)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => self.inner.send_packet(None),
            Some(pkt) => {
                if self.width == 0 || self.height == 0 {
                    return Err(-1);
                }
                let mut recoded = Vec::with_capacity(pkt.data().len() + 1024);
                self.recode(pkt.data(), &mut recoded);
                let jpkt = AVPacket::new(&recoded);
                match self.inner.send_packet(Some(&jpkt)) {
                    Ok(()) => Ok(()),
                    Err(e) => Err(if e == AVERROR_INVALIDDATA { e } else { e }),
                }
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        self.inner.receive_frame()
    }

    fn codec_id(&self) -> i32 {
        if self.is_amv { AV_CODEC_ID_AMV } else { AV_CODEC_ID_SP5X }
    }

    fn name(&self) -> &'static str {
        "sp5x"
    }
}
