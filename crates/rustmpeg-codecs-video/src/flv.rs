//! FLV / Sorenson Spark / Sorenson H.263 decoder - port of
//! `libavcodec/flvdec.c`.
//!
//! The decoder reuses the H.263 frame decoder (`h263_impl.rs`, a port of
//! `h263dec.c` + `ituh263dec.c`); the FLV-specific pieces are the picture
//! header parser (`ff_flv_decode_picture_header`) and the FLV AC escape
//! coding, both implemented in the shared H.263 state exactly as upstream
//! shares `H263DecContext` between `h263dec.c` and `flvdec.c`.
//!
//! AVCodecContext options that the common `Decoder` trait does not expose
//! (debug flags, `AV_EF_*` err_recognition, skip_frame) take their default
//! values, matching a default ffmpeg invocation.

use crate::h263::H263Decoder;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_FLV1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::{AVFrame, AVPacket};

/// FLV1 decoder (`ff_flv_decoder`).
#[derive(Default)]
pub struct FlvDecoder {
    inner: H263Decoder,
}

impl FlvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: H263Decoder::new_flv(),
        }
    }
}

impl Decoder for FlvDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.inner.open(par)
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        self.inner.send_packet(packet)
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        self.inner.receive_frame()
    }

    fn flush(&mut self) {
        self.inner.flush();
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_FLV1
    }

    fn name(&self) -> &'static str {
        "flv"
    }
}
