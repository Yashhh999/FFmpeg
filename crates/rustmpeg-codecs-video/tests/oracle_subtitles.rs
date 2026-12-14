//! Text subtitle decoder tests (synthetic packets).

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_codecs_video::subtitles::*;
use rustmpeg_util::AVPacket;

fn run<D: Decoder>(mut d: D, id: i32, text: &[u8]) -> String {
    let par = AVCodecParameters::new(3, id);
    d.open(&par).unwrap();
    d.send_packet(Some(&AVPacket::new(text))).unwrap();
    let f = d.receive_frame().unwrap();
    String::from_utf8_lossy(f.plane(0)).into_owned()
}

#[test]
fn ass_passthrough() {
    let out = run(AssSubtitleDecoder::new(), AV_CODEC_ID_ASS, b"Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello");
    assert_eq!(out, "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello");
}

#[test]
fn subviewer_br() {
    let out = run(SubViewerDecoder::new(), AV_CODEC_ID_SUBVIEWER, b"Line one[br]Line two");
    assert_eq!(out, r"Line one\NLine two");
}

#[test]
fn realtext_markup() {
    let out = run(RealTextDecoder::new(), AV_CODEC_ID_REALTEXT, b"Hello   <b>world</b><br>next");
    assert_eq!(out, r"Hello world\Nnext");
}

#[test]
fn mpl2_styles() {
    let out = run(Mpl2Decoder::new(), AV_CODEC_ID_MPL2, b"/italic|plain");
    assert!(out.contains("italic"), "{out}");
    assert!(out.contains("plain"), "{out}");
    assert!(out.contains(r"{\r}"), "{out}");
}

#[test]
fn srt_html() {
    let out = run(SrtSubtitleDecoder::new(), AV_CODEC_ID_SUBRIP, b"<b>Bold</b> and <i>it</i>");
    assert_eq!(out, r"{\b1}Bold{\b0} and {\i1}it{\i0}");
}

#[test]
fn microdvd_tags() {
    let out = run(MicroDvdDecoder::new(), AV_CODEC_ID_MICRODVD, b"{y:i}Hello|{C:FF0000}Red");
    assert!(out.contains("Hello"), "{out}");
    assert!(out.contains(r"\N"), "{out}");
    assert!(out.contains("FF0000"), "{out}");
}

#[test]
fn webvtt_tags() {
    let out = run(WebVttDecoder::new(), AV_CODEC_ID_WEBVTT, b"<b>Hi</b> &amp; bye");
    assert_eq!(out, r"{\b1}Hi{\b0} & bye");
}

#[test]
fn jacosub_directives() {
    let out = run(JacoSubDecoder::new(), AV_CODEC_ID_JACOSUB, b"0:00:01 0:00:02 VBJL bold");
    assert!(out.contains("bold"), "{out}");
    assert!(out.contains(r"{\an1}"), "{out}");
}

#[test]
fn sami_source_paragraph() {
    let out = run(SamiDecoder::new(), AV_CODEC_ID_SAMI, b"<P ID=Source>Speaker</P><P>Hello <b>world</b></P>");
    assert!(out.contains("Speaker"), "{out}");
    assert!(out.contains("Hello"), "{out}");
}
