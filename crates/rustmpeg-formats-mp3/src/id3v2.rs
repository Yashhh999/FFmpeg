//! `ID3v2` tag parser and `ID3v1` tag support.
//!
//! Literal port of `libavformat/id3v2.c` and `libavformat/id3v1.c`
//! (upstream release/9.1), together with the supporting pieces those files
//! depend on:
//!
//! * `AVDictionary` / `av_dict_set` semantics (`libavutil/dict.c`) as a
//!   `Vec<(String, String)>` analogue with the same ordering and overwrite
//!   rules,
//! * `ff_metadata_conv` (`libavformat/metadata.c`),
//! * `ff_convert_lang_to` and its language table (`libavformat/avlanguage.c`),
//! * `GET_UTF16` / `PUT_UTF8` (`libavutil/common.h`) used by `decode_str`.
//!
//! The rustmpeg `AVFormatContext` has no format-level metadata dictionary
//! (`AVStream::metadata` is per stream), so the parser returns the metadata
//! dictionary to the caller instead of storing it into a context; the
//! `ff_id3v2_parse_*` helpers likewise return plain structs instead of
//! creating `AVStream`/`AVChapter` objects.

// Bit-exact C port: the integer casts mirror the C conversions.
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_util::{AVERROR_INVALIDDATA, AVRational};

pub const ID3V2_HEADER_SIZE: i32 = 10;

/// Default magic bytes for an `ID3v2` header.
pub const ID3V2_DEFAULT_MAGIC: &[u8; 3] = b"ID3";

pub const ID3V2_FLAG_DATALEN: u32 = 0x0001;
pub const ID3V2_FLAG_UNSYNCH: u32 = 0x0002;
pub const ID3V2_FLAG_ENCRYPTION: u32 = 0x0004;
pub const ID3V2_FLAG_COMPRESSION: u32 = 0x0008;

pub const ID3V2_PRIV_METADATA_PREFIX: &str = "id3v2_priv.";

/// `enum ID3v2Encoding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Id3v2Encoding {
    Iso8859 = 0,
    Utf16Bom = 1,
    Utf16Be = 2,
    Utf8 = 3,
}

impl Id3v2Encoding {
    #[must_use]
    pub fn from_int(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Iso8859),
            1 => Some(Self::Utf16Bom),
            2 => Some(Self::Utf16Be),
            3 => Some(Self::Utf8),
            _ => None,
        }
    }
}

/// `AVDictionary` analogue: insertion-ordered key/value pairs.
pub type Metadata = Vec<(String, String)>;

// ---------------------------------------------------------------------------
// AVDictionary (libavutil/dict.c)
// ---------------------------------------------------------------------------

pub const AV_DICT_MATCH_CASE: u32 = 1;
pub const AV_DICT_IGNORE_SUFFIX: u32 = 2;
pub const AV_DICT_DONT_STRDUP_KEY: u32 = 4;
pub const AV_DICT_DONT_STRDUP_VAL: u32 = 8;
pub const AV_DICT_DONT_OVERWRITE: u32 = 16;
pub const AV_DICT_APPEND: u32 = 32;
pub const AV_DICT_MULTIKEY: u32 = 64;
pub const AV_DICT_DEDUP: u32 = 128;

/// `av_dict_get`: first entry whose key matches, case-insensitively unless
/// `AV_DICT_MATCH_CASE`, prefix-matched with `AV_DICT_IGNORE_SUFFIX`.
#[must_use]
pub fn dict_get(m: &Metadata, key: &str, prev: Option<usize>, flags: u32) -> Option<usize> {
    let start = prev.map_or(0, |p| p + 1);
    let kb = key.as_bytes();
    let match_case = flags & AV_DICT_MATCH_CASE != 0;
    let ignore_suffix = flags & AV_DICT_IGNORE_SUFFIX != 0;
    (start..m.len()).find(|&i| {
        let sb = m[i].0.as_bytes();
        let prefix_ok = if match_case {
            sb.starts_with(kb)
        } else {
            sb.len() >= kb.len() && sb[..kb.len()].eq_ignore_ascii_case(kb)
        };
        prefix_ok && (ignore_suffix || sb.len() == kb.len())
    })
}

/// `av_dict_set` restricted to the flags id3v2 actually uses. A `None` value
/// deletes; `AV_DICT_DONT_OVERWRITE` keeps the first entry; otherwise an
/// existing entry is removed with the C `*tag = m->elems[--m->count]` swap and
/// the new pair is appended.
pub fn dict_set(m: &mut Metadata, key: &str, value: Option<&str>, flags: u32) {
    let tag = if flags & AV_DICT_MULTIKEY == 0 {
        dict_get(m, key, None, flags)
    } else if flags & AV_DICT_DEDUP != 0 {
        let mut prev = None;
        loop {
            match dict_get(m, key, prev, flags) {
                Some(i) => {
                    if m[i].1 == value.unwrap_or("") {
                        return;
                    }
                    prev = Some(i);
                }
                None => break None,
            }
        }
    } else {
        None
    };
    if let Some(i) = tag {
        if flags & AV_DICT_DONT_OVERWRITE != 0 {
            return;
        }
        if let Some(v) = value {
            if flags & AV_DICT_APPEND != 0 {
                let joined = format!("{}{}", m[i].1, v);
                m.swap_remove(i);
                m.push((key.to_string(), joined));
                return;
            }
        }
        m.swap_remove(i);
    }
    if let Some(v) = value {
        m.push((key.to_string(), v.to_string()));
    }
}

/// `av_dict_set(&m, key, value, AV_DICT_MULTIKEY | AV_DICT_DEDUP)`.
fn dict_set_multi_dedup(m: &mut Metadata, key: &str, value: &str) {
    let mut prev = None;
    while let Some(i) = dict_get(m, key, prev, AV_DICT_MULTIKEY | AV_DICT_DEDUP) {
        if m[i].1 == value {
            return;
        }
        prev = Some(i);
    }
    m.push((key.to_string(), value.to_string()));
}

/// `ff_metadata_conv`: rebuild the dictionary mapping `s_conv` native keys to
/// generic ones first, then generic keys to `d_conv` native ones.
pub fn metadata_conv(m: &mut Metadata, d_conv: Option<&[(&str, &str)]>, s_conv: Option<&[(&str, &str)]>) {
    let same = match (d_conv, s_conv) {
        (Some(a), Some(b)) => std::ptr::eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if same {
        return;
    }
    let src = std::mem::take(m);
    let mut dst: Metadata = Vec::with_capacity(src.len());
    for (key, value) in &src {
        let mut k = key.as_str();
        if let Some(conv) = s_conv {
            for (native, generic) in conv {
                if k.eq_ignore_ascii_case(native) {
                    k = generic;
                    break;
                }
            }
        }
        if let Some(conv) = d_conv {
            for (native, generic) in conv {
                if k.eq_ignore_ascii_case(generic) {
                    k = native;
                    break;
                }
            }
        }
        dict_set_multi_dedup(&mut dst, k, value);
    }
    *m = dst;
}

// ---------------------------------------------------------------------------
// Metadata conversion tables (id3v2.c)
// ---------------------------------------------------------------------------

pub const ID3V2_34_METADATA_CONV: &[(&str, &str)] = &[
    ("COMM", "comment"),
    ("TALB", "album"),
    ("TCOM", "composer"),
    ("TCON", "genre"),
    ("TCOP", "copyright"),
    ("TENC", "encoded_by"),
    ("TIT2", "title"),
    ("TLAN", "language"),
    ("TPE1", "artist"),
    ("TPE2", "album_artist"),
    ("TPE3", "performer"),
    ("TPOS", "disc"),
    ("TPUB", "publisher"),
    ("TRCK", "track"),
    ("TSSE", "encoder"),
    ("USLT", "lyrics"),
];

pub const ID3V2_4_METADATA_CONV: &[(&str, &str)] = &[
    ("TCMP", "compilation"),
    ("TDRC", "date"),
    ("TDRL", "date"),
    ("TDEN", "creation_time"),
    ("TSOA", "album-sort"),
    ("TSOP", "artist-sort"),
    ("TSOT", "title-sort"),
    ("TSST", "disc_subtitle"),
    ("TIT1", "grouping"),
];

pub const ID3V2_2_METADATA_CONV: &[(&str, &str)] = &[
    ("TAL", "album"),
    ("TCO", "genre"),
    ("TCP", "compilation"),
    ("TT2", "title"),
    ("TEN", "encoded_by"),
    ("TP1", "artist"),
    ("TP2", "album_artist"),
    ("TP3", "performer"),
    ("TRK", "track"),
];

/// Text information frames allowed in both ID3v2.3 and v2.4.
pub const ID3V2_TAGS: &[&str] = &[
    "TALB", "TBPM", "TCOM", "TCON", "TCOP", "TDLY", "TENC", "TEXT", "TFLT", "TIT1", "TIT2", "TIT3",
    "TKEY", "TLAN", "TLEN", "TMED", "TOAL", "TOFN", "TOLY", "TOPE", "TOWN", "TPE1", "TPE2", "TPE3",
    "TPE4", "TPOS", "TPUB", "TRCK", "TRSN", "TRSO", "TSRC", "TSSE",
];

/// ID3v2.4-only text information frames.
pub const ID3V2_4_TAGS: &[&str] = &[
    "TDEN", "TDOR", "TDRC", "TDRL", "TDTG", "TIPL", "TMCL", "TMOO", "TPRO", "TSOA", "TSOP", "TSOT",
    "TSST",
];

/// ID3v2.3-only text information frames.
pub const ID3V2_3_TAGS: &[&str] = &["TDAT", "TIME", "TORY", "TRDA", "TSIZ", "TYER"];

/// Picture type description strings (`ff_id3v2_picture_types`).
pub const ID3V2_PICTURE_TYPES: [&str; 21] = [
    "Other",
    "32x32 pixels 'file icon'",
    "Other file icon",
    "Cover (front)",
    "Cover (back)",
    "Leaflet page",
    "Media (e.g. label side of CD)",
    "Lead artist/lead performer/soloist",
    "Artist/performer",
    "Conductor",
    "Band/Orchestra",
    "Composer",
    "Lyricist/text writer",
    "Recording Location",
    "During recording",
    "During performance",
    "Movie/video screen capture",
    "A bright coloured fish",
    "Illustration",
    "Band/artist logotype",
    "Publisher/Studio logotype",
];

/// MIME type to codec id mapping (`ff_id3v2_mime_tags`).
pub const ID3V2_MIME_TAGS: &[(&str, i32)] = &[
    ("image/gif", AV_CODEC_ID_GIF),
    ("image/jpeg", AV_CODEC_ID_MJPEG),
    ("image/jpg", AV_CODEC_ID_MJPEG),
    ("image/jxl", AV_CODEC_ID_JPEGXL),
    ("image/png", AV_CODEC_ID_PNG),
    ("image/tiff", AV_CODEC_ID_TIFF),
    ("image/bmp", AV_CODEC_ID_BMP),
    ("image/webp", AV_CODEC_ID_WEBP),
    ("JPG", AV_CODEC_ID_MJPEG), /* ID3v2.2 */
    ("PNG", AV_CODEC_ID_PNG),   /* ID3v2.2 */
];

/// PNG signature as checked by `ff_id3v2_parse_apic` (`PNGSIG`).
pub const PNGSIG: u64 = 0x8950_4e47_0d0a_1a0a;

// ---------------------------------------------------------------------------
// ID3v1 genres (id3v1.c)
// ---------------------------------------------------------------------------

pub const ID3V1_TAG_SIZE: usize = 128;
pub const ID3V1_GENRE_MAX: usize = 191;

pub const ID3V1_GENRE_STR: [&str; 192] = [
    "Blues", "Classic Rock", "Country",
    "Dance", "Disco", "Funk",
    "Grunge", "Hip-Hop", "Jazz",
    "Metal", "New Age", "Oldies",
    "Other", "Pop", "R&B",
    "Rap", "Reggae", "Rock",
    "Techno", "Industrial", "Alternative",
    "Ska", "Death Metal", "Pranks",
    "Soundtrack", "Euro-Techno", "Ambient",
    "Trip-Hop", "Vocal", "Jazz+Funk",
    "Fusion", "Trance", "Classical",
    "Instrumental", "Acid", "House",
    "Game", "Sound Clip", "Gospel",
    "Noise", "AlternRock", "Bass",
    "Soul", "Punk", "Space",
    "Meditative", "Instrumental Pop", "Instrumental Rock",
    "Ethnic", "Gothic", "Darkwave",
    "Techno-Industrial", "Electronic", "Pop-Folk",
    "Eurodance", "Dream", "Southern Rock",
    "Comedy", "Cult", "Gangsta",
    "Top 40", "Christian Rap", "Pop/Funk",
    "Jungle", "Native American", "Cabaret",
    "New Wave", "Psychedelic", "Rave",
    "Showtunes", "Trailer", "Lo-Fi",
    "Tribal", "Acid Punk", "Acid Jazz",
    "Polka", "Retro", "Musical",
    "Rock & Roll", "Hard Rock", "Folk",
    "Folk-Rock", "National Folk", "Swing",
    "Fast Fusion", "Bebop", "Latin",
    "Revival", "Celtic", "Bluegrass",
    "Avantgarde", "Gothic Rock", "Progressive Rock",
    "Psychedelic Rock", "Symphonic Rock", "Slow Rock",
    "Big Band", "Chorus", "Easy Listening",
    "Acoustic", "Humour", "Speech",
    "Chanson", "Opera", "Chamber Music",
    "Sonata", "Symphony", "Booty Bass",
    "Primus", "Porn Groove", "Satire",
    "Slow Jam", "Club", "Tango",
    "Samba", "Folklore", "Ballad",
    "Power Ballad", "Rhythmic Soul", "Freestyle",
    "Duet", "Punk Rock", "Drum Solo",
    "A Cappella", "Euro-House", "Dance Hall",
    "Goa", "Drum & Bass", "Club-House",
    "Hardcore Techno", "Terror", "Indie",
    "BritPop", "Negerpunk", "Polsk Punk",
    "Beat", "Christian Gangsta Rap", "Heavy Metal",
    "Black Metal", "Crossover", "Contemporary Christian",
    "Christian Rock", "Merengue", "Salsa",
    "Thrash Metal", "Anime", "Jpop",
    "Synthpop", "Abstract", "Art Rock",
    "Baroque", "Bhangra", "Big Beat",
    "Breakbeat", "Chillout", "Downtempo",
    "Dub", "EBM", "Eclectic",
    "Electro", "Electroclash", "Emo",
    "Experimental", "Garage", "Global",
    "IDM", "Illbient", "Industro-Goth",
    "Jam Band", "Krautrock", "Leftfield",
    "Lounge", "Math Rock", "New Romantic",
    "Nu-Breakz", "Post-Punk", "Post-Rock",
    "Psytrance", "Shoegaze", "Space Rock",
    "Trop Rock", "World Music", "Neoclassical",
    "Audiobook", "Audio Theatre", "Neue Deutsche Welle",
    "Podcast", "Indie Rock", "G-Funk",
    "Dubstep", "Garage Rock", "Psybient",
];

// ---------------------------------------------------------------------------
// Language codes (avlanguage.c)
// ---------------------------------------------------------------------------

mod avlanguage {
    const LANG_TABLE_COUNTS: [u16; 3] = [484, 20, 190];
    const LANG_TABLE_OFFSETS: [u16; 3] = [0, 484, 504];

    /// Target codespaces of `enum AVLangCodespace`.
    pub const ISO639_2_BIBL: usize = 0;
    pub const ISO639_2_TERM: usize = 1;
    #[allow(dead_code)]
    pub const ISO639_1: usize = 2;

    /// `LangEntry` table of avlanguage.c: (code, next equivalent index).
    const LANG_TABLE: &[(&str, u16)] = &[
        ("aar", 504), ("abk", 505), ("ace", 2), ("ach", 3),
        ("ada", 4), ("ady", 5), ("afa", 6), ("afh", 7),
        ("afr", 507), ("ain", 9), ("aka", 508), ("akk", 11),
        ("alb", 502), ("ale", 13), ("alg", 14), ("alt", 15),
        ("amh", 509), ("ang", 17), ("anp", 18), ("apa", 19),
        ("ara", 511), ("arc", 21), ("arg", 510), ("arm", 492),
        ("arn", 24), ("arp", 25), ("art", 26), ("arw", 27),
        ("asm", 512), ("ast", 29), ("ath", 30), ("aus", 31),
        ("ava", 513), ("ave", 506), ("awa", 34), ("aym", 514),
        ("aze", 515), ("bad", 37), ("bai", 38), ("bak", 516),
        ("bal", 40), ("bam", 521), ("ban", 42), ("baq", 489),
        ("bas", 44), ("bat", 45), ("bej", 46), ("bel", 517),
        ("bem", 48), ("ben", 522), ("ber", 50), ("bho", 51),
        ("bih", 519), ("bik", 53), ("bin", 54), ("bis", 520),
        ("bla", 56), ("bnt", 57), ("bos", 525), ("bra", 59),
        ("bre", 524), ("btk", 61), ("bua", 62), ("bug", 63),
        ("bul", 518), ("bur", 498), ("byn", 66), ("cad", 67),
        ("cai", 68), ("car", 69), ("cat", 526), ("cau", 71),
        ("ceb", 72), ("cel", 73), ("cha", 528), ("chb", 75),
        ("che", 527), ("chg", 77), ("chi", 503), ("chk", 79),
        ("chm", 80), ("chn", 81), ("cho", 82), ("chp", 83),
        ("chr", 84), ("chu", 532), ("chv", 533), ("chy", 87),
        ("cmc", 88), ("cop", 89), ("cor", 593), ("cos", 529),
        ("cpe", 92), ("cpf", 93), ("cpp", 94), ("cre", 530),
        ("crh", 96), ("crp", 97), ("csb", 98), ("cus", 99),
        ("cze", 485), ("dak", 101), ("dan", 535), ("dar", 103),
        ("day", 104), ("del", 105), ("den", 106), ("dgr", 107),
        ("din", 108), ("div", 537), ("doi", 110), ("dra", 111),
        ("dsb", 112), ("dua", 113), ("dum", 114), ("dut", 499),
        ("dyu", 116), ("dzo", 538), ("efi", 118), ("egy", 119),
        ("eka", 120), ("elx", 121), ("eng", 541), ("enm", 123),
        ("epo", 542), ("est", 544), ("ewe", 539), ("ewo", 127),
        ("fan", 128), ("fao", 550), ("fat", 130), ("fij", 549),
        ("fil", 132), ("fin", 548), ("fiu", 134), ("fon", 135),
        ("fre", 491), ("frm", 137), ("fro", 138), ("frr", 139),
        ("frs", 140), ("fry", 552), ("ful", 547), ("fur", 143),
        ("gaa", 144), ("gay", 145), ("gba", 146), ("gem", 147),
        ("geo", 494), ("ger", 487), ("gez", 150), ("gil", 151),
        ("gla", 554), ("gle", 553), ("glg", 555), ("glv", 558),
        ("gmh", 156), ("goh", 157), ("gon", 158), ("gor", 159),
        ("got", 160), ("grb", 161), ("grc", 162), ("gre", 488),
        ("grn", 556), ("gsw", 165), ("guj", 557), ("gwi", 167),
        ("hai", 168), ("hat", 564), ("hau", 559), ("haw", 171),
        ("heb", 560), ("her", 567), ("hil", 174), ("him", 175),
        ("hin", 561), ("hit", 177), ("hmn", 178), ("hmo", 562),
        ("hrv", 563), ("hsb", 181), ("hun", 565), ("hup", 183),
        ("iba", 184), ("ibo", 571), ("ice", 493), ("ido", 574),
        ("iii", 572), ("ijo", 189), ("iku", 577), ("ile", 570),
        ("ilo", 192), ("ina", 568), ("inc", 194), ("ind", 569),
        ("ine", 196), ("inh", 197), ("ipk", 573), ("ira", 199),
        ("iro", 200), ("ita", 576), ("jav", 579), ("jbo", 203),
        ("jpn", 578), ("jpr", 205), ("jrb", 206), ("kaa", 207),
        ("kab", 208), ("kac", 209), ("kal", 585), ("kam", 211),
        ("kan", 587), ("kar", 213), ("kas", 590), ("kau", 589),
        ("kaw", 216), ("kaz", 584), ("kbd", 218), ("kha", 219),
        ("khi", 220), ("khm", 586), ("kho", 222), ("kik", 582),
        ("kin", 640), ("kir", 594), ("kmb", 226), ("kok", 227),
        ("kom", 592), ("kon", 581), ("kor", 588), ("kos", 231),
        ("kpe", 232), ("krc", 233), ("krl", 234), ("kro", 235),
        ("kru", 236), ("kua", 583), ("kum", 238), ("kur", 591),
        ("kut", 240), ("lad", 241), ("lah", 242), ("lam", 243),
        ("lao", 600), ("lat", 595), ("lav", 603), ("lez", 247),
        ("lim", 598), ("lin", 599), ("lit", 601), ("lol", 251),
        ("loz", 252), ("ltz", 596), ("lua", 254), ("lub", 602),
        ("lug", 597), ("lui", 257), ("lun", 258), ("luo", 259),
        ("lus", 260), ("mac", 495), ("mad", 262), ("mag", 263),
        ("mah", 605), ("mai", 265), ("mak", 266), ("mal", 608),
        ("man", 268), ("mao", 496), ("map", 270), ("mar", 610),
        ("mas", 272), ("may", 497), ("mdf", 274), ("mdr", 275),
        ("men", 276), ("mga", 277), ("mic", 278), ("min", 279),
        ("mis", 280), ("mkh", 281), ("mlg", 604), ("mlt", 612),
        ("mnc", 284), ("mni", 285), ("mno", 286), ("moh", 287),
        ("mon", 609), ("mos", 289), ("mul", 290), ("mun", 291),
        ("mus", 292), ("mwl", 293), ("mwr", 294), ("myn", 295),
        ("myv", 296), ("nah", 297), ("nai", 298), ("nap", 299),
        ("nau", 614), ("nav", 623), ("nbl", 622), ("nde", 616),
        ("ndo", 618), ("nds", 305), ("nep", 617), ("new", 307),
        ("nia", 308), ("nic", 309), ("niu", 310), ("nno", 620),
        ("nob", 615), ("nog", 313), ("non", 314), ("nor", 621),
        ("nqo", 316), ("nso", 317), ("nub", 318), ("nwc", 319),
        ("nya", 624), ("nym", 321), ("nyn", 322), ("nyo", 323),
        ("nzi", 324), ("oci", 625), ("oji", 626), ("ori", 628),
        ("orm", 627), ("osa", 329), ("oss", 629), ("ota", 331),
        ("oto", 332), ("paa", 333), ("pag", 334), ("pal", 335),
        ("pam", 336), ("pan", 630), ("pap", 338), ("pau", 339),
        ("peo", 340), ("per", 490), ("phi", 342), ("phn", 343),
        ("pli", 631), ("pol", 632), ("pon", 346), ("por", 634),
        ("pra", 348), ("pro", 349), ("pus", 633), ("que", 635),
        ("raj", 352), ("rap", 353), ("rar", 354), ("roa", 355),
        ("roh", 636), ("rom", 357), ("rum", 500), ("run", 637),
        ("rup", 360), ("rus", 639), ("sad", 362), ("sag", 645),
        ("sah", 364), ("sai", 365), ("sal", 366), ("sam", 367),
        ("san", 641), ("sas", 369), ("sat", 370), ("scn", 371),
        ("sco", 372), ("sel", 373), ("sem", 374), ("sga", 375),
        ("sgn", 376), ("shn", 377), ("sid", 378), ("sin", 646),
        ("sio", 380), ("sit", 381), ("sla", 382), ("slo", 501),
        ("slv", 648), ("sma", 385), ("sme", 644), ("smi", 387),
        ("smj", 388), ("smn", 389), ("smo", 649), ("sms", 391),
        ("sna", 650), ("snd", 643), ("snk", 394), ("sog", 395),
        ("som", 651), ("son", 397), ("sot", 655), ("spa", 543),
        ("srd", 642), ("srn", 401), ("srp", 653), ("srr", 403),
        ("ssa", 404), ("ssw", 654), ("suk", 406), ("sun", 656),
        ("sus", 408), ("sux", 409), ("swa", 658), ("swe", 657),
        ("syc", 412), ("syr", 413), ("tah", 672), ("tai", 415),
        ("tam", 659), ("tat", 670), ("tel", 660), ("tem", 419),
        ("ter", 420), ("tet", 421), ("tgk", 661), ("tgl", 665),
        ("tha", 662), ("tib", 484), ("tig", 426), ("tir", 663),
        ("tiv", 428), ("tkl", 429), ("tlh", 430), ("tli", 431),
        ("tmh", 432), ("tog", 433), ("ton", 667), ("tpi", 435),
        ("tsi", 436), ("tsn", 666), ("tso", 669), ("tuk", 664),
        ("tum", 440), ("tup", 441), ("tur", 668), ("tut", 443),
        ("tvl", 444), ("twi", 671), ("tyv", 446), ("udm", 447),
        ("uga", 448), ("uig", 673), ("ukr", 674), ("umb", 451),
        ("und", 452), ("urd", 675), ("uzb", 676), ("vai", 455),
        ("ven", 677), ("vie", 678), ("vol", 679), ("vot", 459),
        ("wak", 460), ("wal", 461), ("war", 462), ("was", 463),
        ("wel", 486), ("wen", 465), ("wln", 680), ("wol", 681),
        ("xal", 468), ("xho", 682), ("yao", 470), ("yap", 471),
        ("yid", 683), ("yor", 684), ("ypk", 474), ("zap", 475),
        ("zbl", 476), ("zen", 477), ("zha", 685), ("znd", 479),
        ("zul", 687), ("zun", 481), ("zxx", 482), ("zza", 483),
        ("bod", 523), ("ces", 531), ("cym", 534), ("deu", 536),
        ("ell", 540), ("eus", 545), ("fas", 546), ("fra", 551),
        ("hye", 566), ("isl", 575), ("kat", 580), ("mkd", 607),
        ("mri", 606), ("msa", 611), ("mya", 613), ("nld", 619),
        ("ron", 638), ("slk", 647), ("sqi", 652), ("zho", 686),
        ("aa", 0), ("ab", 1), ("ae", 33), ("af", 8),
        ("ak", 10), ("am", 16), ("an", 22), ("ar", 20),
        ("as", 28), ("av", 32), ("ay", 35), ("az", 36),
        ("ba", 39), ("be", 47), ("bg", 64), ("bh", 52),
        ("bi", 55), ("bm", 41), ("bn", 49), ("bo", 425),
        ("br", 60), ("bs", 58), ("ca", 70), ("ce", 76),
        ("ch", 74), ("co", 91), ("cr", 95), ("cs", 100),
        ("cu", 85), ("cv", 86), ("cy", 464), ("da", 102),
        ("de", 149), ("dv", 109), ("dz", 117), ("ee", 126),
        ("el", 163), ("en", 122), ("eo", 124), ("es", 399),
        ("et", 125), ("eu", 43), ("fa", 341), ("ff", 142),
        ("fi", 133), ("fj", 131), ("fo", 129), ("fr", 136),
        ("fy", 141), ("ga", 153), ("gd", 152), ("gl", 154),
        ("gn", 164), ("gu", 166), ("gv", 155), ("ha", 170),
        ("he", 172), ("hi", 176), ("ho", 179), ("hr", 180),
        ("ht", 169), ("hu", 182), ("hy", 23), ("hz", 173),
        ("ia", 193), ("id", 195), ("ie", 191), ("ig", 185),
        ("ii", 188), ("ik", 198), ("io", 187), ("is", 186),
        ("it", 201), ("iu", 190), ("ja", 204), ("jv", 202),
        ("ka", 148), ("kg", 229), ("ki", 223), ("kj", 237),
        ("kk", 217), ("kl", 210), ("km", 221), ("kn", 212),
        ("ko", 230), ("kr", 215), ("ks", 214), ("ku", 239),
        ("kv", 228), ("kw", 90), ("ky", 225), ("la", 245),
        ("lb", 253), ("lg", 256), ("li", 248), ("ln", 249),
        ("lo", 244), ("lt", 250), ("lu", 255), ("lv", 246),
        ("mg", 282), ("mh", 264), ("mi", 269), ("mk", 261),
        ("ml", 267), ("mn", 288), ("mr", 271), ("ms", 273),
        ("mt", 283), ("my", 65), ("na", 300), ("nb", 312),
        ("nd", 303), ("ne", 306), ("ng", 304), ("nl", 115),
        ("nn", 311), ("no", 315), ("nr", 302), ("nv", 301),
        ("ny", 320), ("oc", 325), ("oj", 326), ("om", 328),
        ("or", 327), ("os", 330), ("pa", 337), ("pi", 344),
        ("pl", 345), ("ps", 350), ("pt", 347), ("qu", 351),
        ("rm", 356), ("rn", 359), ("ro", 358), ("ru", 361),
        ("rw", 224), ("sa", 368), ("sc", 400), ("sd", 393),
        ("se", 386), ("sg", 363), ("si", 379), ("sk", 383),
        ("sl", 384), ("sm", 390), ("sn", 392), ("so", 396),
        ("sq", 12), ("sr", 402), ("ss", 405), ("st", 398),
        ("su", 407), ("sv", 411), ("sw", 410), ("ta", 416),
        ("te", 418), ("tg", 422), ("th", 424), ("ti", 427),
        ("tk", 439), ("tl", 423), ("tn", 437), ("to", 434),
        ("tr", 442), ("ts", 438), ("tt", 417), ("tw", 445),
        ("ty", 414), ("ug", 449), ("uk", 450), ("ur", 453),
        ("uz", 454), ("ve", 456), ("vi", 457), ("vo", 458),
        ("wa", 466), ("wo", 467), ("xh", 469), ("yi", 472),
        ("yo", 473), ("za", 478), ("zh", 78), ("zu", 480),
        ("in", 195), ("iw", 172), ("ji", 472), ("jw", 202),
        ("mo", 358), ("sh", 693),
    ];

    /// `ff_convert_lang_to`: returns the code in `target_codespace` equivalent
    /// to `lang`, or `None`.
    pub fn convert_lang_to(lang: &str, target_codespace: usize) -> Option<&'static str> {
        const NB_CODESPACES: usize = 3;
        if target_codespace >= NB_CODESPACES {
            return None;
        }
        // bsearch over each codespace in order == first exact match in table order.
        let mut e = LANG_TABLE.iter().position(|(s, _)| *s == lang)?;
        for _ in 0..NB_CODESPACES {
            let off = LANG_TABLE_OFFSETS[target_codespace] as usize;
            let cnt = LANG_TABLE_COUNTS[target_codespace] as usize;
            if e >= off && e < off + cnt {
                return Some(LANG_TABLE[e].0);
            }
            e = LANG_TABLE[e].1 as usize;
        }
        if target_codespace == ISO639_2_TERM {
            return convert_lang_to(lang, ISO639_2_BIBL);
        }
        None
    }
}

/// `ff_convert_lang_to(lang, AV_LANG_ISO639_2_BIBL)` truthiness: is `lang` a
/// known ISO 639 code in any codespace with a BIBL equivalent?
#[must_use]
pub fn is_iso639_2_lang(lang: &str) -> bool {
    avlanguage::convert_lang_to(lang, avlanguage::ISO639_2_BIBL).is_some()
}

// ---------------------------------------------------------------------------
// AVIO read helpers (avio.h / aviobuf.c)
// ---------------------------------------------------------------------------

/// `avio_r8`: zero at EOF/error.
fn r8(io: &mut dyn AvioRead) -> u32 {
    let mut b = [0u8; 1];
    match io.avio_read(&mut b) {
        Ok(1) => b[0] as u32,
        _ => 0,
    }
}

fn rb16(io: &mut dyn AvioRead) -> u16 {
    let hi = r8(io);
    (hi << 8 | r8(io)) as u16
}

fn rl16(io: &mut dyn AvioRead) -> u16 {
    let lo = r8(io);
    (r8(io) << 8 | lo) as u16
}

fn rb24(io: &mut dyn AvioRead) -> u32 {
    (r8(io) << 16) | (r8(io) << 8) | r8(io)
}

fn rb32(io: &mut dyn AvioRead) -> u32 {
    (r8(io) << 24) | (r8(io) << 16) | (r8(io) << 8) | r8(io)
}

/// `avio_read` returning the byte count (short at EOF, never an error here).
fn read(io: &mut dyn AvioRead, buf: &mut [u8]) -> usize {
    io.avio_read(buf).unwrap_or(0)
}

/// `avio_skip`.
fn skip(io: &mut dyn AvioRead, n: i64) {
    if n > 0 {
        let _ = io.avio_seek(n, 1);
    }
}

/// `avio_get_str`: read a NUL-terminated string of at most `maxlen` bytes
/// into `buf` (capacity `buflen`), returning bytes consumed.
fn avio_get_str(io: &mut dyn AvioRead, maxlen: i32, buf: &mut [u8]) -> i32 {
    if buf.is_empty() {
        return -22; // AVERROR(EINVAL)
    }
    // reserve 1 byte for terminating 0
    let buflen = (buf.len() as i32 - 1).min(maxlen);
    let mut i = 0i32;
    while i < buflen {
        let c = r8(io) as u8;
        buf[i as usize] = c;
        if c == 0 {
            return i + 1;
        }
        i += 1;
    }
    buf[i as usize] = 0;
    while i < maxlen {
        if r8(io) == 0 {
            return i + 1;
        }
        i += 1;
    }
    maxlen
}

/// C-string view of a decoded byte buffer (up to the first NUL).
fn cstr(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// `av_strncasecmp` on NUL-terminated byte strings.
fn strncasecmp(a: &str, b: &[u8], n: usize) -> i32 {
    let a = a.as_bytes();
    let mut i = 0;
    while i < n {
        let ca = a.get(i).copied().unwrap_or(0);
        let cb = b.get(i).copied().unwrap_or(0);
        let la = ca.to_ascii_lowercase();
        let lb = cb.to_ascii_lowercase();
        if la != lb {
            return la as i32 - lb as i32;
        }
        if ca == 0 {
            break;
        }
        i += 1;
    }
    0
}

fn av_log2(v: u32) -> u32 {
    v.ilog2()
}

/// `PUT_UTF8`.
fn put_utf8(val: u32, out: &mut Vec<u8>) {
    if val < 0x80 {
        out.push(val as u8);
    } else {
        let bytes = av_log2(val).div_ceil(5);
        let mut shift = (bytes - 1) * 6;
        out.push((((256 - (256u32 >> bytes)) | (val >> shift)) & 0xff) as u8);
        while shift >= 6 {
            shift -= 6;
            out.push((0x80 | ((val >> shift) & 0x3f)) as u8);
        }
    }
}

// ---------------------------------------------------------------------------
// decode_str
// ---------------------------------------------------------------------------

fn get_be16(io: &mut dyn AvioRead) -> u16 {
    rb16(io)
}

fn get_le16(io: &mut dyn AvioRead) -> u16 {
    rl16(io)
}

/// `GET_UTF16` + `PUT_UTF8` loop of `decode_str` for the UTF-16 encodings.
fn decode_utf16(
    io: &mut dyn AvioRead,
    get: fn(&mut dyn AvioRead) -> u16,
    left: &mut i32,
    ch: &mut u32,
    out: &mut Vec<u8>,
) {
    while *left > 1 && *ch != 0 {
        // GET_UTF16(ch, ((left -= 2) >= 0 ? get(pb) : 0), break;)
        *left -= 2;
        let mut val = if *left >= 0 { get(io) } else { 0 } as u32;
        let hi = val.wrapping_sub(0xD800);
        if hi < 0x800 {
            *left -= 2;
            let second = if *left >= 0 { get(io) } else { 0 } as u32;
            val = second.wrapping_sub(0xDC00);
            if val > 0x3FF || hi > 0x3FF {
                *ch = val;
                break;
            }
            val = val.wrapping_add((hi << 10) + 0x10000);
        }
        *ch = val;
        put_utf8(*ch, out);
    }
    if *left < 0 {
        *left += 2;
    }
}

/// Port of `decode_str`: decode `*maxread` bytes from `io` in `encoding` to
/// UTF-8 (NUL terminated), updating `*maxread` to the bytes left unread.
fn decode_str(io: &mut dyn AvioRead, encoding: i32, maxread: &mut i32) -> Result<Vec<u8>, i32> {
    let mut out = Vec::new();
    let mut ch: u32 = 1;
    let mut left = *maxread;
    let mut get: fn(&mut dyn AvioRead) -> u16 = get_be16;

    if left == 0 {
        if ch != 0 {
            out.push(0);
        }
        *maxread = left;
        return Ok(out);
    }

    match encoding {
        0 => {
            while left != 0 && ch != 0 {
                ch = r8(io);
                put_utf8(ch, &mut out);
                left -= 1;
            }
        }
        1 => {
            left -= 2;
            if left < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let bom = rb16(io);
            match bom {
                0xfffe => get = get_le16,
                0xfeff => {}
                0 => {
                    if ch != 0 {
                        out.push(0);
                    }
                    *maxread = left;
                    return Ok(out);
                }
                _ => {
                    *maxread = left;
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            decode_utf16(io, get, &mut left, &mut ch, &mut out);
        }
        2 => {
            decode_utf16(io, get, &mut left, &mut ch, &mut out);
        }
        3 => {
            while left != 0 && ch != 0 {
                ch = r8(io);
                out.push(ch as u8);
                left -= 1;
            }
        }
        _ => {}
    }

    if ch != 0 {
        out.push(0);
    }
    *maxread = left;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Extra metadata
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaApic {
    pub id: i32,
    pub picture_type: &'static str,
    pub description: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaChap {
    pub element_id: String,
    pub start: u32,
    pub end: u32,
    pub meta: Metadata,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaGeob {
    pub datasize: u32,
    pub mime_type: String,
    pub file_name: String,
    pub description: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMetaPriv {
    pub owner: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Id3v2ExtraMetaData {
    Apic(Id3v2ExtraMetaApic),
    Chap(Id3v2ExtraMetaChap),
    Geob(Id3v2ExtraMetaGeob),
    Priv(Id3v2ExtraMetaPriv),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2ExtraMeta {
    pub tag: &'static str,
    pub data: Id3v2ExtraMetaData,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExtraMetaFunc {
    Geob,
    Apic,
    Chap,
    Priv,
}

/// `get_extra_meta_func`: match the 3-char (v2.2) or 4-char frame id.
fn get_extra_meta_func(tag: [u8; 5], isv34: bool) -> Option<ExtraMetaFunc> {
    let table: [(&str, &str, ExtraMetaFunc); 4] = [
        ("GEO", "GEOB", ExtraMetaFunc::Geob),
        ("PIC", "APIC", ExtraMetaFunc::Apic),
        ("CHAP", "CHAP", ExtraMetaFunc::Chap),
        ("PRIV", "PRIV", ExtraMetaFunc::Priv),
    ];
    for (tag3, tag4, func) in table {
        let needle = if isv34 { tag4 } else { tag3 };
        let n = needle.as_bytes();
        let matches = if isv34 {
            tag[..4] == *n
        } else {
            tag[..3] == *n
        };
        if matches {
            return Some(func);
        }
    }
    None
}

/// `rstrip_spaces`.
fn rstrip_spaces(s: &mut String) {
    let trimmed = s.trim_end_matches(' ').len();
    s.truncate(trimmed);
}

// ---------------------------------------------------------------------------
// Tag parsing
// ---------------------------------------------------------------------------

/// `ff_id3v2_match`.
#[must_use]
pub fn id3v2_match(buf: &[u8], magic: &[u8]) -> bool {
    buf.len() >= 10
        && magic.len() >= 3
        && buf[0] == magic[0]
        && buf[1] == magic[1]
        && buf[2] == magic[2]
        && buf[3] != 0xff
        && buf[4] != 0xff
        && (buf[6] & 0x80) == 0
        && (buf[7] & 0x80) == 0
        && (buf[8] & 0x80) == 0
        && (buf[9] & 0x80) == 0
}

/// `ff_id3v2_tag_len`.
#[must_use]
pub fn id3v2_tag_len(buf: &[u8]) -> i32 {
    if buf.len() < 10 {
        return 0;
    }
    let mut len = ((buf[6] as i32 & 0x7f) << 21)
        + ((buf[7] as i32 & 0x7f) << 14)
        + ((buf[8] as i32 & 0x7f) << 7)
        + (buf[9] as i32 & 0x7f)
        + ID3V2_HEADER_SIZE;
    if buf[5] & 0x10 != 0 {
        len += ID3V2_HEADER_SIZE;
    }
    len
}

/// `get_size`: read `len` syncsafe chunks.
fn get_size(io: &mut dyn AvioRead, len: i32) -> u32 {
    let mut v: u32 = 0;
    for _ in 0..len {
        v = (v << 7).wrapping_add(r8(io) & 0x7F);
    }
    v
}

fn is_syncsafe(size: u32) -> bool {
    size & (0x80 | (0x80 << 8) | (0x80 << 16) | (0x80 << 24)) == 0
}

fn size_to_syncsafe(size: u32) -> u32 {
    (size & 0x7f)
        + ((size & 0x7f00) >> 1)
        + ((size & 0x007f_0000) >> 2)
        + ((size & 0x7f00_0000) >> 3)
}

/// `is_tag`: only capital alphanumerics.
fn is_tag(buf: &[u8]) -> bool {
    !buf.is_empty()
        && buf
            .iter()
            .all(|&c| c.is_ascii_uppercase() || c.is_ascii_digit())
}

/// `check_tag`: 1 if the candidate frame boundary is plausible, 0 if not,
/// -1 on seek/read error.
fn check_tag(io: &mut dyn AvioRead, offset: i64, rem: u32) -> i32 {
    if rem == 0 {
        return 1;
    }
    if io.avio_seek(offset, 0).is_err() {
        return -1;
    }
    if rem < 4 {
        for _ in 0..rem {
            if r8(io) != 0 {
                return 0;
            }
        }
        return 1;
    }
    let mut tag = [0u8; 4];
    if read(io, &mut tag) < 4 {
        return -1;
    }
    if u32::from_be_bytes(tag) == 0 {
        return 1;
    }
    if rem < ID3V2_HEADER_SIZE as u32 || !is_tag(&tag) {
        return 0;
    }
    let nsize = rb32(io);
    let nlen = if is_syncsafe(nsize) {
        size_to_syncsafe(nsize)
    } else {
        nsize
    };
    i32::from(nlen <= rem - ID3V2_HEADER_SIZE as u32)
}

/// Read a text frame (`read_ttag`).
fn read_ttag(io: &mut dyn AvioRead, mut taglen: i32, metadata: &mut Metadata, key: &str) {
    if taglen < 1 {
        return;
    }
    let encoding = r8(io) as i32;
    taglen -= 1;

    let Ok(mut dst) = decode_str(io, encoding, &mut taglen) else {
        return;
    };

    let mut key = key.to_string();
    let genre = sscanf_paren_int(&dst).or_else(|| sscanf_int(&dst));
    if (key == "TCON" || key == "TCO") && genre.is_some_and(|g| g <= ID3V1_GENRE_MAX as u32) {
        dst = ID3V1_GENRE_STR[genre.unwrap() as usize].as_bytes().to_vec();
    } else if key == "TXXX" || key == "TXX" {
        // dst now contains the key, need to get value
        key = cstr(&dst);
        dst = match decode_str(io, encoding, &mut taglen) {
            Ok(d) => d,
            Err(_) => return,
        };
    } else if dst.first().copied().unwrap_or(0) == 0 {
        return;
    }

    let value = cstr(&dst);
    dict_set(metadata, &key, Some(&value), AV_DICT_DONT_OVERWRITE);
}

/// C `sscanf(s, "(%d)", &genre) == 1` with `genre` an `unsigned` lvalue.
fn sscanf_paren_int(s: &[u8]) -> Option<u32> {
    if s.first() != Some(&b'(') {
        return None;
    }
    sscanf_int(&s[1..])
}

/// C `sscanf(s, "%d", &genre) == 1`; `%d` skips whitespace, accepts a sign,
/// and keeps parsing digits even when trailing garbage follows.
fn sscanf_int(s: &[u8]) -> Option<u32> {
    let mut i = 0;
    while i < s.len() && matches!(s[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let start = i;
    let mut val: i64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        val = val.saturating_mul(10).saturating_add(i64::from(s[i] - b'0'));
        i += 1;
    }
    if i == start {
        return None;
    }
    let v = if neg { -val } else { val };
    Some(v as i32 as u32)
}

/// Read a language/description frame (`read_lang_descr_tag`) for COMM/USLT.
fn read_lang_descr_tag(io: &mut dyn AvioRead, key: &str, mut taglen: i32, metadata: &mut Metadata) {
    if taglen < 4 {
        return;
    }
    let encoding = r8(io) as i32;
    let mut language = [0u8; 4];
    if read(io, &mut language[..3]) < 3 {
        return;
    }
    let mut lang = cstr(&language);
    lang.make_ascii_lowercase();
    // Some libraries set XXX for unknown language; by convention "und" is
    // represented as a key with no language.
    if lang == "xxx" || lang == "und" {
        lang.clear();
    }
    taglen -= 4;

    let descriptor = match decode_str(io, encoding, &mut taglen) {
        Ok(d) => cstr(&d),
        Err(_) => return,
    };
    let Ok(dst) = decode_str(io, encoding, &mut taglen) else {
        return;
    };

    let full_key = if !descriptor.is_empty() {
        let descr_len = descriptor.len();
        if !lang.is_empty() {
            format!("{key}-{descriptor}-{lang}")
        } else if (descr_len == 3 && is_iso639_2_lang(&descriptor))
            || (descr_len > 4
                && descriptor.as_bytes()[descr_len - 4] == b'-'
                && is_iso639_2_lang(&descriptor[descr_len - 3..]))
        {
            // Descriptor looks like a lang code: add trailing lang to keep
            // the key unambiguous on the write side.
            format!("{key}-{descriptor}-und")
        } else {
            format!("{key}-{descriptor}")
        }
    } else if lang.len() == 3 {
        format!("{key}-{lang}")
    } else {
        key.to_string()
    };

    let value = cstr(&dst);
    dict_set(metadata, &full_key, Some(&value), AV_DICT_DONT_OVERWRITE);
}

/// Read a GEOB frame (`read_geobtag`).
fn read_geobtag(
    io: &mut dyn AvioRead,
    mut taglen: i32,
    _tag: &str,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
) {
    if taglen < 1 {
        return;
    }
    let encoding = r8(io) as i32;
    taglen -= 1;

    let mime_type = match decode_str(io, 0, &mut taglen) {
        Ok(d) if taglen > 0 => cstr(&d),
        _ => return,
    };
    let file_name = match decode_str(io, encoding, &mut taglen) {
        Ok(d) if taglen > 0 => cstr(&d),
        _ => return,
    };
    let description = match decode_str(io, encoding, &mut taglen) {
        Ok(d) if taglen >= 0 => cstr(&d),
        _ => return,
    };
    let mut data = Vec::new();
    if taglen > 0 {
        data.resize(taglen as usize, 0);
        let len = read(io, &mut data);
        data.truncate(len);
    }
    extra_meta.push(Id3v2ExtraMeta {
        tag: "GEOB",
        data: Id3v2ExtraMetaData::Geob(Id3v2ExtraMetaGeob {
            datasize: data.len() as u32,
            mime_type,
            file_name,
            description,
            data,
        }),
    });
}

/// Read an APIC frame (`read_apic`).
fn read_apic(
    io: &mut dyn AvioRead,
    mut taglen: i32,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
    version: u8,
) {
    let end = io.avio_tell() + i64::from(taglen);
    if taglen <= 4 || (version == 2 && taglen <= 6) {
        let _ = io.avio_seek(end, 0);
        return;
    }
    let enc = r8(io) as i32;
    taglen -= 1;

    let mut mimetype = [0u8; 64];
    if version == 2 {
        if io.avio_read(&mut mimetype[..3]).is_err() {
            let _ = io.avio_seek(end, 0);
            return;
        }
        mimetype[3] = 0;
        taglen -= 3;
    } else {
        let ret = avio_get_str(io, taglen, &mut mimetype);
        if ret < 0 || ret >= taglen {
            let _ = io.avio_seek(end, 0);
            return;
        }
        taglen -= ret;
    }

    let mut id = AV_CODEC_ID_NONE;
    for (mime, codec) in ID3V2_MIME_TAGS {
        if strncasecmp(mime, &mimetype, 64) == 0 {
            id = *codec;
            break;
        }
    }
    if id == AV_CODEC_ID_NONE {
        let _ = io.avio_seek(end, 0);
        return;
    }

    let mut pic_type = r8(io) as i32;
    taglen -= 1;
    if !(0..ID3V2_PICTURE_TYPES.len() as i32).contains(&pic_type) {
        pic_type = 0;
    }
    let picture_type = ID3V2_PICTURE_TYPES[pic_type as usize];

    let Ok(description) = decode_str(io, enc, &mut taglen) else {
        let _ = io.avio_seek(end, 0);
        return;
    };
    let description = cstr(&description);

    if taglen <= 0 {
        let _ = io.avio_seek(end, 0);
        return;
    }
    let mut data = vec![0u8; taglen as usize];
    if read(io, &mut data) != taglen as usize {
        let _ = io.avio_seek(end, 0);
        return;
    }

    let mut description = description;
    rstrip_spaces(&mut description);
    extra_meta.push(Id3v2ExtraMeta {
        tag: "APIC",
        data: Id3v2ExtraMetaData::Apic(Id3v2ExtraMetaApic {
            id,
            picture_type,
            description,
            data,
        }),
    });
}

/// Read a PRIV frame (`read_priv`).
fn read_priv(
    io: &mut dyn AvioRead,
    mut taglen: i32,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
) {
    let owner = match decode_str(io, 0, &mut taglen) {
        Ok(d) => cstr(&d),
        Err(_) => return,
    };
    if taglen < 0 {
        return;
    }
    let mut data = vec![0u8; taglen as usize];
    if read(io, &mut data) != taglen as usize {
        return;
    }
    extra_meta.push(Id3v2ExtraMeta {
        tag: "PRIV",
        data: Id3v2ExtraMetaData::Priv(Id3v2ExtraMetaPriv { owner, data }),
    });
}

/// Read a CHAP frame (`read_chapter`).
fn read_chapter(
    io: &mut dyn AvioRead,
    mut len: i32,
    extra_meta: &mut Vec<Id3v2ExtraMeta>,
    version: u8,
) {
    let mut meta: Metadata = Vec::new();
    let element_id = match decode_str(io, 0, &mut len) {
        Ok(d) => cstr(&d),
        Err(_) => return,
    };
    if len < 16 {
        return;
    }
    let start = rb32(io);
    let end = rb32(io);
    skip(io, 8);

    len -= 16;
    while len > 10 {
        let mut tag = [0u8; 5];
        if read(io, &mut tag[..4]) < 4 {
            break;
        }
        /* Embedded frames use the same header as the surrounding tag.
         * 2.2 has no CHAP. 2.3 sizes are plain; 2.4 sizes are synchsafe. */
        let tlen = if version == 4 {
            get_size(io, 4)
        } else {
            rb32(io)
        };
        skip(io, 2);
        len -= 10;
        if tlen > len as u32 {
            break;
        }
        let fstart = io.avio_tell();
        let tagstr = cstr(&tag);
        if tag[0] == b'T' {
            read_ttag(io, tlen as i32, &mut meta, &tagstr);
        }
        let consumed = io.avio_tell() - fstart;
        if consumed < 0 || consumed > i64::from(tlen) {
            break;
        }
        if io.avio_seek(i64::from(tlen) - consumed, 1).is_err() {
            break;
        }
        len = (len as u32).wrapping_sub(tlen) as i32;
    }

    metadata_conv(&mut meta, None, Some(ID3V2_34_METADATA_CONV));
    metadata_conv(&mut meta, None, Some(ID3V2_4_METADATA_CONV));

    extra_meta.push(Id3v2ExtraMeta {
        tag: "CHAP",
        data: Id3v2ExtraMetaData::Chap(Id3v2ExtraMetaChap {
            element_id,
            start,
            end,
            meta,
        }),
    });
}

/// Parse one tag body after its 10-byte header (`id3v2_parse`).
#[allow(clippy::too_many_lines)] // literal port of the upstream frame loop
pub fn id3v2_parse(
    io: &mut dyn AvioRead,
    metadata: &mut Metadata,
    len: i32,
    version: u8,
    flags: u8,
) -> Vec<Id3v2ExtraMeta> {
    let mut extra_meta: Vec<Id3v2ExtraMeta> = Vec::new();
    let mut len = len;
    let isv34;
    let unsync;
    let mut tag = [0u8; 5];
    let mut end = io.avio_tell();
    let taghdrlen: i32;
    let comm_frame: &str;

    if end > i64::MAX - i64::from(len) - 10 {
        return extra_meta;
    }
    end += i64::from(len);

    'main: {
        match version {
            2 => {
                if flags & 0x40 != 0 {
                    // "compression" - the whole tag is skipped
                    break 'main;
                }
                isv34 = false;
                taghdrlen = 6;
                comm_frame = "COM";
            }
            3 | 4 => {
                isv34 = true;
                taghdrlen = 10;
                comm_frame = "COMM";
            }
            _ => {
                // unsupported version - the whole tag is skipped
                break 'main;
            }
        }

        unsync = flags & 0x80 != 0;

        if isv34 && flags & 0x40 != 0 {
            /* Extended header present, just skip over it */
            let mut extlen = get_size(io, 4) as i32;
            if version == 4 {
                /* In v2.4 the length includes the length field we just read. */
                extlen -= 4;
            }
            if extlen < 0 {
                break 'main;
            }
            skip(io, i64::from(extlen));
            len = len.wrapping_sub(extlen.wrapping_add(4));
            if len < 0 {
                break 'main;
            }
        }

        while len >= taghdrlen {
            let mut tflags: u32 = 0;
            let mut tunsync = false;
            let _dlen: u32;
            let mut tlen: u32;

            if isv34 {
                if read(io, &mut tag[..4]) < 4 {
                    break;
                }
                tag[4] = 0;
                if version == 3 {
                    tlen = rb32(io);
                } else {
                    /* some encoders incorrectly use v3 sizes instead of
                     * syncsafe ones, so check the next tag to see which one
                     * to use */
                    tlen = rb32(io);
                    if tlen > 0x7f {
                        let rem = (len - taghdrlen) as u32;
                        if tlen <= rem {
                            let cur = io.avio_tell();
                            let ss_tlen = size_to_syncsafe(tlen);
                            if is_syncsafe(tlen)
                                && check_tag(io, cur + 2 + i64::from(ss_tlen), rem - ss_tlen) == 1
                            {
                                tlen = ss_tlen;
                            } else if check_tag(io, cur + 2 + i64::from(tlen), rem - tlen) != 1 {
                                break;
                            }
                            let _ = io.avio_seek(cur, 0);
                        } else if is_syncsafe(tlen) {
                            tlen = size_to_syncsafe(tlen);
                        }
                    }
                }
                tflags = u32::from(rb16(io));
                tunsync = tflags & ID3V2_FLAG_UNSYNCH != 0;
            } else {
                if read(io, &mut tag[..3]) < 3 {
                    break;
                }
                tag[3] = 0;
                tlen = rb24(io);
            }
            if tlen > (1 << 28) {
                break;
            }
            len = (len as u32).wrapping_sub(taghdrlen as u32 + tlen) as i32;
            if len < 0 {
                break;
            }

            let next = io.avio_tell() + i64::from(tlen);

            if tlen == 0 {
                continue;
            }

            if tflags & ID3V2_FLAG_DATALEN != 0 {
                if tlen < 4 {
                    break;
                }
                _dlen = rb32(io);
                tlen -= 4;
            } else {
                _dlen = tlen;
            }

            let tcomp = tflags & ID3V2_FLAG_COMPRESSION != 0;
            let tencr = tflags & ID3V2_FLAG_ENCRYPTION != 0;

            let extra_func = get_extra_meta_func(tag, isv34);
            let tagstr = cstr(&tag);

            /* skip encrypted tags and, without zlib, compressed tags */
            if tencr || tcomp {
                skip(io, i64::from(tlen));
            } else if tag[0] == b'T'
                || tag[..4] == *b"USLT"
                || tagstr == comm_frame
                || extra_func.is_some()
            {
                let mut local: Option<SliceIo> = None;
                if unsync || tunsync {
                    let mut buffer = vec![0u8; tlen as usize];
                    if read(io, &mut buffer) != tlen as usize {
                        let _ = io.avio_seek(next, 0);
                        continue;
                    }
                    let buf_end = buffer.len();
                    let mut b = 0usize;
                    let mut t = 0usize;
                    while t != buf_end {
                        buffer[b] = buffer[t];
                        b += 1;
                        t += 1;
                        if t != buf_end && buffer[b - 1] == 0xff && buffer[t] == 0 {
                            t += 1;
                        }
                    }
                    buffer.truncate(b);
                    tlen = b as u32;
                    local = Some(SliceIo::new(buffer));
                }

                let pbx: &mut dyn AvioRead = match local.as_mut() {
                    Some(r) => r,
                    None => io,
                };

                if tag[0] == b'T' {
                    read_ttag(pbx, tlen as i32, metadata, &tagstr);
                } else if tag[..4] == *b"USLT" {
                    read_lang_descr_tag(pbx, "lyrics", tlen as i32, metadata);
                } else if tagstr == comm_frame {
                    read_lang_descr_tag(pbx, "comment", tlen as i32, metadata);
                } else if let Some(func) = extra_func {
                    match func {
                        ExtraMetaFunc::Geob => read_geobtag(pbx, tlen as i32, &tagstr, &mut extra_meta),
                        ExtraMetaFunc::Apic => read_apic(pbx, tlen as i32, &mut extra_meta, version),
                        ExtraMetaFunc::Chap => read_chapter(pbx, tlen as i32, &mut extra_meta, version),
                        ExtraMetaFunc::Priv => read_priv(pbx, tlen as i32, &mut extra_meta),
                    }
                }
            } else if tag[0] == 0 {
                skip(io, i64::from(tlen));
                break;
            }

            let _ = io.avio_seek(next, 0);
        }

        /* Footer preset, always 10 bytes, skip over it */
        if version == 4 && flags & 0x10 != 0 {
            end += 10;
        }
    }

    let _ = io.avio_seek(end, 0);
    extra_meta
}

/// In-memory read-only `AVIOContext` analogue for the unsynchronisation buffer
/// (`ffio_init_read_context` over a dyn buffer).
struct SliceIo {
    data: Vec<u8>,
    pos: usize,
}

impl SliceIo {
    fn new(data: Vec<u8>) -> Self {
        Self { data, pos: 0 }
    }
}

impl AvioRead for SliceIo {
    fn avio_read(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let n = buf.len().min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }

    fn avio_read_line(&mut self, buf: &mut [u8]) -> Result<usize, i32> {
        let mut n = 0;
        while n < buf.len() && self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            buf[n] = b;
            n += 1;
            if b == b'\n' {
                break;
            }
        }
        Ok(n)
    }

    fn avio_seek(&mut self, offset: i64, whence: i32) -> Result<i64, i32> {
        let base = match whence {
            0 => 0i64,
            1 => self.pos as i64,
            2 => self.data.len() as i64,
            _ => return Err(-22),
        };
        let target = base.checked_add(offset).ok_or(-22)?;
        if target < 0 {
            return Err(-22);
        }
        self.pos = target as usize;
        Ok(target)
    }

    fn avio_tell(&mut self) -> i64 {
        self.pos as i64
    }

    fn avio_size(&self) -> i64 {
        self.data.len() as i64
    }

    fn avio_eof(&self) -> bool {
        self.pos >= self.data.len()
    }
}

// ---------------------------------------------------------------------------
// read_internal / public entry points
// ---------------------------------------------------------------------------

/// Result of [`id3v2_read_dict`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Id3v2ReadResult {
    pub metadata: Metadata,
    pub extra_meta: Vec<Id3v2ExtraMeta>,
}

/// `id3v2_read_internal`: parse all consecutive `ID3v2` tags at the current
/// position, apply the metadata conversions and merge the v2.3 date fields.
pub fn id3v2_read_internal(
    io: &mut dyn AvioRead,
    magic: &[u8],
    max_search_size: i64,
) -> Id3v2ReadResult {
    let mut metadata: Metadata = Vec::new();
    let mut extra_meta: Vec<Id3v2ExtraMeta> = Vec::new();

    if max_search_size != 0 && max_search_size < i64::from(ID3V2_HEADER_SIZE) {
        return Id3v2ReadResult { metadata, extra_meta };
    }
    let start = io.avio_tell();
    loop {
        let off = io.avio_tell();
        if max_search_size != 0 && off - start >= max_search_size - i64::from(ID3V2_HEADER_SIZE)
        {
            let _ = io.avio_seek(off, 0);
            break;
        }
        let mut buf = [0u8; ID3V2_HEADER_SIZE as usize];
        let ret = read(io, &mut buf);
        if ret != ID3V2_HEADER_SIZE as usize {
            let _ = io.avio_seek(off, 0);
            break;
        }
        if id3v2_match(&buf, magic) {
            let len = ((buf[6] as i32 & 0x7f) << 21)
                | ((buf[7] as i32 & 0x7f) << 14)
                | ((buf[8] as i32 & 0x7f) << 7)
                | (buf[9] as i32 & 0x7f);
            let extras = id3v2_parse(io, &mut metadata, len, buf[3], buf[5]);
            extra_meta.extend(extras);
        } else {
            let _ = io.avio_seek(off, 0);
            break;
        }
    }
    metadata_conv(&mut metadata, None, Some(ID3V2_34_METADATA_CONV));
    metadata_conv(&mut metadata, None, Some(ID3V2_2_METADATA_CONV));
    metadata_conv(&mut metadata, None, Some(ID3V2_4_METADATA_CONV));
    merge_date(&mut metadata);
    Id3v2ReadResult { metadata, extra_meta }
}

/// `ff_id3v2_read_dict`.
pub fn id3v2_read_dict(io: &mut dyn AvioRead, magic: &[u8]) -> Id3v2ReadResult {
    id3v2_read_internal(io, magic, 0)
}

/// `ff_id3v2_read` with an explicit search limit.
pub fn id3v2_read(io: &mut dyn AvioRead, magic: &[u8], max_search_size: i64) -> Id3v2ReadResult {
    id3v2_read_internal(io, magic, max_search_size)
}

/// `is_number`.
fn is_number(s: &str) -> bool {
    s.bytes().all(|b| b.is_ascii_digit())
}

/// `get_date_tag`: exactly four digits.
fn get_date_tag(m: &Metadata, tag: &str) -> Option<String> {
    dict_get(m, tag, None, AV_DICT_MATCH_CASE)
        .map(|i| m[i].1.clone())
        .filter(|v| v.len() == 4 && is_number(v))
}

/// `merge_date`: TYER/TDAT/TIME (or the v2.2 TYE/TDA/TIM) become `date`.
pub fn merge_date(m: &mut Metadata) {
    let Some(year) = get_date_tag(m, "TYER").or_else(|| get_date_tag(m, "TYE")) else {
        return;
    };
    let mut date = year[..4.min(year.len())].to_string();
    dict_set(m, "TYER", None, 0);
    dict_set(m, "TYE", None, 0);

    let Some(dm) = get_date_tag(m, "TDAT").or_else(|| get_date_tag(m, "TDA")) else {
        if !date.is_empty() {
            let d = date.clone();
            dict_set(m, "date", Some(&d), 0);
        }
        return;
    };
    // snprintf(date + 4, sizeof(date) - 4, "-%.2s-%.2s", t->value + 2, t->value);
    date.push('-');
    date.push_str(&dm[2.min(dm.len())..4.min(dm.len())]);
    date.push('-');
    date.push_str(&dm[..2.min(dm.len())]);
    dict_set(m, "TDAT", None, 0);
    dict_set(m, "TDA", None, 0);

    let Some(time) = get_date_tag(m, "TIME").or_else(|| get_date_tag(m, "TIM")) else {
        if !date.is_empty() {
            let d = date.clone();
            dict_set(m, "date", Some(&d), 0);
        }
        return;
    };
    // snprintf(date + 10, sizeof(date) - 10, " %.2s:%.2s", t->value, t->value + 2);
    date.push(' ');
    date.push_str(&time[..2.min(time.len())]);
    date.push(':');
    date.push_str(&time[2.min(time.len())..4.min(time.len())]);
    dict_set(m, "TIME", None, 0);
    dict_set(m, "TIM", None, 0);

    if !date.is_empty() {
        dict_set(m, "date", Some(&date), 0);
    }
}

// ---------------------------------------------------------------------------
// ff_id3v2_parse_apic / ff_id3v2_parse_chapters / ff_id3v2_parse_priv
// ---------------------------------------------------------------------------

/// An attached picture as `ff_id3v2_parse_apic` would set it on the `AVStream`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2AttachedPicture {
    pub codec_id: i32,
    pub description: String,
    pub picture_type: &'static str,
    pub data: Vec<u8>,
}

/// `ff_id3v2_parse_apic` without stream creation.
#[must_use]
pub fn id3v2_parse_apic(extra_meta: &[Id3v2ExtraMeta]) -> Vec<Id3v2AttachedPicture> {
    let mut out = Vec::new();
    for meta in extra_meta {
        let Id3v2ExtraMetaData::Apic(apic) = &meta.data else {
            continue;
        };
        let mut codec_id = apic.id;
        let sig = apic
            .data
            .get(..8)
            .map_or(0, |b| b.iter().fold(0u64, |acc, &x| acc << 8 | u64::from(x)));
        if sig == PNGSIG {
            codec_id = AV_CODEC_ID_PNG;
        }
        out.push(Id3v2AttachedPicture {
            codec_id,
            description: apic.description.clone(),
            picture_type: apic.picture_type,
            data: apic.data.clone(),
        });
    }
    out
}

/// An `AVChapter` created from a `CHAP` frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Id3v2Chapter {
    pub id: u32,
    pub time_base: AVRational,
    pub start: i64,
    pub end: i64,
    pub metadata: Metadata,
}

/// `ff_id3v2_parse_chapters` without chapter allocation: `avpriv_new_chapter`
/// stores the element id as the chapter title, then the `CHAP` metadata is
/// copied over it with plain `av_dict_set` semantics.
#[must_use]
pub fn id3v2_parse_chapters(extra_meta: &[Id3v2ExtraMeta]) -> Vec<Id3v2Chapter> {
    let mut out = Vec::new();
    let mut id: u32 = 0;
    for meta in extra_meta {
        let Id3v2ExtraMetaData::Chap(chap) = &meta.data else {
            continue;
        };
        let chapter_id = id;
        id = id.wrapping_add(1);
        if chap.start > chap.end {
            continue;
        }
        let mut metadata: Metadata = Vec::new();
        dict_set(&mut metadata, "title", Some(&chap.element_id), 0);
        for (k, v) in &chap.meta {
            dict_set(&mut metadata, k, Some(v), 0);
        }
        out.push(Id3v2Chapter {
            id: chapter_id,
            time_base: AVRational { num: 1, den: 1000 },
            start: i64::from(chap.start),
            end: i64::from(chap.end),
            metadata,
        });
    }
    out
}

/// `ff_id3v2_parse_priv_dict`: `PRIV` owner/data pairs become
/// `id3v2_priv.<owner>` metadata with non-printable bytes `\xXX` escaped.
pub fn id3v2_parse_priv_dict(metadata: &mut Metadata, extra_meta: &[Id3v2ExtraMeta]) {
    for meta in extra_meta {
        let Id3v2ExtraMetaData::Priv(priv_) = &meta.data else {
            continue;
        };
        let key = format!("{ID3V2_PRIV_METADATA_PREFIX}{}", priv_.owner);
        let mut escaped = String::new();
        for &b in &priv_.data {
            if !(32..=126).contains(&b) || b == b'\\' {
                use std::fmt::Write as _;
                let _ = write!(escaped, "\\x{b:02x}");
            } else {
                escaped.push(b as char);
            }
        }
        dict_set(
            metadata,
            &key,
            Some(&escaped),
            AV_DICT_DONT_OVERWRITE,
        );
    }
}

// ---------------------------------------------------------------------------
// ID3v1 (id3v1.c)
// ---------------------------------------------------------------------------

fn get_string(metadata: &mut Metadata, key: &str, buf: &[u8]) {
    let mut str_buf: Vec<u8> = Vec::new();
    let mut first_free_space: Option<usize> = None;
    for &c in buf {
        if c == 0 {
            break;
        }
        if str_buf.len() >= 511 {
            break;
        }
        if c == b' ' {
            if first_free_space.is_none() {
                first_free_space = Some(str_buf.len());
            }
        } else {
            first_free_space = None;
        }
        str_buf.push(c);
    }
    if let Some(i) = first_free_space {
        str_buf.truncate(i);
    }
    if !str_buf.is_empty() {
        let v = String::from_utf8_lossy(&str_buf).into_owned();
        dict_set(metadata, key, Some(&v), 0);
    }
}

/// `parse_tag`: returns -1 when the buffer is not an `ID3v1` tag.
pub fn id3v1_parse_tag(metadata: &mut Metadata, buf: &[u8; ID3V1_TAG_SIZE]) -> i32 {
    if !(buf[0] == b'T' && buf[1] == b'A' && buf[2] == b'G') {
        return -1;
    }
    get_string(metadata, "title", &buf[3..33]);
    get_string(metadata, "artist", &buf[33..63]);
    get_string(metadata, "album", &buf[63..93]);
    get_string(metadata, "date", &buf[93..97]);
    get_string(metadata, "comment", &buf[97..127]);
    if buf[125] == 0 && buf[126] != 0 {
        let v = buf[126].to_string();
        dict_set(metadata, "track", Some(&v), 0);
    }
    let genre = buf[127] as usize;
    if genre <= ID3V1_GENRE_MAX {
        dict_set(metadata, "genre", Some(ID3V1_GENRE_STR[genre]), 0);
    }
    0
}

/// `ff_id3v1_read`: read the trailing 128-byte `ID3v1` tag if the IO is
/// seekable and larger than 128 bytes.
pub fn id3v1_read(io: &mut dyn AvioRead, metadata: &mut Metadata) {
    let position = io.avio_tell();
    let filesize = io.avio_size();
    if filesize > ID3V1_TAG_SIZE as i64 {
        if io.avio_seek(filesize - ID3V1_TAG_SIZE as i64, 0).is_ok() {
            let mut buf = [0u8; ID3V1_TAG_SIZE];
            if read(io, &mut buf) == ID3V1_TAG_SIZE {
                let _ = id3v1_parse_tag(metadata, &buf);
            }
        }
        let _ = io.avio_seek(position, 0);
    }
}

fn id3v1_set_string(metadata: &Metadata, key: &str, buf: &mut [u8], off: usize, size: usize) -> bool {
    match dict_get(metadata, key, None, 0) {
        Some(i) => {
            // av_strlcpy: at most size - 1 bytes, NUL already present.
            let v = metadata[i].1.as_bytes();
            let n = (size - 1).min(v.len());
            buf[off..off + n].copy_from_slice(&v[..n]);
            true
        }
        None => false,
    }
}

/// `id3v1_create_tag`: fill a 128-byte `ID3v1` tag from the (already
/// ID3v2-converted) metadata dictionary; returns the number of fields set.
pub fn id3v1_create_tag(metadata: &Metadata, buf: &mut [u8; ID3V1_TAG_SIZE]) -> i32 {
    let mut count = 0;
    buf.fill(0);
    buf[0] = b'T';
    buf[1] = b'A';
    buf[2] = b'G';

    // We knowingly overspecify each tag length by one byte to compensate for
    // the mandatory NUL byte added by av_strlcpy.
    count += i32::from(id3v1_set_string(metadata, "TIT2", buf, 3, 30 + 1));
    count += i32::from(id3v1_set_string(metadata, "TPE1", buf, 33, 30 + 1));
    count += i32::from(id3v1_set_string(metadata, "TALB", buf, 63, 30 + 1));

    if let Some(year) = dict_get(metadata, "TYER", None, 0)
        .or_else(|| dict_get(metadata, "TDRC", None, 0))
        .or_else(|| dict_get(metadata, "TDAT", None, 0))
    {
        let v = metadata[year].1.as_bytes();
        let n = 4.min(v.len());
        buf[93..93 + n].copy_from_slice(&v[..n]);
        count += 1;
    }
    count += i32::from(id3v1_set_string(metadata, "comment", buf, 97, 30 + 1));
    if let Some(track) = dict_get(metadata, "TRCK", None, 0) {
        buf[125] = 0;
        buf[126] = c_atoi(&metadata[track].1) as u8;
        count += 1;
    }
    buf[127] = 0xFF; /* default to unknown genre */
    if let Some(genre) = dict_get(metadata, "TCON", None, 0) {
        for (i, name) in ID3V1_GENRE_STR.iter().enumerate() {
            if metadata[genre].1.eq_ignore_ascii_case(name) {
                buf[127] = i as u8;
                count += 1;
                break;
            }
        }
    }
    count
}

/// C `atoi`: skip whitespace, optional sign, decimal digits, saturate like
/// `strtol` (glibc clamps to long range), then truncate to int.
fn c_atoi(s: &str) -> i32 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut val: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        val = val.saturating_mul(10).saturating_add(i64::from(b[i] - b'0'));
        i += 1;
    }
    let v = if neg { -val } else { val };
    v as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    /// ID3v2.4 tag with one frame.
    fn tag_v4(frame_id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend_from_slice(frame_id);
        let sz = payload.len() as u32;
        body.extend_from_slice(&[(sz >> 21) as u8 & 0x7f, (sz >> 14) as u8 & 0x7f, (sz >> 7) as u8 & 0x7f, sz as u8 & 0x7f]);
        body.extend_from_slice(&[0, 0]);
        body.extend_from_slice(payload);
        let n = body.len() as u32;
        let mut out = b"ID3\x04\x00\x00".to_vec();
        out.extend_from_slice(&[(n >> 21) as u8 & 0x7f, (n >> 14) as u8 & 0x7f, (n >> 7) as u8 & 0x7f, n as u8 & 0x7f]);
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn syncsafe_helpers() {
        assert!(is_syncsafe(0));
        assert!(is_syncsafe(0x7f));
        assert!(!is_syncsafe(0x80));
        assert!(!is_syncsafe(0x8000));
        assert_eq!(size_to_syncsafe(0), 0);
        assert_eq!(size_to_syncsafe(0x7f), 0x7f);
        // input is a 32-bit value whose four bytes are each < 0x80 (the
        // "plain size that happens to look syncsafe" case check_tag uses).
        assert_eq!(size_to_syncsafe(0x148), 0xc8);
        assert_eq!(size_to_syncsafe(0x7f7f), 0x3fff);
        assert_eq!(size_to_syncsafe(0x7f7f_7f7f), 0x0fff_ffff);
        // quirk of the upstream bit-twiddling: a plain size with the high bit
        // of a byte set loses that bit in the conversion.
        assert_eq!(size_to_syncsafe(0x80), 0);
    }

    #[test]
    fn sscanf_like_c() {
        assert_eq!(sscanf_int(b"42"), Some(42));
        assert_eq!(sscanf_int(b"  -7xyz"), Some(-7i32 as u32));
        assert_eq!(sscanf_int(b"+3"), Some(3));
        assert_eq!(sscanf_int(b"x3"), None);
        assert_eq!(sscanf_int(b""), None);
        assert_eq!(sscanf_paren_int(b"(17)"), Some(17));
        assert_eq!(sscanf_paren_int(b"( 5 )"), Some(5));
        assert_eq!(sscanf_paren_int(b"(17"), Some(17)); // sscanf returns 1 on %d even without ')'
        assert_eq!(sscanf_paren_int(b"()"), None);
        assert_eq!(sscanf_paren_int(b"17"), None);
    }

    #[test]
    fn is_tag_charset() {
        assert!(is_tag(b"TIT2"));
        assert!(is_tag(b"A0Z9"));
        assert!(!is_tag(b"TiT2"));
        assert!(!is_tag(b""));
        assert!(!is_tag(b"TI 2"));
    }

    #[test]
    fn decode_str_encodings() {
        // ISO-8859-1 -> UTF-8, NUL terminated, maxread updated
        let mut io = MemoryIo::from_slice(b"h\xe9llo\0rest");
        let mut left = 8;
        let out = decode_str(&mut io, 0, &mut left).unwrap();
        assert_eq!(cstr(&out), "h\u{e9}llo");
        assert_eq!(left, 2); // consumed h, e9, l, l, o, NUL

        // UTF-8 raw copy stops at NUL
        let mut io = MemoryIo::from_slice(b"ab\0cd");
        let mut left = 5;
        let out = decode_str(&mut io, 3, &mut left).unwrap();
        assert_eq!(out, b"ab\0");
        assert_eq!(left, 2);

        // UTF-16 LE BOM
        let mut io = MemoryIo::from_slice(b"\xff\xfeh\x00i\x00\x00\x00");
        let mut left = 8;
        let out = decode_str(&mut io, 1, &mut left).unwrap();
        assert_eq!(cstr(&out), "hi");
        assert_eq!(left, 0);

        // UTF-16 BE BOM then a surrogate pair (U+1F600)
        let mut io = MemoryIo::from_slice(b"\xfe\xff\xd8\x3d\xde\x00\x00\x00");
        let mut left = 8;
        let out = decode_str(&mut io, 1, &mut left).unwrap();
        assert_eq!(cstr(&out), "\u{1F600}");

        // empty string without BOM: single NUL
        let mut io = MemoryIo::from_slice(b"\x00\x00xx");
        let mut left = 4;
        let out = decode_str(&mut io, 1, &mut left).unwrap();
        assert_eq!(out, b"\0");
        assert_eq!(left, 2);

        // incorrect BOM: error, maxread updated
        let mut io = MemoryIo::from_slice(b"\x12\x34xx");
        let mut left = 4;
        assert_eq!(decode_str(&mut io, 1, &mut left), Err(AVERROR_INVALIDDATA));
        assert_eq!(left, 2);

        // BOM truncated: input too short, error before reading
        let mut io = MemoryIo::from_slice(b"\xff");
        let mut left = 1;
        assert_eq!(decode_str(&mut io, 1, &mut left), Err(AVERROR_INVALIDDATA));

        // zero length: single NUL
        let mut io = MemoryIo::from_slice(b"");
        let mut left = 0;
        let out = decode_str(&mut io, 0, &mut left).unwrap();
        assert_eq!(out, b"\0");
    }

    #[test]
    fn put_utf8_old_style() {
        let mut v = Vec::new();
        put_utf8(b'A' as u32, &mut v);
        put_utf8(0xe9, &mut v);
        put_utf8(0x20ac, &mut v);
        put_utf8(0x1F600, &mut v);
        assert_eq!(v, vec![0x41, 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x98, 0x80]);
    }

    #[test]
    fn merge_date_variants() {
        let mut m: Metadata = vec![("TYER".into(), "2004".into())];
        merge_date(&mut m);
        assert_eq!(m, vec![("date".to_string(), "2004".to_string())]);

        let mut m: Metadata = vec![
            ("TYER".into(), "2004".into()),
            ("TDAT".into(), "0605".into()),
        ];
        merge_date(&mut m);
        assert_eq!(m, vec![("date".to_string(), "2004-05-06".to_string())]);

        let mut m: Metadata = vec![
            ("TYE".into(), "1987".into()),
            ("TDA".into(), "1231".into()),
            ("TIM".into(), "1011".into()),
        ];
        merge_date(&mut m);
        assert_eq!(m, vec![("date".to_string(), "1987-31-12 10:11".to_string())]);

        // non-numeric or wrong-length values are ignored
        let mut m: Metadata = vec![("TYER".into(), "20a4".into())];
        merge_date(&mut m);
        assert_eq!(m, vec![("TYER".to_string(), "20a4".to_string())]);
    }

    #[test]
    fn id3v1_roundtrip() {
        let mut v1 = [0u8; ID3V1_TAG_SIZE];
        v1[..3].copy_from_slice(b"TAG");
        v1[3..8].copy_from_slice(b"Title");
        v1[33..37].copy_from_slice(b"Art.");
        v1[93..97].copy_from_slice(b"1999");
        v1[125] = 0;
        v1[126] = 9;
        v1[127] = 17;
        let mut m = Metadata::new();
        assert_eq!(id3v1_parse_tag(&mut m, &v1), 0);
        assert_eq!(m[0], ("title".to_string(), "Title".to_string()));
        assert_eq!(m[1], ("artist".to_string(), "Art.".to_string()));
        assert_eq!(m[2], ("date".to_string(), "1999".to_string()));
        assert_eq!(m[3], ("track".to_string(), "9".to_string()));
        assert_eq!(m[4], ("genre".to_string(), "Rock".to_string()));

        // write-back uses the native ID3v2 keys
        let m2: Metadata = vec![
            ("TIT2".into(), "Title".into()),
            ("TPE1".into(), "Art.".into()),
            ("TDRC".into(), "1999".into()),
            ("TRCK".into(), "9".into()),
            ("TCON".into(), "Rock".into()),
        ];
        let mut out = [0u8; ID3V1_TAG_SIZE];
        assert!(id3v1_create_tag(&m2, &mut out) > 0);
        assert_eq!(&out[..8], b"TAGTitle");
        assert_eq!(&out[93..97], b"1999");
        assert_eq!(out[126], 9);
        assert_eq!(out[127], 17);

        // no fields -> nothing written (count 0), genre stays 0xff
        let m3 = Metadata::new();
        assert_eq!(id3v1_create_tag(&m3, &mut out), 0);
        assert_eq!(out[127], 0xff);
    }

    #[test]
    fn read_stops_at_requested_search_limit() {
        let tag = tag_v4(b"TIT2", b"\x03hi\0");
        // limit 10: the first check (0 >= 10 - 10) stops before reading.
        let res = {
            let mut io = MemoryIo::from_slice(&tag);
            id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, 10)
        };
        assert_eq!(res.metadata, []);
        // no limit: parsed, position at tag end.
        let mut io = MemoryIo::from_slice(&tag);
        let res = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, 0);
        assert_eq!(res.metadata, vec![("title".to_string(), "hi".to_string())]);
        assert_eq!(io.avio_tell(), tag.len() as i64);
        // a non-matching prefix is not consumed
        let mut io = MemoryIo::from_slice(b"XY");
        let res = id3v2_read(&mut io, ID3V2_DEFAULT_MAGIC, 0);
        assert_eq!(res.metadata, []);
        assert_eq!(io.avio_tell(), 0);
    }

    #[test]
    fn language_codes() {
        assert!(is_iso639_2_lang("eng"));
        assert!(is_iso639_2_lang("ger"));
        assert!(is_iso639_2_lang("deu"));
        assert!(is_iso639_2_lang("en"));
        assert!(!is_iso639_2_lang("zzz"));
        assert!(!is_iso639_2_lang(""));
    }
}
