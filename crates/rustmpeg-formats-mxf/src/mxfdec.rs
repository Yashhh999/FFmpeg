//! MXF demuxer: literal port of `libavformat/mxfdec.c` (FFmpeg release/9.1).
//!
//! The C code is a pointer-graph of metadata sets; this port keeps the same
//! shape with indices into one `MetadataGroups` store. Everything that is
//! observable through the `InputFormat` API (stream parameters, packet
//! payload/size/timestamps/position/flags, seek landing) follows the C
//! control flow and integer math.
//!
//! Not representable through this repo's `AVStream`/`AVCodecParameters` and
//! therefore not exposed (see the crate docs for the full list): `need_parsing`,
//! display aspect ratio, mastering-display/content-light side data, MCA
//! custom channel order and audio service type side data.

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::field_order;
use rustmpeg_format_core::avio::AvioRead;
use rustmpeg_format_core::context::{AVFormatContext, AVStream, InputFormat};
use rustmpeg_util::mathematics::{av_rescale, av_rescale_q};
use rustmpeg_util::rational::av_mul_q;
use rustmpeg_util::{
    av_clip, av_sat_add64, av_sat_sub64, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
    AVPacket, AVRational, AV_NOPTS_VALUE,
};

use crate::mxf::*;
use crate::timecode::{
    av_timecode_init, av_timecode_make_string, AV_TIMECODE_FLAG_DROPFRAME,
};
use crate::utils::*;

/// `MXF_MAX_CHUNK_SIZE`.
const MXF_MAX_CHUNK_SIZE: i64 = 32 << 20;
/// `RUN_IN_MAX` (S377m-2004 5.5 / S377-1-2009 6.5, +1 for tolerance).
const RUN_IN_MAX: i64 = 65535 + 1;
/// `INT_MAX` as used by the C code in ratio/clamp checks.
const INT_MAX: i64 = i32::MAX as i64;

/// `AVINDEX_KEYFRAME`.
const AVINDEX_KEYFRAME: i32 = 0x0001;
/// `AVSEEK_FLAG_BACKWARD`.
pub const AVSEEK_FLAG_BACKWARD: i32 = 1;
/// `AVSEEK_FLAG_ANY`.
pub const AVSEEK_FLAG_ANY: i32 = 4;

/// `IS_KLV_KEY(x, y)`: prefix compare against `sizeof(y)`.
fn is_klv_key(key: &Uid, prefix: &[u8]) -> bool {
    key[..prefix.len()] == *prefix
}

/// `KLVPacket`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct KlvPacket {
    key: Uid,
    offset: i64,
    length: u64,
    next_klv: i64,
}

/// `MXFPartitionType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum PartitionType {
    #[default]
    Header,
    BodyPartition,
    Footer,
}

/// `MXFOP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum MxfOp {
    #[default]
    Unknown,
    Op1a,
    Op1b,
    Op1c,
    Op2a,
    Op2b,
    Op2c,
    Op3a,
    Op3b,
    Op3c,
    OpAtom,
    SonyOpt,
}

/// `MXFWrappingScheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum WrappingScheme {
    #[default]
    Unknown,
    Frame,
    Clip,
}

/// `MXFPartition`.
#[derive(Debug, Clone, Copy, Default)]
struct MxfPartition {
    closed: bool,
    complete: bool,
    r#type: PartitionType,
    previous_partition: u64,
    index_sid: i32,
    body_sid: i32,
    essence_offset: i64,
    essence_length: i64,
    kag_size: i32,
    header_byte_count: i64,
    index_byte_count: i64,
    pack_length: i32,
    pack_ofs: i64,
    body_offset: i64,
    first_essence_klv: Option<KlvPacket>,
}

/// `MXFMetadataSet` base.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct MetaSet {
    uid: Uid,
    partition_score: u64,
}

trait HasMeta {
    fn meta(&self) -> &MetaSet;
}

trait MxfMetaItem: HasMeta {
    fn meta_mut(&mut self) -> &mut MetaSet;
    fn read_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        size: i32,
        uid: &Uid,
    ) -> Result<(), i32>;
}

macro_rules! impl_meta_item {
    ($t:ty) => {
        impl HasMeta for $t {
            fn meta(&self) -> &MetaSet {
                &self.meta
            }
        }
        impl MxfMetaItem for $t {
            fn meta_mut(&mut self) -> &mut MetaSet {
                &mut self.meta
            }
            fn read_tag(
                &mut self,
                io: &mut dyn AvioRead,
                tag: i32,
                size: i32,
                uid: &Uid,
            ) -> Result<(), i32> {
                self.parse_tag(io, tag, size, uid)
            }
        }
    };
}

/// `MXFPackage` (material or source package).
#[derive(Debug, Clone, Default)]
struct Package {
    meta: MetaSet,
    package_uid: Uid,
    package_ul: Uid,
    tracks_refs: Vec<Uid>,
    descriptor_ref: Uid,
    name: Option<String>,
    comment_refs: Vec<Uid>,
}

/// `MXFStructuralComponent` (SourceClip).
#[derive(Debug, Clone, Default)]
struct StructuralComponent {
    meta: MetaSet,
    source_package_ul: Uid,
    source_package_uid: Uid,
    duration: i64,
    start_position: i64,
    source_track_id: i32,
}

/// `MXFSequence`.
#[derive(Debug, Clone, Default)]
struct Sequence {
    meta: MetaSet,
    data_definition_ul: Uid,
    structural_components_refs: Vec<Uid>,
    duration: i64,
}

/// `MXFTimecodeComponent`.
#[derive(Debug, Clone, Copy, Default)]
struct TimecodeComponent {
    meta: MetaSet,
    drop_frame: i32,
    start_frame: i64,
    rate: AVRational,
}

/// `MXFPulldownComponent`.
#[derive(Debug, Clone, Copy, Default)]
struct PulldownComponent {
    meta: MetaSet,
    input_segment_ref: Uid,
}

/// `MXFEssenceGroup`.
#[derive(Debug, Clone, Default)]
struct EssenceGroup {
    meta: MetaSet,
    structural_components_refs: Vec<Uid>,
    duration: i64,
}

/// `MXFTaggedValue`.
#[derive(Debug, Clone, Default)]
struct TaggedValue {
    meta: MetaSet,
    name: Option<String>,
    value: Option<String>,
}

/// `MXFTrack`.
#[derive(Debug, Clone, Default)]
struct Track {
    meta: MetaSet,
    /// Resolved `MXFSequence` index (`sequence` pointer in C).
    sequence: Option<usize>,
    sequence_ref: Uid,
    track_id: i32,
    name: Option<String>,
    track_number: [u8; 4],
    edit_rate: AVRational,
    intra_only: i32,
    sample_count: u64,
    original_duration: i64,
    index_sid: i32,
    body_sid: i32,
    wrapping: WrappingScheme,
    edit_units_per_packet: i32,
    origin: i64,
}

/// `MXFDescriptor`.
#[derive(Debug, Clone)]
struct Descriptor {
    meta: MetaSet,
    essence_container_ul: Uid,
    essence_codec_ul: Uid,
    codec_ul: Uid,
    sample_rate: AVRational,
    aspect_ratio: AVRational,
    width: i32,
    height: i32,
    frame_layout: i32,
    video_line_map: [i32; 2],
    field_dominance: i32,
    channels: i32,
    bits_per_sample: i32,
    duration: i64,
    component_depth: u32,
    black_ref_level: u32,
    white_ref_level: u32,
    color_range: u32,
    horiz_subsampling: u32,
    vert_subsampling: u32,
    file_descriptors_refs: Vec<Uid>,
    sub_descriptors_refs: Vec<Uid>,
    linked_track_id: i32,
    extradata: Vec<u8>,
    pix_fmt: i32,
    color_primaries_ul: Uid,
    color_trc_ul: Uid,
    color_space_ul: Uid,
}

impl Default for Descriptor {
    fn default() -> Self {
        Self {
            meta: MetaSet::default(),
            essence_container_ul: [0; 16],
            essence_codec_ul: [0; 16],
            codec_ul: [0; 16],
            sample_rate: AVRational::new(0, 0),
            aspect_ratio: AVRational::new(0, 0),
            width: 0,
            height: 0,
            frame_layout: 0,
            video_line_map: [0; 2],
            field_dominance: 0,
            channels: 0,
            bits_per_sample: 0,
            duration: AV_NOPTS_VALUE,
            component_depth: 0,
            black_ref_level: 0,
            white_ref_level: 0,
            color_range: 0,
            horiz_subsampling: 0,
            vert_subsampling: 0,
            file_descriptors_refs: Vec::new(),
            sub_descriptors_refs: Vec::new(),
            linked_track_id: 0,
            extradata: Vec::new(),
            pix_fmt: -1, // AV_PIX_FMT_NONE
            color_primaries_ul: [0; 16],
            color_trc_ul: [0; 16],
            color_space_ul: [0; 16],
        }
    }
}

/// `MXFMCASubDescriptor` (channel/soundfield/group labels).
#[derive(Debug, Clone, Default)]
struct McaSubDescriptor {
    meta: MetaSet,
    mca_link_id: Uid,
    soundfield_group_link_id: Uid,
    group_of_soundfield_groups_link_id_refs: Vec<Uid>,
    mca_label_dictionary_id: Uid,
    mca_channel_id: i32,
    language: Option<String>,
}

/// `MXFFFV1SubDescriptor`.
#[derive(Debug, Clone, Default)]
struct Ffv1SubDescriptor {
    meta: MetaSet,
    extradata: Vec<u8>,
}

/// `MXFCryptoContext`.
#[derive(Debug, Clone, Copy, Default)]
struct CryptoContext {
    meta: MetaSet,
    source_container_ul: Uid,
}

/// `MXFEssenceContainerData`.
#[derive(Debug, Clone, Copy, Default)]
struct EssenceContainerData {
    meta: MetaSet,
    package_uid: Uid,
    package_ul: Uid,
    index_sid: i32,
    body_sid: i32,
}

/// `MXFIndexTableSegment`.
#[derive(Debug, Clone, Default)]
struct IndexTableSegment {
    meta: MetaSet,
    edit_unit_byte_count: u32,
    index_sid: i32,
    body_sid: i32,
    index_edit_rate: AVRational,
    index_start_position: u64,
    index_duration: u64,
    temporal_offset_entries: Vec<i8>,
    flag_entries: Vec<i32>,
    stream_offset_entries: Vec<u64>,
    nb_index_entries: i32,
    offset: i64,
    /// Stand-in for the C pointer test `if (segment->temporal_offset_entries)`.
    entries_parsed: bool,
}

/// `AVIndexEntry` (the fake-index search only reads timestamp/flags; the
/// remaining ABI fields are kept for fidelity).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default)]
struct AvIndexEntry {
    pos: i64,
    timestamp: i64,
    flags: i32,
    size: i32,
    min_distance: i32,
}

/// `MXFIndexTable`.
#[derive(Debug, Clone, Default)]
struct IndexTable {
    index_sid: i32,
    body_sid: i32,
    nb_ptses: i32,
    first_dts: i64,
    ptses: Vec<i64>,
    nb_segments: i32,
    segments: Vec<usize>,
    fake_index: Vec<AvIndexEntry>,
    offsets: Vec<i8>,
}

impl_meta_item!(Package);
impl_meta_item!(StructuralComponent);
impl_meta_item!(Sequence);
impl_meta_item!(TimecodeComponent);
impl_meta_item!(PulldownComponent);
impl_meta_item!(EssenceGroup);
impl_meta_item!(TaggedValue);
impl_meta_item!(Track);
impl_meta_item!(Descriptor);
impl_meta_item!(McaSubDescriptor);
impl_meta_item!(Ffv1SubDescriptor);
impl_meta_item!(CryptoContext);
impl_meta_item!(EssenceContainerData);
impl_meta_item!(IndexTableSegment);

/// One metadata-set group per `MXFMetadataSetType`.
#[derive(Default)]
struct MetadataGroups {
    material_packages: Vec<Package>,
    source_packages: Vec<Package>,
    source_clips: Vec<StructuralComponent>,
    timecode_components: Vec<TimecodeComponent>,
    pulldown_components: Vec<PulldownComponent>,
    sequences: Vec<Sequence>,
    multiple_descriptors: Vec<Descriptor>,
    descriptors: Vec<Descriptor>,
    tracks: Vec<Track>,
    crypto_contexts: Vec<CryptoContext>,
    index_table_segments: Vec<IndexTableSegment>,
    essence_container_data: Vec<EssenceContainerData>,
    essence_groups: Vec<EssenceGroup>,
    tagged_values: Vec<TaggedValue>,
    audio_channel_label_sub_descriptors: Vec<McaSubDescriptor>,
    soundfield_group_label_sub_descriptors: Vec<McaSubDescriptor>,
    group_of_soundfield_groups_label_sub_descriptors: Vec<McaSubDescriptor>,
    ffv1_sub_descriptors: Vec<Ffv1SubDescriptor>,
}

/// Metadata read-table dispatch: encodes the C function pointer and the
/// metadata-set type that receives the parsed object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadKind {
    PrimerPack,
    PartitionPack,
    Preface,
    Identification,
    ContentStorage,
    SourcePackage,
    MaterialPackage,
    Sequence,
    EssenceGroup,
    SourceClip,
    TaggedValue,
    MultipleDescriptor,
    Descriptor,
    AudioChannelLabelSubDescriptor,
    SoundfieldGroupLabelSubDescriptor,
    GroupOfSoundfieldGroupsLabelSubDescriptor,
    Ffv1SubDescriptor,
    Track,
    TimecodeComponent,
    PulldownComponent,
    CryptoContext,
    IndexTableSegment,
    EssenceContainerData,
}

/// `MXFMetadataReadTableEntry`.
struct MetaReadEntry {
    key: Uid,
    read: Option<ReadKind>,
}

const fn entry(key: Uid, read: Option<ReadKind>) -> MetaReadEntry {
    MetaReadEntry { key, read }
}

/// `mxf_metadata_read_table`.
static METADATA_READ_TABLE: &[MetaReadEntry] = &[
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x05,0x01,0x00], Some(ReadKind::PrimerPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x02,0x01,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x02,0x02,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x02,0x03,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x02,0x04,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x03,0x01,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x03,0x02,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x03,0x03,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x03,0x04,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x04,0x02,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x05,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x04,0x04,0x00], Some(ReadKind::PartitionPack)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x2f,0x00], Some(ReadKind::Preface)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x30,0x00], Some(ReadKind::Identification)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x18,0x00], Some(ReadKind::ContentStorage)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x37,0x00], Some(ReadKind::SourcePackage)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x36,0x00], Some(ReadKind::MaterialPackage)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x0f,0x00], Some(ReadKind::Sequence)),
    entry([0x06,0x0E,0x2B,0x34,0x02,0x53,0x01,0x01,0x0D,0x01,0x01,0x01,0x01,0x01,0x05,0x00], Some(ReadKind::EssenceGroup)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x11,0x00], Some(ReadKind::SourceClip)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x3f,0x00], Some(ReadKind::TaggedValue)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x44,0x00], Some(ReadKind::MultipleDescriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x42,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x28,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x29,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x48,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x47,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x51,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x5b,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x5c,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x5e,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x64,0x00], Some(ReadKind::Descriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x6b,0x00], Some(ReadKind::AudioChannelLabelSubDescriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x6c,0x00], Some(ReadKind::SoundfieldGroupLabelSubDescriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x6d,0x00], Some(ReadKind::GroupOfSoundfieldGroupsLabelSubDescriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x81,0x03], Some(ReadKind::Ffv1SubDescriptor)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x3A,0x00], Some(ReadKind::Track)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x3B,0x00], Some(ReadKind::Track)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x14,0x00], Some(ReadKind::TimecodeComponent)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x0c,0x00], Some(ReadKind::PulldownComponent)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x04,0x01,0x02,0x02,0x00,0x00], Some(ReadKind::CryptoContext)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x02,0x01,0x01,0x10,0x01,0x00], Some(ReadKind::IndexTableSegment)),
    entry([0x06,0x0e,0x2b,0x34,0x02,0x53,0x01,0x01,0x0d,0x01,0x01,0x01,0x01,0x01,0x23,0x00], Some(ReadKind::EssenceContainerData)),
    // KLV fill, skip
    entry([0x06,0x0E,0x2B,0x34,0x01,0x01,0x01,0x02,0x03,0x01,0x02,0x10,0x01,0x00,0x00,0x00], None),
];

// ---------------------------------------------------------------------------
// AVIO helpers on top of AvioRead
// ---------------------------------------------------------------------------

/// `avio_read` into a UID (partial reads leave the rest untouched).
fn read_uid(io: &mut dyn AvioRead, dst: &mut Uid) {
    let _ = avio_read(io, dst);
}

/// `mxf_read_utf16be_string`.
fn read_utf16be_string(io: &mut dyn AvioRead, size: i32) -> String {
    String::from_utf8_lossy(&avio_get_str16(io, size, true)).into_owned()
}

/// `mxf_read_utf16le_string`.
fn read_utf16le_string(io: &mut dyn AvioRead, size: i32) -> String {
    String::from_utf8_lossy(&avio_get_str16(io, size, false)).into_owned()
}

/// `mxf_read_us_ascii_string`.
fn read_us_ascii_string(io: &mut dyn AvioRead, size: i32) -> String {
    let (bytes, _) = avio_get_str(io, size);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// `av_dict_set` on an ordered metadata list (replaces the first matching
/// key in place, otherwise appends - the AVDictionary behavior).
fn dict_set(dict: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(e) = dict.iter_mut().find(|(k, _)| k == key) {
        e.1 = value.to_string();
    } else {
        dict.push((key.to_string(), value.to_string()));
    }
}

/// `av_dict_set_int`.
fn dict_set_int(dict: &mut Vec<(String, String)>, key: &str, value: i64) {
    dict_set(dict, key, &value.to_string());
}

// ---------------------------------------------------------------------------
// KLV
// ---------------------------------------------------------------------------

/// `klv_decode_ber_length`.
fn klv_decode_ber_length(io: &mut dyn AvioRead, llen: &mut i32) -> Result<u64, i32> {
    let mut size = u64::from(avio_r8(io));
    if size & 0x80 != 0 {
        let bytes_num = (size & 0x7f) as i32;
        // SMPTE 379M 5.3.4: at most 8 length bytes.
        if bytes_num > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        *llen = bytes_num + 1;
        size = 0;
        let mut n = bytes_num;
        while n > 0 {
            n -= 1;
            size = (size << 8) | u64::from(avio_r8(io));
        }
    } else {
        *llen = 1;
    }
    if size > i64::MAX as u64 {
        return Err(AVERROR_INVALIDDATA);
    }
    Ok(size)
}

/// `mxf_read_sync`.
fn mxf_read_sync(io: &mut dyn AvioRead, key: &[u8]) -> bool {
    let size = key.len() as i32;
    let mut i: i32 = 0;
    while i < size && !avio_feof(io) {
        let b = avio_r8(io);
        if b == key[0] {
            i = 0;
        } else if b != key[i as usize] {
            i = -1;
        }
        i += 1;
    }
    i == size
}

/// `mxf_read_sync_klv`: sync on the 4-byte `mxf_klv_key`.
fn mxf_read_sync_klv(io: &mut dyn AvioRead) -> bool {
    let target = u32::from_be_bytes(MXF_KLV_KEY);
    let mut key = avio_rb32(io);
    // key will never match mxf_klv_key on EOF
    if key == target {
        return true;
    }
    while !avio_feof(io) {
        key = key.wrapping_shl(8) | u32::from(avio_r8(io));
        if key == target {
            return true;
        }
    }
    false
}

/// `klv_read_packet`.
fn klv_read_packet(io: &mut dyn AvioRead, run_in: i64) -> Result<KlvPacket, i32> {
    if !mxf_read_sync_klv(io) {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut klv = KlvPacket::default();
    klv.offset = avio_tell(io) - 4;
    if klv.offset < run_in {
        return Err(AVERROR_INVALIDDATA);
    }
    klv.key[..4].copy_from_slice(&MXF_KLV_KEY);
    ffio_read_size(io, &mut klv.key[4..])?;
    let mut llen: i32 = 0;
    let length = klv_decode_ber_length(io, &mut llen)?;
    klv.length = length;
    if klv.offset > i64::MAX - 16 - i64::from(llen) {
        return Err(AVERROR_INVALIDDATA);
    }
    let pos = klv.offset + 16 + i64::from(llen);
    if pos > i64::MAX - length as i64 {
        return Err(AVERROR_INVALIDDATA);
    }
    klv.next_klv = pos + length as i64;
    Ok(klv)
}

// ---------------------------------------------------------------------------
// MxfDemuxer
// ---------------------------------------------------------------------------

/// MXF demuxer (`MXFContext` + the demuxer entry points).
pub struct MxfDemuxer {
    partitions: Vec<MxfPartition>,
    op: MxfOp,
    packages_refs: Vec<Uid>,
    essence_container_data_refs: Vec<Uid>,
    groups: MetadataGroups,
    local_tags: Vec<u8>,
    local_tags_count: usize,
    footer_partition: u64,
    current_klv_data: Option<KlvPacket>,
    run_in: i64,
    current_partition: Option<usize>,
    parsing_backward: bool,
    last_forward_tell: i64,
    last_forward_partition: usize,
    nb_index_tables: usize,
    index_tables: Vec<IndexTable>,
    /// `AVFormatContext`-level metadata (`s->metadata` stand-in).
    pub metadata: Vec<(String, String)>,
    /// `eia608_extract` private option (default 0).
    pub eia608_extract: bool,
    /// `st->priv_data` for each stream: index into `groups.tracks`.
    stream_tracks: Vec<Option<usize>>,
}

impl Default for MxfDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl MxfDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            partitions: Vec::new(),
            op: MxfOp::Unknown,
            packages_refs: Vec::new(),
            essence_container_data_refs: Vec::new(),
            groups: MetadataGroups::default(),
            local_tags: Vec::new(),
            local_tags_count: 0,
            footer_partition: 0,
            current_klv_data: None,
            run_in: 0,
            current_partition: None,
            parsing_backward: false,
            last_forward_tell: i64::MAX,
            last_forward_partition: 0,
            nb_index_tables: 0,
            index_tables: Vec::new(),
            metadata: Vec::new(),
            eia608_extract: false,
            stream_tracks: Vec::new(),
        }
    }

    // -- strong reference resolution --------------------------------------

    fn resolve_strong_ref<T: HasMeta>(sets: &[T], strong_ref: &Uid) -> Option<usize> {
        sets.iter().rposition(|m| m.meta().uid == *strong_ref)
    }

    fn resolve_track(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.tracks, uid)
    }
    fn resolve_sequence(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.sequences, uid)
    }
    fn resolve_descriptor_set(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.descriptors, uid)
    }
    fn resolve_multiple_descriptor(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.multiple_descriptors, uid)
    }
    fn resolve_source_package_set(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.source_packages, uid)
    }
    fn resolve_material_package(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.material_packages, uid)
    }
    fn resolve_essence_container_data(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.essence_container_data, uid)
    }
    fn resolve_source_clip_set(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.source_clips, uid)
    }
    fn resolve_essence_group_set(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.essence_groups, uid)
    }
    fn resolve_tagged_value(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.tagged_values, uid)
    }
    fn resolve_timecode_component_set(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.timecode_components, uid)
    }
    fn resolve_pulldown_component(&self, uid: &Uid) -> Option<usize> {
        Self::resolve_strong_ref(&self.groups.pulldown_components, uid)
    }

    /// `mxf_resolve_source_package`.
    fn mxf_resolve_source_package(&self, package_ul: Uid, package_uid: Uid) -> Option<usize> {
        for r in &self.packages_refs {
            let Some(idx) = self.resolve_source_package_set(r) else {
                continue;
            };
            let p = &self.groups.source_packages[idx];
            if p.package_ul == package_ul && p.package_uid == package_uid {
                return Some(idx);
            }
        }
        None
    }

    /// `mxf_resolve_timecode_component`.
    fn mxf_resolve_timecode_component(&self, strong_ref: &Uid) -> Option<TimecodeComponent> {
        if let Some(idx) = self.resolve_timecode_component_set(strong_ref) {
            return Some(self.groups.timecode_components[idx]);
        }
        if let Some(idx) = self.resolve_pulldown_component(strong_ref) {
            let input = self.groups.pulldown_components[idx].input_segment_ref;
            if let Some(tc) = self.resolve_timecode_component_set(&input) {
                return Some(self.groups.timecode_components[tc]);
            }
        }
        None
    }

    /// `mxf_resolve_descriptor`.
    fn mxf_resolve_descriptor(&self, strong_ref: &Uid, track_id: i32) -> Option<Descriptor> {
        if let Some(idx) = self.resolve_descriptor_set(strong_ref) {
            return Some(self.groups.descriptors[idx].clone());
        }
        if let Some(idx) = self.resolve_multiple_descriptor(strong_ref) {
            let desc = &self.groups.multiple_descriptors[idx];
            for r in &desc.file_descriptors_refs {
                let Some(fd) = self.resolve_descriptor_set(r) else {
                    continue;
                };
                if self.groups.descriptors[fd].linked_track_id == track_id {
                    return Some(self.groups.descriptors[fd].clone());
                }
            }
        }
        None
    }

    /// `mxf_resolve_sourceclip`: direct SourceClip, else through an
    /// EssenceGroup (first component whose package has a descriptor).
    fn mxf_resolve_sourceclip(&self, strong_ref: &Uid) -> Option<StructuralComponent> {
        if let Some(idx) = self.resolve_source_clip_set(strong_ref) {
            return Some(self.groups.source_clips[idx].clone());
        }
        let eg = self.resolve_essence_group_set(strong_ref)?;
        for r in &self.groups.essence_groups[eg].structural_components_refs {
            let Some(cidx) = self.resolve_source_clip_set(r) else {
                continue;
            };
            let component = &self.groups.source_clips[cidx];
            let Some(pkg) = self
                .mxf_resolve_source_package(component.source_package_ul, component.source_package_uid)
            else {
                continue;
            };
            let descriptor_ref = self.groups.source_packages[pkg].descriptor_ref;
            if self.resolve_descriptor_set(&descriptor_ref).is_some() {
                return Some(component.clone());
            }
        }
        None
    }

    // -- partition helpers ------------------------------------------------

    /// `partition_score`.
    fn partition_score(p: Option<&MxfPartition>) -> u64 {
        let Some(p) = p else { return 0 };
        let score: u64 = if p.r#type == PartitionType::Footer {
            5
        } else if p.complete {
            4
        } else if p.closed {
            3
        } else {
            1
        };
        (score << 60) | ((p.pack_ofs as u64) >> 4)
    }

    /// `find_body_sid_by_absolute_offset`.
    fn find_body_sid_by_absolute_offset(&self, offset: i64) -> i32 {
        let mut a: i32 = -1;
        let mut b: i32 = self.partitions.len() as i32;
        while b - a > 1 {
            let m = (a + b) >> 1;
            let pack_ofs = self.partitions[m as usize].pack_ofs;
            if pack_ofs <= offset {
                a = m;
            } else {
                b = m;
            }
        }
        if a == -1 {
            return 0;
        }
        self.partitions[a as usize].body_sid
    }

    // -- metadata set storage --------------------------------------------

    /// `mxf_add_metadata_set`: duplicate UIDs keep the higher partition
    /// score; the newer one is appended (later wins in resolution).
    fn add_metadata_set<T: HasMeta>(vec: &mut Vec<T>, item: T) {
        for existing in vec.iter() {
            if existing.meta().uid == item.meta().uid
                && existing.meta().partition_score > item.meta().partition_score
            {
                return;
            }
        }
        vec.push(item);
    }

    /// `mxf_metadataset_init`.
    fn mxf_metadataset_init(&self, meta: &mut MetaSet) {
        meta.partition_score = Self::partition_score(
            self.current_partition
                .and_then(|i| self.partitions.get(i)),
        );
    }

    // -- local tag parsing -------------------------------------------------

    /// Read one local tag header, mapping dynamic tags through the primer
    /// pack. Returns `(tag, size, next, uid)`.
    fn read_local_tag_header(
        &self,
        io: &mut dyn AvioRead,
    ) -> Result<(i32, i32, i64, Uid), i32> {
        let tag = i32::from(avio_rb16(io));
        let size = i32::from(avio_rb16(io));
        let next = avio_tell(io);
        let mut uid = [0u8; 16];
        if next < 0 || next > i64::MAX - i64::from(size) {
            return Err(if next < 0 {
                next as i32
            } else {
                AVERROR_INVALIDDATA
            });
        }
        let next = next + i64::from(size);
        if tag > 0x7FFF && size != 0 {
            for i in 0..self.local_tags_count {
                let local_tag = i32::from(u16::from_be_bytes([
                    self.local_tags[i * 18],
                    self.local_tags[i * 18 + 1],
                ]));
                if local_tag == tag {
                    uid.copy_from_slice(&self.local_tags[i * 18 + 2..i * 18 + 18]);
                }
            }
        }
        Ok((tag, size, next, uid))
    }

    /// Common tail of the local-tag loop: reject reads past the KLV end,
    /// otherwise seek forward to the next tag.
    fn local_tag_seek(
        io: &mut dyn AvioRead,
        klv_end: u64,
        next: i64,
    ) -> Result<(), i32> {
        if avio_tell(io) as u64 > klv_end {
            return Err(AVERROR_INVALIDDATA);
        }
        if avio_tell(io) <= next {
            let _ = avio_seek(io, next, SEEK_SET);
        }
        Ok(())
    }

    /// Generic loop for metadata-set items (`ctx_size > 0` in C).
    fn read_tags_loop<T: MxfMetaItem>(
        &self,
        io: &mut dyn AvioRead,
        klv_end: u64,
        item: &mut T,
    ) -> Result<(), i32> {
        while avio_tell(io) as u64 + 4 < klv_end && !avio_feof(io) {
            let (tag, size, next, uid) = self.read_local_tag_header(io)?;
            if size == 0 {
                continue;
            }
            if tag == 0x3C0A {
                let dst = &mut item.meta_mut().uid;
                read_uid(io, dst);
            } else {
                item.read_tag(io, tag, size, &uid)?;
            }
            Self::local_tag_seek(io, klv_end, next)?;
        }
        Ok(())
    }

    /// Context-level local sets (read function receives `mxf` itself).
    fn read_tags_loop_mxf(
        &mut self,
        io: &mut dyn AvioRead,
        klv_end: u64,
        read: ReadKind,
    ) -> Result<(), i32> {
        while avio_tell(io) as u64 + 4 < klv_end && !avio_feof(io) {
            let (tag, size, next, uid) = self.read_local_tag_header(io)?;
            if size == 0 {
                continue;
            }
            match read {
                ReadKind::ContentStorage => self.mxf_read_content_storage(io, tag)?,
                ReadKind::Preface => self.mxf_read_preface_metadata(io, tag, size, &uid)?,
                ReadKind::Identification => {
                    self.mxf_read_identification_metadata(io, tag, size)?
                }
                _ => {}
            }
            Self::local_tag_seek(io, klv_end, next)?;
        }
        Ok(())
    }

    /// `mxf_parse_klv`: dispatch one metadata KLV, either a local set
    /// (key[5] == 0x53) or a direct pack read.
    fn mxf_parse_klv(
        &mut self,
        io: &mut dyn AvioRead,
        klv: &KlvPacket,
        read: ReadKind,
    ) -> Result<(), i32> {
        if klv.key[5] == 0x53 {
            let klv_end = avio_tell(io) as u64 + klv.length;
            match read {
                ReadKind::ContentStorage | ReadKind::Preface | ReadKind::Identification => {
                    self.read_tags_loop_mxf(io, klv_end, read)
                }
                ReadKind::SourcePackage | ReadKind::MaterialPackage => {
                    let mut item = Package::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    if read == ReadKind::SourcePackage {
                        Self::add_metadata_set(&mut self.groups.source_packages, item);
                    } else {
                        Self::add_metadata_set(&mut self.groups.material_packages, item);
                    }
                    Ok(())
                }
                ReadKind::Sequence => {
                    let mut item = Sequence::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.sequences, item);
                    Ok(())
                }
                ReadKind::EssenceGroup => {
                    let mut item = EssenceGroup::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.essence_groups, item);
                    Ok(())
                }
                ReadKind::SourceClip => {
                    let mut item = StructuralComponent::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.source_clips, item);
                    Ok(())
                }
                ReadKind::TaggedValue => {
                    let mut item = TaggedValue::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.tagged_values, item);
                    Ok(())
                }
                ReadKind::MultipleDescriptor => {
                    let mut item = Descriptor::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.multiple_descriptors, item);
                    Ok(())
                }
                ReadKind::Descriptor => {
                    let mut item = Descriptor::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.descriptors, item);
                    Ok(())
                }
                ReadKind::AudioChannelLabelSubDescriptor => {
                    let mut item = McaSubDescriptor::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(
                        &mut self.groups.audio_channel_label_sub_descriptors,
                        item,
                    );
                    Ok(())
                }
                ReadKind::SoundfieldGroupLabelSubDescriptor => {
                    let mut item = McaSubDescriptor::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(
                        &mut self.groups.soundfield_group_label_sub_descriptors,
                        item,
                    );
                    Ok(())
                }
                ReadKind::GroupOfSoundfieldGroupsLabelSubDescriptor => {
                    let mut item = McaSubDescriptor::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(
                        &mut self.groups.group_of_soundfield_groups_label_sub_descriptors,
                        item,
                    );
                    Ok(())
                }
                ReadKind::Ffv1SubDescriptor => {
                    let mut item = Ffv1SubDescriptor::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.ffv1_sub_descriptors, item);
                    Ok(())
                }
                ReadKind::Track => {
                    let mut item = Track::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.tracks, item);
                    Ok(())
                }
                ReadKind::TimecodeComponent => {
                    let mut item = TimecodeComponent::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.timecode_components, item);
                    Ok(())
                }
                ReadKind::PulldownComponent => {
                    let mut item = PulldownComponent::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.pulldown_components, item);
                    Ok(())
                }
                ReadKind::CryptoContext => {
                    let mut item = CryptoContext::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.crypto_contexts, item);
                    Ok(())
                }
                ReadKind::IndexTableSegment => {
                    let mut item = IndexTableSegment::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    // Index tables are special: no UID dedup.
                    self.groups.index_table_segments.push(item);
                    Ok(())
                }
                ReadKind::EssenceContainerData => {
                    let mut item = EssenceContainerData::default();
                    self.mxf_metadataset_init(&mut item.meta);
                    self.read_tags_loop(io, klv_end, &mut item)?;
                    Self::add_metadata_set(&mut self.groups.essence_container_data, item);
                    Ok(())
                }
                ReadKind::PrimerPack | ReadKind::PartitionPack => Ok(()),
            }
        } else {
            let next = avio_tell(io) + klv.length as i64;
            let res = match read {
                ReadKind::PrimerPack => self.mxf_read_primer_pack(io),
                ReadKind::PartitionPack => self.mxf_read_partition_pack(io, klv),
                _ => Ok(()),
            };
            if avio_tell(io) > next {
                return Err(AVERROR_INVALIDDATA);
            }
            let _ = avio_seek(io, next, SEEK_SET);
            res
        }
    }

    // -- metadata readers --------------------------------------------------

    /// `mxf_read_primer_pack`.
    fn mxf_read_primer_pack(&mut self, io: &mut dyn AvioRead) -> Result<(), i32> {
        let item_num = avio_rb32(io) as i32;
        let item_len = avio_rb32(io) as i32;
        if item_len != 18 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if !(0..=65536).contains(&item_num) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.local_tags.clear();
        self.local_tags_count = 0;
        self.local_tags
            .resize(item_num as usize * item_len as usize, 0);
        self.local_tags_count = item_num as usize;
        avio_read(io, &mut self.local_tags)?;
        Ok(())
    }

    /// `mxf_read_partition_pack`.
    fn mxf_read_partition_pack(
        &mut self,
        io: &mut dyn AvioRead,
        klv: &KlvPacket,
    ) -> Result<(), i32> {
        if self.partitions.len() >= i32::MAX as usize / 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if klv.offset < self.run_in {
            return Err(AVERROR_INVALIDDATA);
        }

        if self.parsing_backward {
            self.partitions
                .insert(self.last_forward_partition, MxfPartition::default());
            self.current_partition = Some(self.last_forward_partition);
        } else {
            self.last_forward_partition += 1;
            self.partitions.push(MxfPartition::default());
            self.current_partition = Some(self.partitions.len() - 1);
        }
        let pidx = self.current_partition.unwrap();
        self.partitions[pidx] = MxfPartition::default();
        let pack_length = (avio_tell(io) - klv.offset + klv.length as i64) as i32;
        let pack_ofs = klv.offset;

        // The key was copied into klv.key; uid[13] is the partition kind.
        let uid = klv.key;
        let type_ = match uid[13] {
            2 => PartitionType::Header,
            3 => PartitionType::BodyPartition,
            4 => PartitionType::Footer,
            _ => return Err(AVERROR_INVALIDDATA),
        };
        // consider both footers to be closed (there is only Footer and CompleteFooter)
        let closed = type_ == PartitionType::Footer || (uid[14] & 1) == 0;
        let complete = uid[14] > 2;
        avio_skip(io, 4);
        let kag_size = avio_rb32(io) as i32;
        let this_partition = avio_rb64(io);
        if this_partition != (klv.offset - self.run_in) as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut previous_partition = avio_rb64(io);
        let footer_partition = avio_rb64(io);
        let header_byte_count = avio_rb64(io) as i64;
        let index_byte_count = avio_rb64(io) as i64;
        let index_sid = avio_rb32(io) as i32;
        let body_offset = avio_rb64(io) as i64;
        let body_sid = avio_rb32(io) as i32;
        if body_offset < 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut op = [0u8; 16];
        ffio_read_size(io, &mut op)?;
        let nb_essence_containers = avio_rb32(io);

        if type_ == PartitionType::Header {
            let str = format!(
                "{:08x}.{:08x}.{:08x}.{:08x}",
                u32::from_be_bytes(op[0..4].try_into().unwrap()),
                u32::from_be_bytes(op[4..8].try_into().unwrap()),
                u32::from_be_bytes(op[8..12].try_into().unwrap()),
                u32::from_be_bytes(op[12..16].try_into().unwrap())
            );
            dict_set(&mut self.metadata, "operational_pattern_ul", &str);
        }

        if this_partition != 0 && previous_partition == this_partition {
            // override with the actual previous partition offset
            if !self.parsing_backward && self.last_forward_partition > 1 {
                let prev = &self.partitions[self.last_forward_partition - 2];
                previous_partition = (prev.pack_ofs - self.run_in) as u64;
            }
            // if no previous body partition is found, point to the header
            if previous_partition == this_partition {
                previous_partition = 0;
            }
        }

        // some files don't have FooterPartition set in every partition
        if footer_partition != 0 {
            if self.footer_partition != 0 && self.footer_partition != footer_partition {
                // inconsistent FooterPartition: keep the first value
            } else {
                self.footer_partition = footer_partition;
            }
        }

        // sanity check PreviousPartition if set
        if previous_partition != 0
            && (self.run_in as u64).wrapping_add(previous_partition) >= klv.offset as u64
        {
            return Err(AVERROR_INVALIDDATA);
        }

        self.op = match (op[12], op[13]) {
            (1, 1) => MxfOp::Op1a,
            (1, 2) => MxfOp::Op1b,
            (1, 3) => MxfOp::Op1c,
            (2, 1) => MxfOp::Op2a,
            (2, 2) => MxfOp::Op2b,
            (2, 3) => MxfOp::Op2c,
            (3, 1) => MxfOp::Op3a,
            (3, 2) => MxfOp::Op3b,
            (3, 3) => MxfOp::Op3c,
            (64, 1) => MxfOp::SonyOpt,
            (0x10, _) => {
                // SMPTE 390m: "There shall be exactly one essence container"
                if nb_essence_containers != 1 {
                    if nb_essence_containers != 0 {
                        MxfOp::Op1a
                    } else {
                        MxfOp::OpAtom
                    }
                } else {
                    MxfOp::OpAtom
                }
            }
            _ => MxfOp::Op1a, // unknown operational pattern: guess OP1a
        };

        let mut kag_size = kag_size;
        if kag_size <= 0 || kag_size > (1 << 20) {
            kag_size = if self.op == MxfOp::SonyOpt { 512 } else { 1 };
        }

        let partition = &mut self.partitions[pidx];
        partition.pack_length = pack_length;
        partition.pack_ofs = pack_ofs;
        partition.r#type = type_;
        partition.closed = closed;
        partition.complete = complete;
        partition.kag_size = kag_size;
        partition.previous_partition = previous_partition;
        partition.header_byte_count = header_byte_count;
        partition.index_byte_count = index_byte_count;
        partition.index_sid = index_sid;
        partition.body_offset = body_offset;
        partition.body_sid = body_sid;
        Ok(())
    }

    /// `mxf_read_cryptographic_context`.
    fn mxf_read_cryptographic_context(
        context: &mut CryptoContext,
        io: &mut dyn AvioRead,
        size: i32,
        uid: &Uid,
    ) -> Result<(), i32> {
        if size != 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        if is_klv_key(uid, &MXF_CRYPTO_SOURCE_CONTAINER_UL) {
            read_uid(io, &mut context.source_container_ul);
        }
        Ok(())
    }

    /// `mxf_read_strong_ref_array`.
    fn mxf_read_strong_ref_array(io: &mut dyn AvioRead) -> Result<Vec<Uid>, i32> {
        let c = avio_rb32(io);
        // avio_read() used int
        if c > i32::MAX as u32 / 16 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let count = c as usize;
        avio_skip(io, 4); // useless size of objects, always 16 according to specs
        // Rust cannot recover from an allocator abort, so a failed
        // reservation maps to AVERROR(ENOMEM) like av_malloc_array.
        let mut refs = Vec::new();
        refs.try_reserve_exact(count).map_err(|_| -12)?;
        let mut buf = [0u8; 16];
        for _ in 0..count {
            let n = avio_read(io, &mut buf).unwrap_or(0);
            if n != 16 {
                return Err(AVERROR_INVALIDDATA);
            }
            refs.push(buf);
        }
        Ok(refs)
    }

    /// `mxf_read_content_storage`.
    fn mxf_read_content_storage(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
    ) -> Result<(), i32> {
        match tag {
            0x1901 => {
                self.packages_refs = Self::mxf_read_strong_ref_array(io)?;
                Ok(())
            }
            0x1902 => {
                self.essence_container_data_refs =
                    Self::mxf_read_strong_ref_array(io)?;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// `mxf_read_preface_metadata`.
    fn mxf_read_preface_metadata(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        size: i32,
        uid: &Uid,
    ) -> Result<(), i32> {
        // mxf_avid_project_name is a non-standard 16-byte key matched in full.
        const AVID_PROJECT_NAME: Uid = [
            0xa5, 0xfb, 0x7b, 0x25, 0xf6, 0x15, 0x94, 0xb9, 0x62, 0xfc, 0x37, 0x17, 0x49, 0x2d,
            0x42, 0xbf,
        ];
        if tag >= 0x8000 && *uid == AVID_PROJECT_NAME {
            let s = read_utf16be_string(io, size);
            dict_set(&mut self.metadata, "project_name", &s);
        }
        Ok(())
    }

    /// `mxf_read_identification_metadata`.
    fn mxf_read_identification_metadata(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        size: i32,
    ) -> Result<(), i32> {
        match tag {
            0x3C01 => {
                let s = read_utf16be_string(io, size);
                dict_set(&mut self.metadata, "company_name", &s);
            }
            0x3C02 => {
                let s = read_utf16be_string(io, size);
                dict_set(&mut self.metadata, "product_name", &s);
            }
            0x3C03 => {
                let s = self.read_version(io);
                dict_set(&mut self.metadata, "product_version_num", &s);
            }
            0x3C04 => {
                let s = read_utf16be_string(io, size);
                dict_set(&mut self.metadata, "product_version", &s);
            }
            0x3C05 => {
                let mut v = [0u8; 16];
                read_uid(io, &mut v);
                // Upstream unparses its zero-initialized local `uid`, not `v`.
                let s = av_uuid_unparse(&[0u8; 16]);
                dict_set(&mut self.metadata, "product_uid", &s);
            }
            0x3C06 => {
                let ts = avio_rb64(io);
                if ts != 0 {
                    let v = mxf_timestamp_to_int64(ts);
                    dict_set(&mut self.metadata, "modification_date", &format_timestamp(v));
                }
            }
            0x3C07 => {
                let s = self.read_version(io);
                dict_set(&mut self.metadata, "toolkit_version_num", &s);
            }
            0x3C08 => {
                let s = read_utf16be_string(io, size);
                dict_set(&mut self.metadata, "application_platform", &s);
            }
            0x3C09 => {
                let mut v = [0u8; 16];
                read_uid(io, &mut v);
                let s = av_uuid_unparse(&[0u8; 16]);
                dict_set(&mut self.metadata, "generation_uid", &s);
            }
            0x3C0A => {
                let mut v = [0u8; 16];
                read_uid(io, &mut v);
                let s = av_uuid_unparse(&[0u8; 16]);
                dict_set(&mut self.metadata, "uid", &s);
            }
            _ => {}
        }
        Ok(())
    }

    fn read_version(&self, io: &mut dyn AvioRead) -> String {
        let major = avio_rb16(io);
        let minor = avio_rb16(io);
        let tertiary = avio_rb16(io);
        let patch = avio_rb16(io);
        let release = avio_rb16(io);
        format!("{major}.{minor}.{tertiary}.{patch}.{release}")
    }
}

// ---------------------------------------------------------------------------
// Tag parsers for metadata-set items
// ---------------------------------------------------------------------------

impl Package {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x4403 => self.tracks_refs = MxfDemuxer::mxf_read_strong_ref_array(io)?,
            0x4401 => {
                read_uid(io, &mut self.package_ul);
                read_uid(io, &mut self.package_uid);
            }
            0x4701 => read_uid(io, &mut self.descriptor_ref),
            0x4402 => self.name = Some(read_utf16be_string(io, _size)),
            0x4406 => self.comment_refs = MxfDemuxer::mxf_read_strong_ref_array(io)?,
            _ => {}
        }
        Ok(())
    }
}

impl StructuralComponent {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x0202 => self.duration = avio_rb64(io) as i64,
            0x1201 => self.start_position = avio_rb64(io) as i64,
            0x1101 => {
                // UMID, only get last 16 bytes
                read_uid(io, &mut self.source_package_ul);
                read_uid(io, &mut self.source_package_uid);
            }
            0x1102 => self.source_track_id = avio_rb32(io) as i32,
            _ => {}
        }
        Ok(())
    }
}

impl TimecodeComponent {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x1501 => self.start_frame = avio_rb64(io) as i64,
            0x1502 => self.rate = AVRational::new(i32::from(avio_rb16(io)), 1),
            0x1503 => self.drop_frame = i32::from(avio_r8(io)),
            _ => {}
        }
        Ok(())
    }
}

impl PulldownComponent {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        if tag == 0x0d01 {
            read_uid(io, &mut self.input_segment_ref);
        }
        Ok(())
    }
}

impl Track {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x4801 => self.track_id = avio_rb32(io) as i32,
            0x4804 => {
                let _ = avio_read(io, &mut self.track_number);
            }
            0x4802 => self.name = Some(read_utf16be_string(io, size)),
            0x4b01 => {
                self.edit_rate.num = avio_rb32(io) as i32;
                self.edit_rate.den = avio_rb32(io) as i32;
            }
            0x4b02 => self.origin = avio_rb64(io) as i64,
            0x4803 => read_uid(io, &mut self.sequence_ref),
            _ => {}
        }
        Ok(())
    }
}

impl Sequence {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x0202 => self.duration = avio_rb64(io) as i64,
            0x0201 => read_uid(io, &mut self.data_definition_ul),
            0x1001 => {
                self.structural_components_refs =
                    MxfDemuxer::mxf_read_strong_ref_array(io)?;
            }
            _ => {}
        }
        Ok(())
    }
}

impl EssenceGroup {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x0202 => self.duration = avio_rb64(io) as i64,
            0x0501 => {
                self.structural_components_refs =
                    MxfDemuxer::mxf_read_strong_ref_array(io)?;
            }
            _ => {}
        }
        Ok(())
    }
}

impl EssenceContainerData {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x2701 => {
                read_uid(io, &mut self.package_ul);
                read_uid(io, &mut self.package_uid);
            }
            0x3f06 => self.index_sid = avio_rb32(io) as i32,
            0x3f07 => self.body_sid = avio_rb32(io) as i32,
            _ => {}
        }
        Ok(())
    }
}

impl IndexTableSegment {
    /// `mxf_read_index_entry_array`.
    fn read_index_entry_array(
        &mut self,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        if self.entries_parsed {
            return Err(AVERROR_INVALIDDATA);
        }
        let nb_index_entries = avio_rb32(io);
        if nb_index_entries > i32::MAX as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.nb_index_entries = nb_index_entries as i32;
        let length = avio_rb32(io);
        if self.nb_index_entries != 0 && length < 11 {
            return Err(AVERROR_INVALIDDATA);
        }
        // Rust-safety guard (the C code would fail on the short read later):
        // each entry needs at least 11 bytes from the current position.
        let remaining = avio_size(io) - avio_tell(io);
        if remaining >= 0 && i64::from(nb_index_entries) * 11 > remaining {
            return Err(AVERROR_INVALIDDATA);
        }
        self.temporal_offset_entries = vec![0; nb_index_entries as usize];
        self.flag_entries = vec![0; nb_index_entries as usize];
        self.stream_offset_entries = vec![0; nb_index_entries as usize];
        self.entries_parsed = true;
        for i in 0..nb_index_entries as usize {
            if avio_feof(io) {
                return Err(AVERROR_INVALIDDATA);
            }
            self.temporal_offset_entries[i] = avio_r8(io) as i8;
            avio_r8(io); // KeyFrameOffset
            self.flag_entries[i] = i32::from(avio_r8(io));
            self.stream_offset_entries[i] = avio_rb64(io);
            avio_skip(io, i64::from(length) - 11);
        }
        Ok(())
    }

    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x3F05 => self.edit_unit_byte_count = avio_rb32(io),
            0x3F06 => self.index_sid = avio_rb32(io) as i32,
            0x3F07 => self.body_sid = avio_rb32(io) as i32,
            0x3F0A => return self.read_index_entry_array(io),
            0x3F0B => {
                self.index_edit_rate.num = avio_rb32(io) as i32;
                self.index_edit_rate.den = avio_rb32(io) as i32;
                if self.index_edit_rate.num <= 0 || self.index_edit_rate.den <= 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            0x3F0C => self.index_start_position = avio_rb64(io),
            0x3F0D => self.index_duration = avio_rb64(io),
            _ => {}
        }
        Ok(())
    }
}

impl McaSubDescriptor {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        _tag: i32,
        size: i32,
        uid: &Uid,
    ) -> Result<(), i32> {
        if is_klv_key(uid, &MXF_MCA_LABEL_DICTIONARY_ID) {
            read_uid(io, &mut self.mca_label_dictionary_id);
        }
        if is_klv_key(uid, &MXF_MCA_LINK_ID) {
            read_uid(io, &mut self.mca_link_id);
        }
        if is_klv_key(uid, &MXF_SOUNDFIELD_GROUP_LINK_ID) {
            read_uid(io, &mut self.soundfield_group_link_id);
        }
        if is_klv_key(uid, &MXF_GROUP_OF_SOUNDFIELD_GROUPS_LINK_ID) {
            self.group_of_soundfield_groups_link_id_refs =
                MxfDemuxer::mxf_read_strong_ref_array(io)?;
        }
        if is_klv_key(uid, &MXF_MCA_CHANNEL_ID) {
            self.mca_channel_id = avio_rb32(io) as i32;
        }
        if is_klv_key(uid, &MXF_MCA_RFC5646_SPOKEN_LANGUAGE) {
            self.language = Some(read_us_ascii_string(io, size));
        }
        Ok(())
    }
}

impl Ffv1SubDescriptor {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        _tag: i32,
        size: i32,
        uid: &Uid,
    ) -> Result<(), i32> {
        if is_klv_key(uid, &MXF_FFV1_EXTRADATA) && size <= i32::MAX - 64 {
            self.extradata = vec![0u8; size as usize];
            let _ = avio_read(io, &mut self.extradata);
        }
        Ok(())
    }
}

impl TaggedValue {
    /// `mxf_read_indirect_value`.
    fn read_indirect_value(
        &mut self,
        io: &mut dyn AvioRead,
        size: i32,
    ) -> Result<(), i32> {
        if size <= 17 {
            return Ok(());
        }
        let mut key = [0u8; 17];
        ffio_read_size(io, &mut key)?;
        if key == MXF_INDIRECT_VALUE_UTF16LE {
            self.value = Some(read_utf16le_string(io, size - 17));
        } else if key == MXF_INDIRECT_VALUE_UTF16BE {
            self.value = Some(read_utf16be_string(io, size - 17));
        }
        Ok(())
    }

    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        size: i32,
        _uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x5001 => self.name = Some(read_utf16be_string(io, size)),
            0x5003 => self.read_indirect_value(io, size)?,
            _ => {}
        }
        Ok(())
    }
}

impl CryptoContext {
    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        _tag: i32,
        size: i32,
        uid: &Uid,
    ) -> Result<(), i32> {
        MxfDemuxer::mxf_read_cryptographic_context(self, io, size, uid)
    }
}

// ---------------------------------------------------------------------------
// Descriptor parsing
// ---------------------------------------------------------------------------

impl Descriptor {
    /// `mxf_read_pixel_layout`.
    fn read_pixel_layout(io: &mut dyn AvioRead, descriptor: &mut Descriptor) {
        let mut layout = [0u8; 16];
        let mut ofs = 0usize;
        loop {
            let code = avio_r8(io);
            let value = avio_r8(io);
            if ofs <= 14 {
                layout[ofs] = code;
                ofs += 1;
                layout[ofs] = value;
                ofs += 1;
            } else {
                break; // don't read byte by byte on sneaky files
            }
            if code == 0 {
                break; // SMPTE 377M E.2.46
            }
        }
        descriptor.pix_fmt = ff_mxf_decode_pixel_layout(&layout);
    }

    fn parse_tag(
        &mut self,
        io: &mut dyn AvioRead,
        tag: i32,
        _size: i32,
        uid: &Uid,
    ) -> Result<(), i32> {
        match tag {
            0x3F01 => self.file_descriptors_refs = MxfDemuxer::mxf_read_strong_ref_array(io)?,
            0x3002 => self.duration = avio_rb64(io) as i64, // ContainerDuration
            0x3004 => read_uid(io, &mut self.essence_container_ul),
            0x3005 => read_uid(io, &mut self.codec_ul),
            0x3006 => self.linked_track_id = avio_rb32(io) as i32,
            0x3201 => read_uid(io, &mut self.essence_codec_ul), // PictureEssenceCoding
            0x3203 => self.width = avio_rb32(io) as i32,
            0x3202 => self.height = avio_rb32(io) as i32,
            0x320C => self.frame_layout = i32::from(avio_r8(io)),
            0x320D => {
                let entry_count = avio_rb32(io);
                let entry_size = avio_rb32(io);
                if entry_size == 4 {
                    self.video_line_map[0] = if entry_count > 0 {
                        avio_rb32(io) as i32
                    } else {
                        0
                    };
                    self.video_line_map[1] = if entry_count > 1 {
                        avio_rb32(io) as i32
                    } else {
                        0
                    };
                }
            }
            0x320E => {
                self.aspect_ratio.num = avio_rb32(io) as i32;
                self.aspect_ratio.den = avio_rb32(io) as i32;
            }
            0x3210 => read_uid(io, &mut self.color_trc_ul),
            0x3212 => self.field_dominance = i32::from(avio_r8(io)),
            0x3219 => read_uid(io, &mut self.color_primaries_ul),
            0x321A => read_uid(io, &mut self.color_space_ul),
            0x3301 => self.component_depth = avio_rb32(io),
            0x3302 => self.horiz_subsampling = avio_rb32(io),
            0x3304 => self.black_ref_level = avio_rb32(io),
            0x3305 => self.white_ref_level = avio_rb32(io),
            0x3306 => self.color_range = avio_rb32(io),
            0x3308 => self.vert_subsampling = avio_rb32(io),
            0x3D03 => {
                self.sample_rate.num = avio_rb32(io) as i32;
                self.sample_rate.den = avio_rb32(io) as i32;
            }
            0x3D06 => read_uid(io, &mut self.essence_codec_ul), // SoundEssenceCompression
            0x3D07 => self.channels = avio_rb32(io) as i32,
            0x3D01 => self.bits_per_sample = avio_rb32(io) as i32,
            0x3401 => Self::read_pixel_layout(io, self),
            _ => {
                if *uid == MXF_SONY_MPEG4_EXTRADATA {
                    self.extradata = vec![0u8; _size as usize];
                    let _ = avio_read(io, &mut self.extradata);
                }
                if *uid == MXF_JP2K_RSIZ {
                    let rsiz = i32::from(avio_rb16(io));
                    // AV_PROFILE_JPEG2000_DCINEMA_2K / _4K
                    if rsiz == 3 || rsiz == 4 {
                        self.pix_fmt = 99; // AV_PIX_FMT_XYZ12 (native LE alias)
                    }
                }
                if *uid == MXF_SUB_DESCRIPTOR {
                    self.sub_descriptors_refs =
                        MxfDemuxer::mxf_read_strong_ref_array(io)?;
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Timestamps / UMID helpers
// ---------------------------------------------------------------------------

/// `mxf_timestamp_to_int64`.
fn mxf_timestamp_to_int64(timestamp: u64) -> i64 {
    let tm_year = ((timestamp >> 48) & 0xFFFF) as i32 - 1900;
    let mut tm_mon = ((timestamp >> 40) & 0xFF) as i32 - 1;
    let mut tm_mday = ((timestamp >> 32) & 0xFF) as i32;
    let mut tm_hour = ((timestamp >> 24) & 0xFF) as i32;
    let mut tm_min = ((timestamp >> 16) & 0xFF) as i32;
    let mut tm_sec = ((timestamp >> 8) & 0xFF) as i32;
    let mut msecs = ((timestamp & 0xFF) as i32) * 4;

    // Clip values for legacy reasons.
    tm_mon = av_clip(tm_mon, 0, 11);
    tm_mday = av_clip(tm_mday, 1, 31);
    tm_hour = av_clip(tm_hour, 0, 23);
    tm_min = av_clip(tm_min, 0, 59);
    tm_sec = av_clip(tm_sec, 0, 59);
    msecs = av_clip(msecs, 0, 999);

    let days = av_timegm(tm_year, tm_mon, tm_mday, tm_hour, tm_min, tm_sec);
    days * 1_000_000 + i64::from(msecs) * 1000
}

/// `mxf_umid_to_str`.
fn mxf_umid_to_str(ul: &Uid, uid: &Uid) -> String {
    let mut s = String::from("0x");
    s.push_str(&ff_data_to_hex(ul, false));
    s.push_str(&ff_data_to_hex(uid, false));
    s
}

/// `mxf_add_timecode_metadata`.
fn mxf_add_timecode_metadata(dict: &mut Vec<(String, String)>, key: &str, tc: &crate::timecode::AVTimecode) {
    dict_set(dict, key, &av_timecode_make_string(tc, 0));
}

// ---------------------------------------------------------------------------
// Header parsing
// ---------------------------------------------------------------------------

impl MxfDemuxer {
    /// `mxf_is_partition_pack_key`.
    fn mxf_is_partition_pack_key(key: &Uid) -> bool {
        key[..13] == MXF_HEADER_PARTITION_PACK_KEY[..13] && (2..=4).contains(&key[13])
    }

    /// `mxf_read_random_index_pack`.
    fn mxf_read_random_index_pack(&mut self, io: &mut dyn AvioRead) {
        let file_size = avio_size(io);

        // S377m says to check the RIP length for "silly" values...
        let mut max_rip_length = ((file_size - self.run_in) / 105) * 12 + 28;
        max_rip_length = max_rip_length.min(INT_MAX);
        let min_rip_length: i64 = 16 + 1 + 24 + 4;

        let _ = avio_seek(io, file_size - 4, SEEK_SET);
        let length = i64::from(avio_rb32(io));
        if length < min_rip_length || length > max_rip_length {
            let _ = avio_seek(io, self.run_in, SEEK_SET);
            return;
        }
        let _ = avio_seek(io, file_size - length, SEEK_SET);
        let Ok(klv) = klv_read_packet(io, self.run_in) else {
            let _ = avio_seek(io, self.run_in, SEEK_SET);
            return;
        };
        if !is_klv_key(&klv.key, &FF_MXF_RANDOM_INDEX_PACK_KEY) {
            let _ = avio_seek(io, self.run_in, SEEK_SET);
            return;
        }
        if klv.next_klv != file_size || klv.length <= 4 || (klv.length - 4) % 12 != 0 {
            let _ = avio_seek(io, self.run_in, SEEK_SET);
            return;
        }

        avio_skip(io, klv.length as i64 - 12);
        self.footer_partition = avio_rb64(io);
        // sanity check
        if (self.run_in as u64).wrapping_add(self.footer_partition) >= file_size as u64 {
            self.footer_partition = 0;
        }
        let _ = avio_seek(io, self.run_in, SEEK_SET);
    }

    /// `mxf_read_header`.
    fn mxf_read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        self.last_forward_tell = i64::MAX;
        if !mxf_read_sync(io, &MXF_HEADER_PARTITION_PACK_KEY) {
            return Err(AVERROR_INVALIDDATA);
        }
        let _ = avio_seek(io, -14, SEEK_CUR);
        let run_in = avio_tell(io);
        if run_in < 0 || run_in > RUN_IN_MAX {
            return Err(AVERROR_INVALIDDATA);
        }
        self.run_in = run_in;

        self.mxf_read_random_index_pack(io);

        let mut essence_offset: i64 = 0;

        while !avio_feof(io) {
            let klv = match klv_read_packet(io, self.run_in) {
                Ok(k) => k,
                Err(_) => {
                    // EOF - seek to previous partition or stop
                    if self.mxf_parse_handle_partition_or_eof(io) <= 0 {
                        break;
                    }
                    continue;
                }
            };
            if is_klv_key(&klv.key, &FF_MXF_RANDOM_INDEX_PACK_KEY) {
                // data after the RandomIndexPack, assuming end of file
                if avio_size(io) > klv.next_klv {
                    // upstream logs a warning
                }
                if self.mxf_parse_handle_partition_or_eof(io) <= 0 {
                    break;
                }
                continue;
            }

            if crate::mxf::mxf_match_uid(&klv.key, &MXF_ENCRYPTED_TRIPLET_KEY)
                || is_klv_key(&klv.key, &MXF_ESSENCE_ELEMENT_KEY)
                || is_klv_key(&klv.key, &MXF_CANOPUS_ESSENCE_ELEMENT_KEY)
                || is_klv_key(&klv.key, &MXF_AVID_ESSENCE_ELEMENT_KEY)
                || is_klv_key(&klv.key, &MXF_SYSTEM_ITEM_KEY_CP)
                || is_klv_key(&klv.key, &MXF_SYSTEM_ITEM_KEY_GC)
            {
                let Some(cp) = self.current_partition else {
                    return Err(AVERROR_INVALIDDATA);
                };
                if self.partitions[cp].first_essence_klv.is_none() {
                    self.partitions[cp].first_essence_klv = Some(klv);
                }
                if essence_offset == 0 {
                    essence_offset = klv.offset;
                }
                // seek to footer, previous partition or stop
                if self.mxf_parse_handle_essence(io) <= 0 {
                    break;
                }
                continue;
            } else if Self::mxf_is_partition_pack_key(&klv.key)
                && self.current_partition.is_some()
            {
                // next partition pack - keep going, seek to previous partition or stop
                if self.mxf_parse_handle_partition_or_eof(io) <= 0 {
                    break;
                } else if self.parsing_backward {
                    continue;
                }
                // still parsing forward: proceed to parsing this partition pack
            }

            let mut matched = false;
            for metadata in METADATA_READ_TABLE {
                if klv.key == metadata.key {
                    matched = true;
                    if let Some(read) = metadata.read {
                        self.mxf_parse_klv(io, &klv, read)?;
                    } else {
                        avio_skip(io, klv.length as i64);
                    }
                    break;
                }
            }
            if !matched {
                // Dark key
                avio_skip(io, klv.length as i64);
            }
        }
        if essence_offset == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _ = avio_seek(io, essence_offset, SEEK_SET);

        self.mxf_parse_structural_metadata(ctx)?;

        for i in 0..ctx.streams.len() {
            // upstream ignores the return value here
            let _ = self.mxf_handle_missing_index_segment(ctx, i);
        }
        self.mxf_compute_index_tables()?;

        // OPAtom without an index is only an error with AV_EF_EXPLODE
        // (default error_recognition does not include it).

        self.mxf_compute_essence_containers();
        for i in 0..ctx.streams.len() {
            self.mxf_compute_edit_units_per_packet(ctx, i);
        }
        Ok(())
    }

    /// `mxf_seek_to_previous_partition`.
    fn mxf_seek_to_previous_partition(&mut self, io: &mut dyn AvioRead) -> i32 {
        let Some(cp) = self.current_partition else {
            return 0;
        };
        if (self.run_in as u64).wrapping_add(self.partitions[cp].previous_partition)
            <= self.last_forward_tell as u64
        {
            return 0; // we've parsed all partitions
        }
        let current_partition_ofs = self.partitions[cp].pack_ofs;
        let target = (self.run_in as u64).wrapping_add(self.partitions[cp].previous_partition);
        let _ = avio_seek(io, target as i64, SEEK_SET);
        self.current_partition = None;

        let klv = match klv_read_packet(io, self.run_in) {
            Ok(k) => k,
            Err(_) => return -1, // failed to read PartitionPack KLV
        };
        if !Self::mxf_is_partition_pack_key(&klv.key) {
            return AVERROR_INVALIDDATA;
        }
        if klv.offset >= current_partition_ofs {
            return AVERROR_INVALIDDATA;
        }
        match self.mxf_parse_klv(io, &klv, ReadKind::PartitionPack) {
            Ok(()) => 1,
            Err(e) => e,
        }
    }

    /// `mxf_parse_handle_essence`.
    fn mxf_parse_handle_essence(&mut self, io: &mut dyn AvioRead) -> i32 {
        if self.parsing_backward {
            return self.mxf_seek_to_previous_partition(io);
        }
        if self.footer_partition == 0 {
            return 0;
        }
        self.last_forward_tell = avio_tell(io);
        // (the file is always seekable in this port)
        let target = (self.run_in as u64).wrapping_add(self.footer_partition) as i64;
        if avio_seek(io, target, SEEK_SET).is_err() {
            return -1;
        }
        self.current_partition = None;
        self.parsing_backward = true;
        1
    }

    /// `mxf_parse_handle_partition_or_eof`.
    fn mxf_parse_handle_partition_or_eof(&mut self, io: &mut dyn AvioRead) -> i32 {
        if self.parsing_backward {
            self.mxf_seek_to_previous_partition(io)
        } else {
            1
        }
    }
}

// ---------------------------------------------------------------------------
// Wrapping
// ---------------------------------------------------------------------------

/// `mxf_get_wrapping_kind`.
fn mxf_get_wrapping_kind(essence_container_ul: &Uid) -> WrappingScheme {
    let mut codec_ul = mxf_get_codec_ul(PICTURE_ESSENCE_CONTAINER_ULS, essence_container_ul);
    if codec_ul.uid[0] == 0 {
        codec_ul = mxf_get_codec_ul(SOUND_ESSENCE_CONTAINER_ULS, essence_container_ul);
    }
    if codec_ul.uid[0] == 0 {
        codec_ul = mxf_get_codec_ul(DATA_ESSENCE_CONTAINER_ULS, essence_container_ul);
    }
    if codec_ul.uid[0] == 0 || codec_ul.wrapping_indicator_pos == 0 {
        return WrappingScheme::Unknown;
    }

    let mut val = i32::from(essence_container_ul[codec_ul.wrapping_indicator_pos as usize]);
    match codec_ul.wrapping_indicator_type {
        WrappingIndicatorType::Normal => {}
        WrappingIndicatorType::RawV => val %= 4,
        WrappingIndicatorType::RawA => {
            if val == 0x03 || val == 0x04 {
                val -= 0x02;
            }
        }
        WrappingIndicatorType::D10D11 => {
            if val == 0x02 {
                val = 0x01;
            }
        }
        WrappingIndicatorType::J2K => {
            if val != 0x02 {
                val = 0x01;
            }
        }
    }
    if val == 0x01 {
        WrappingScheme::Frame
    } else if val == 0x02 {
        WrappingScheme::Clip
    } else {
        WrappingScheme::Unknown
    }
}

// ---------------------------------------------------------------------------
// Index tables
// ---------------------------------------------------------------------------

impl MxfDemuxer {
    /// `mxf_get_sorted_table_segments`: sort by
    /// {BodySID, IndexSID, IndexStartPosition}, removing duplicates.
    fn mxf_get_sorted_table_segments(&self) -> Result<Vec<usize>, i32> {
        let mg = &self.groups.index_table_segments;
        if mg.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut unsorted: Vec<usize> = Vec::new();
        for (i, s) in mg.iter().enumerate() {
            if s.edit_unit_byte_count != 0 || s.nb_index_entries != 0 {
                unsorted.push(i);
            }
        }
        if unsorted.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut sorted: Vec<usize> = Vec::new();
        let mut last_body_sid: i32 = -1;
        let mut last_index_sid: i32 = -1;
        let mut last_index_start: i64 = -1;

        for i in 0..unsorted.len() {
            let mut best: i32 = -1;
            let mut best_body_sid: i32 = -1;
            let mut best_index_sid: i32 = -1;
            let mut best_index_start: i64 = -1;
            let mut best_index_duration: u64 = 0;

            for &j in &unsorted {
                let s = &mg[j];
                let start = s.index_start_position as i64;
                if (i == 0
                    || s.body_sid > last_body_sid
                    || (s.body_sid == last_body_sid && s.index_sid > last_index_sid)
                    || (s.body_sid == last_body_sid
                        && s.index_sid == last_index_sid
                        && start > last_index_start))
                    && (best == -1
                        || s.body_sid < best_body_sid
                        || (s.body_sid == best_body_sid && s.index_sid < best_index_sid)
                        || (s.body_sid == best_body_sid
                            && s.index_sid == best_index_sid
                            && start < best_index_start)
                        || (s.body_sid == best_body_sid
                            && s.index_sid == best_index_sid
                            && start == best_index_start
                            && s.index_duration > best_index_duration))
                {
                    best = j as i32;
                    best_body_sid = s.body_sid;
                    best_index_sid = s.index_sid;
                    best_index_start = start;
                    best_index_duration = s.index_duration;
                }
            }
            if best == -1 {
                break;
            }
            sorted.push(best as usize);
            last_body_sid = best_body_sid;
            last_index_sid = best_index_sid;
            last_index_start = best_index_start;
        }
        Ok(sorted)
    }

    /// `mxf_absolute_bodysid_offset`: map an essence-container offset to an
    /// absolute file offset. Returns `(offset_out, partition_index)`.
    fn mxf_absolute_bodysid_offset(
        &self,
        body_sid: i32,
        offset: i64,
    ) -> Result<(i64, usize), i32> {
        if offset < 0 {
            return Err(-22); // AVERROR(EINVAL)
        }
        let mut a: i32 = -1;
        let mut b: i32 = self.partitions.len() as i32;
        while b - a > 1 {
            let m0 = (a + b) >> 1;
            let mut m = m0;
            while m < b && self.partitions[m as usize].body_sid != body_sid {
                m += 1;
            }
            if m < b && self.partitions[m as usize].body_offset <= offset {
                a = m;
            } else {
                b = m0;
            }
        }
        let last_p = if a >= 0 {
            Some(&self.partitions[a as usize])
        } else {
            None
        };
        if let Some(p) = last_p {
            if p.essence_length == 0 || p.essence_length > offset - p.body_offset {
                return Ok((p.essence_offset + (offset - p.body_offset), a as usize));
            }
        }
        Err(AVERROR_INVALIDDATA)
    }

    /// `mxf_essence_container_end`: end of the essence container for a
    /// BodySID, or 0 when unknown.
    fn mxf_essence_container_end(&self, body_sid: i32) -> i64 {
        for p in self.partitions.iter().rev() {
            if p.body_sid != body_sid {
                continue;
            }
            if p.essence_length == 0 {
                return 0;
            }
            return p.essence_offset + p.essence_length;
        }
        0
    }

    /// `mxf_edit_unit_absolute_offset`: EditUnit -> absolute offset.
    fn mxf_edit_unit_absolute_offset(
        &self,
        table: usize,
        mut edit_unit: i64,
        edit_rate: AVRational,
        nag: bool,
    ) -> Result<(i64, i64, usize), i32> {
        let it = &self.index_tables[table];
        if it.nb_segments == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let first = &self.groups.index_table_segments[it.segments[0]];
        let last = &self.groups.index_table_segments[it.segments[it.segments.len() - 1]];

        edit_unit = av_rescale_q(edit_unit, first.index_edit_rate, edit_rate);

        // clamp to the actual range of the index
        let index_end = av_sat_add64(last.index_start_position as i64, last.index_duration as i64);
        // C mixes int64 and uint64 here; reproduce the unsigned clamp.
        let clamped = (edit_unit.min(index_end) as u64).max(first.index_start_position);
        edit_unit = clamped as i64;
        if edit_unit < 0 {
            return Err(AVERROR_PATCHWELCOME);
        }

        // guess which table segment this edit unit is in
        let index_duration = av_sat_sub64(index_end, first.index_start_position as i64);
        let mut i: i32 = 0;
        let mut dir: i32 = 0;
        if index_duration > 0 && edit_unit <= i64::MAX / i64::from(it.nb_segments) {
            let i64v = i64::from(it.nb_segments) * edit_unit / index_duration;
            i = 0.max((i64::from(it.nb_segments - 1)).min(i64v)) as i32;
        }

        while i >= 0 && i < it.nb_segments {
            let s = &self.groups.index_table_segments[it.segments[i as usize]];
            if (s.index_start_position as i64) <= edit_unit
                && edit_unit < (s.index_start_position as i64).wrapping_add(s.index_duration as i64)
            {
                let mut index = edit_unit - s.index_start_position as i64;
                let offset_temp: i64;
                if s.edit_unit_byte_count != 0 {
                    let eubc = i64::from(s.edit_unit_byte_count);
                    if index > i64::MAX / eubc || eubc * index > i64::MAX - s.offset {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    offset_temp = s.offset + eubc * index;
                } else {
                    if s.nb_index_entries as u64
                        == s.index_duration.wrapping_mul(2).wrapping_add(1)
                    {
                        index *= 2; // Avid index
                    }
                    if index < 0 || index >= i64::from(s.nb_index_entries) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    offset_temp = s.stream_offset_entries[index as usize] as i64;
                }

                let (offset, partition) =
                    self.mxf_absolute_bodysid_offset(it.body_sid, offset_temp)?;
                return Ok((edit_unit, offset, partition));
            } else if dir == 0 {
                if edit_unit < s.index_start_position as i64 {
                    dir = -1;
                } else {
                    dir = 1;
                }
            }
            i += dir;
        }
        if nag {
            // "failed to map EditUnit ... to an offset"
        }
        Err(AVERROR_INVALIDDATA)
    }

    /// `mxf_compute_ptses_fake_index`.
    fn mxf_compute_ptses_fake_index(&mut self, table: usize) -> Result<(), i32> {
        let mut nb_ptses: i32 = 0;
        let nb_segments = self.index_tables[table].segments.len();
        for i in 0..nb_segments {
            let s = &self.groups.index_table_segments[self.index_tables[table].segments[i]];
            if s.nb_index_entries == 0 {
                self.index_tables[table].nb_ptses = 0;
                return Ok(());
            }
            // C computes `INT_MAX - nb_ptses` in int (wrapping on overflow)
            // and compares as u64.
            if s.index_duration > i32::MAX.wrapping_sub(nb_ptses) as u64 {
                self.index_tables[table].nb_ptses = 0;
                return Ok(());
            }
            let n = s.nb_index_entries as u64;
            if n != s.index_duration
                && n != s.index_duration.wrapping_add(1) // Avid index
                && n != s.index_duration.wrapping_mul(2).wrapping_add(1)
            {
                self.index_tables[table].nb_ptses = 0;
                return Ok(());
            }
            nb_ptses = nb_ptses.wrapping_add(s.index_duration as i32);
        }
        if nb_ptses <= 0 {
            return Ok(());
        }
        let n = nb_ptses as usize;
        self.index_tables[table].nb_ptses = nb_ptses;
        let mut ptses = vec![AV_NOPTS_VALUE; n];
        let mut fake_index = vec![AvIndexEntry::default(); n];
        let mut offsets = vec![0i8; n];
        let mut flags = vec![0u8; n];
        let mut max_temporal_offset: i8 = -128;

        let mut x: i32 = 0;
        for i in 0..nb_segments {
            let s = &self.groups.index_table_segments[self.index_tables[table].segments[i]];
            let mut index_delta: i32 = 1;
            let mut nn = s.nb_index_entries;
            if nn as u64 == s.index_duration.wrapping_mul(2).wrapping_add(1) {
                index_delta = 2; // Avid index
            }
            if nn as u64
                == (index_delta as u64)
                    .wrapping_mul(s.index_duration)
                    .wrapping_add(1)
            {
                nn -= 1; // ignore the last entry - it's the essence container size
            }
            let mut j: i32 = 0;
            while j < nn {
                let offset = i32::from(s.temporal_offset_entries[j as usize]) / index_delta;
                let index = x.wrapping_add(offset);
                if x >= nb_ptses {
                    break;
                }
                flags[x as usize] = if s.flag_entries[j as usize] & 0x30 == 0 {
                    AVINDEX_KEYFRAME as u8
                } else {
                    0
                };
                if index < 0 || index >= nb_ptses {
                    // upstream logs and continues
                } else {
                    offsets[x as usize] = offset as i8;
                    ptses[index as usize] = i64::from(x);
                    // C: int8_t = FFMAX(int8_t, int) -> compare in int, then
                    // truncate back to int8_t.
                    max_temporal_offset = i32::from(max_temporal_offset).max(offset) as i8;
                }
                j += index_delta;
                x += 1;
            }
        }

        // calculate the fake index table in display order
        for x in 0..n {
            fake_index[x].timestamp = x as i64;
            let p = ptses[x];
            if p != AV_NOPTS_VALUE && p >= 0 && (p as usize) < n {
                fake_index[p as usize].flags = i32::from(flags[x]);
            }
        }
        self.index_tables[table].ptses = ptses;
        self.index_tables[table].fake_index = fake_index;
        self.index_tables[table].offsets = offsets;
        self.index_tables[table].first_dts = -i64::from(max_temporal_offset);
        Ok(())
    }

    /// `mxf_compute_index_tables`.
    fn mxf_compute_index_tables(&mut self) -> Result<(), i32> {
        let sorted = match self.mxf_get_sorted_table_segments() {
            Ok(s) if !s.is_empty() => s,
            _ => return Ok(()), // broken or empty index
        };

        // sanity check and count unique BodySIDs/IndexSIDs
        self.nb_index_tables = 0;
        for i in 0..sorted.len() {
            if i == 0
                || self.groups.index_table_segments[sorted[i - 1]].index_sid
                    != self.groups.index_table_segments[sorted[i]].index_sid
            {
                self.nb_index_tables += 1;
            } else if self.groups.index_table_segments[sorted[i - 1]].body_sid
                != self.groups.index_table_segments[sorted[i]].body_sid
            {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        self.index_tables = vec![IndexTable::default(); self.nb_index_tables];

        // distribute sorted segments to index tables
        let mut j = 0usize;
        for i in 0..sorted.len() {
            if i != 0
                && self.groups.index_table_segments[sorted[i - 1]].index_sid
                    != self.groups.index_table_segments[sorted[i]].index_sid
            {
                j += 1;
            }
            self.index_tables[j].nb_segments += 1;
        }

        let mut i = 0usize;
        let mut j = 0usize;
        while j < self.nb_index_tables {
            let nb_segments = self.index_tables[j].nb_segments as usize;
            self.index_tables[j].segments = sorted[i..i + nb_segments].to_vec();
            self.index_tables[j].index_sid =
                self.groups.index_table_segments[sorted[i]].index_sid;
            self.index_tables[j].body_sid = self.groups.index_table_segments[sorted[i]].body_sid;

            self.mxf_compute_ptses_fake_index(j)?;

            // find the track belonging to this table's IndexSID (only
            // tracks attached to streams count, as in C)
            let mxf_track = self
                .stream_tracks
                .iter()
                .flatten()
                .copied()
                .find(|&t| self.groups.tracks[t].index_sid == self.index_tables[j].index_sid);

            // fix zero IndexDurations and compute segment offsets
            let mut offset_temp: i64 = 0;
            for k in 0..nb_segments {
                let seg_idx = self.index_tables[j].segments[k];
                if self.groups.index_table_segments[seg_idx].index_edit_rate.num == 0
                    || self.groups.index_table_segments[seg_idx].index_edit_rate.den == 0
                {
                    if let Some(t) = mxf_track {
                        self.groups.index_table_segments[seg_idx].index_edit_rate =
                            self.groups.tracks[t].edit_rate;
                    }
                }
                self.groups.index_table_segments[seg_idx].offset = offset_temp;

                let eubc = i64::from(self.groups.index_table_segments[seg_idx].edit_unit_byte_count);
                let dur = self.groups.index_table_segments[seg_idx].index_duration as i64;
                if eubc != 0
                    && (dur > i64::MAX / eubc || eubc * dur > i64::MAX - offset_temp)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                offset_temp = offset_temp.wrapping_add(eubc.wrapping_mul(dur));

                if dur != 0 {
                    continue;
                }
                let Some(t) = mxf_track else {
                    break;
                };
                self.groups.index_table_segments[seg_idx].index_duration =
                    self.groups.tracks[t].original_duration as u64;
                break;
            }

            i += nb_segments;
            j += 1;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Structural metadata
// ---------------------------------------------------------------------------

/// `mxf_is_st_422`.
fn mxf_is_st_422(essence_container_ul: &Uid) -> bool {
    const ST_422_ESSENCE_CONTAINER_UL: [u8; 14] = [
        0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x07, 0x0d, 0x01, 0x03, 0x01, 0x02, 0x0c,
    ];
    mxf_match_uid(essence_container_ul, &ST_422_ESSENCE_CONTAINER_UL)
}

/// `mxf_is_intra_only`.
fn mxf_is_intra_only(descriptor: &Descriptor) -> bool {
    mxf_get_codec_ul(
        INTRA_ONLY_ESSENCE_CONTAINER_ULS,
        &descriptor.essence_container_ul,
    )
    .id != AV_CODEC_ID_NONE
        || mxf_get_codec_ul(
            INTRA_ONLY_PICTURE_ESSENCE_CODING_ULS,
            &descriptor.essence_codec_ul,
        )
        .id != AV_CODEC_ID_NONE
}

/// `mxf_get_color_range`.
fn mxf_get_color_range(descriptor: &Descriptor) -> i32 {
    const AVCOL_RANGE_UNSPECIFIED: i32 = 0;
    const AVCOL_RANGE_MPEG: i32 = 1;
    const AVCOL_RANGE_JPEG: i32 = 2;
    if descriptor.black_ref_level != 0
        || descriptor.white_ref_level != 0
        || descriptor.color_range != 0
    {
        // CDCI range metadata
        let depth = descriptor.component_depth;
        if depth == 0 {
            return AVCOL_RANGE_UNSPECIFIED;
        }
        if descriptor.black_ref_level == 0
            && depth < 31
            && descriptor.white_ref_level == (1u32 << depth) - 1
            && (descriptor.color_range == (1u32 << depth)
                || descriptor.color_range == (1u32 << depth) - 1)
        {
            return AVCOL_RANGE_JPEG;
        }
        if (8..31).contains(&depth)
            && descriptor.black_ref_level == (1u32 << (depth - 4))
            && descriptor.white_ref_level == (235u32 << (depth - 8))
            && descriptor.color_range == ((14u32 << (depth - 4)) + 1)
        {
            return AVCOL_RANGE_MPEG;
        }
    }
    AVCOL_RANGE_UNSPECIFIED
}

impl MxfDemuxer {
    /// `find_mca_link_id` for the soundfield-group label group.
    fn find_mca_link_id_soundfield(&self, mca_link_id: &Uid) -> Option<usize> {
        self.groups
            .soundfield_group_label_sub_descriptors
            .iter()
            .position(|g| g.mca_link_id == *mca_link_id)
    }

    /// `find_mca_link_id` for the group-of-soundfield-groups label group.
    fn find_mca_link_id_group(&self, mca_link_id: &Uid) -> Option<usize> {
        self.groups
            .group_of_soundfield_groups_label_sub_descriptors
            .iter()
            .position(|g| g.mca_link_id == *mca_link_id)
    }

    /// `parse_ffv1_sub_descriptor`.
    fn parse_ffv1_sub_descriptor(&mut self, descriptor: &mut Descriptor) {
        for r in descriptor.sub_descriptors_refs.clone() {
            let Some(idx) = Self::resolve_strong_ref(&self.groups.ffv1_sub_descriptors, &r) else {
                continue;
            };
            descriptor.extradata =
                std::mem::take(&mut self.groups.ffv1_sub_descriptors[idx].extradata);
            break;
        }
    }

    /// `parse_mca_labels`: fills the native mask approximation of the channel
    /// layout, returns the (possibly) unambiguous language.
    fn parse_mca_labels(
        &self,
        descriptor: &Descriptor,
    ) -> Result<(u64, Option<String>), i32> {
        let mut language: Option<String> = None;
        let mut ambiguous_language = false;
        let mut service_type: i32 = audio_service_type::NB;
        let mut ambiguous_service_type = false;
        let mut mask: u64 = 0;

        for r in &descriptor.sub_descriptors_refs {
            let Some(idx) =
                Self::resolve_strong_ref(&self.groups.audio_channel_label_sub_descriptors, r)
            else {
                continue;
            };
            let label = &self.groups.audio_channel_label_sub_descriptors[idx];

            for ordering in CHANNEL_ORDERING {
                if is_klv_key(&label.mca_label_dictionary_id, &ordering.uid) {
                    let mut target_channel = label.mca_channel_id;
                    if target_channel == 0 && descriptor.channels == 1 {
                        target_channel = 1;
                    }
                    if target_channel <= 0 || target_channel > descriptor.channels {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    mask |= av_channel_mask(ordering.channel);
                    if service_type == audio_service_type::NB {
                        service_type = ordering.service_type;
                    } else if service_type != ordering.service_type {
                        ambiguous_service_type = true;
                    }
                    break;
                }
            }

            let mut channel_language = label.language.clone();
            if channel_language.is_none() {
                if let Some(g) = self.find_mca_link_id_soundfield(&label.soundfield_group_link_id) {
                    channel_language =
                        self.groups.soundfield_group_label_sub_descriptors[g]
                            .language
                            .clone();
                    if channel_language.is_none() {
                        let refs = self.groups.soundfield_group_label_sub_descriptors[g]
                            .group_of_soundfield_groups_link_id_refs
                            .clone();
                        if !refs.is_empty() {
                            if let Some(sg) = self.find_mca_link_id_group(&refs[0]) {
                                channel_language = self.groups
                                    .group_of_soundfield_groups_label_sub_descriptors[sg]
                                    .language
                                    .clone();
                            }
                        }
                    }
                }
            }
            if let Some(cl) = channel_language {
                if let Some(l) = &language {
                    if l != &cl {
                        ambiguous_language = true;
                    }
                } else {
                    language = Some(cl);
                }
            }
        }

        let _ = (service_type, ambiguous_service_type);
        let language = if ambiguous_language { None } else { language };
        Ok((mask, language))
    }

    /// `set_language` (reduced to ISO 639-2/B pass-through; see crate docs).
    fn set_language(dict: &mut Vec<(String, String)>, rfc5646: &str) {
        if rfc5646.len() > 1 {
            let bytes = rfc5646.as_bytes();
            let mut primary = [0u8; 3];
            primary[0] = bytes[0];
            primary[1] = bytes[1];
            if bytes.len() > 2 && bytes[2] != b'-' {
                primary[2] = bytes[2];
            }
            // The ISO639-2/B conversion table (avlanguage.c) is not ported;
            // a three-letter primary tag is already ISO 639-2/B.
            if primary.iter().all(u8::is_ascii_alphabetic) && primary[2] != 0 {
                let s = String::from_utf8_lossy(&primary).into_owned();
                dict_set(dict, "language", &s);
            }
        }
    }

    /// `mxf_parse_physical_source_package` (timecode/reel metadata).
    fn mxf_parse_physical_source_package(
        &mut self,
        source_track_idx: usize,
        st: &mut AVStream,
    ) -> Result<(), i32> {
        let Some(seq_idx) = self.groups.tracks[source_track_idx].sequence else {
            return Ok(());
        };
        let comps = self.groups.sequences[seq_idx]
            .structural_components_refs
            .clone();
        for comp_ref in &comps {
            let Some(ci) = self.resolve_source_clip_set(comp_ref) else {
                continue;
            };
            let sourceclip = self.groups.source_clips[ci].clone();
            let Some(pp) = self.mxf_resolve_source_package(
                sourceclip.source_package_ul,
                sourceclip.source_package_uid,
            ) else {
                break;
            };
            let umid = mxf_umid_to_str(
                &self.groups.source_packages[pp].package_ul,
                &self.groups.source_packages[pp].package_uid,
            );
            dict_set(&mut st.metadata, "reel_umid", &umid);
            if let Some(name) = self.groups.source_packages[pp].name.clone() {
                if !name.is_empty() {
                    dict_set(&mut st.metadata, "reel_name", &name);
                }
            }

            let track_refs = self.groups.source_packages[pp].tracks_refs.clone();
            for tr in &track_refs {
                let Some(pt) = self.resolve_track(tr) else {
                    continue;
                };
                let Some(pseq) = self.resolve_sequence(&self.groups.tracks[pt].sequence_ref) else {
                    continue;
                };
                self.groups.tracks[pt].sequence = Some(pseq);
                let mut edit_rate = self.groups.tracks[pt].edit_rate;
                if edit_rate.num <= 0 || edit_rate.den <= 0 {
                    edit_rate = AVRational::new(25, 1);
                    self.groups.tracks[pt].edit_rate = edit_rate;
                }
                let pcomps = self.groups.sequences[pseq]
                    .structural_components_refs
                    .clone();
                for pc in &pcomps {
                    let Some(tc) = self.mxf_resolve_timecode_component(pc) else {
                        continue;
                    };
                    let flags = if tc.drop_frame == 1 {
                        AV_TIMECODE_FLAG_DROPFRAME
                    } else {
                        0
                    };
                    let start_position = av_rescale_q(
                        sourceclip.start_position,
                        edit_rate,
                        self.groups.tracks[source_track_idx].edit_rate,
                    );
                    if av_sat_add64(start_position, tc.start_frame) as u64
                        != (start_position as u64).wrapping_add(tc.start_frame as u64)
                    {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let frame_start = start_position.wrapping_add(tc.start_frame) as i32;
                    if let Ok(tc) = av_timecode_init(tc.rate, flags, frame_start) {
                        mxf_add_timecode_metadata(&mut st.metadata, "timecode", &tc);
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    /// `mxf_add_metadata_stream`.
    fn mxf_add_metadata_stream(
        &mut self,
        ctx: &mut AVFormatContext,
        track_idx: usize,
    ) -> Result<(), i32> {
        let Some(seq_idx) = self.groups.tracks[track_idx].sequence else {
            return Ok(());
        };
        let comps = self.groups.sequences[seq_idx]
            .structural_components_refs
            .clone();
        let mut component = None;
        for r in &comps {
            if let Some(c) = self.mxf_resolve_sourceclip(r) {
                component = Some(c);
                break;
            }
        }
        let Some(component) = component else {
            return Ok(());
        };

        ctx.new_stream();
        let st_idx = ctx.streams.len() - 1;
        self.stream_tracks.push(None);
        let track_id = self.groups.tracks[track_idx].track_id;
        let track_name = self.groups.tracks[track_idx].name.clone();
        let data_def = self.groups.sequences[seq_idx].data_definition_ul;
        let codec_ul = mxf_get_codec_ul(DATA_DEFINITION_ULS, &data_def);
        let umid = mxf_umid_to_str(&component.source_package_ul, &component.source_package_uid);

        let st = &mut ctx.streams[st_idx];
        st.codecpar.codec_type = AVMEDIA_TYPE_DATA;
        st.codecpar.codec_id = AV_CODEC_ID_NONE;
        st.id = track_id;
        dict_set(&mut st.metadata, "file_package_umid", &umid);
        if let Some(name) = track_name {
            if !name.is_empty() {
                dict_set(&mut st.metadata, "track_name", &name);
            }
        }
        dict_set(
            &mut st.metadata,
            "data_type",
            av_get_media_type_string(codec_ul.id),
        );
        Ok(())
    }

    /// `mxf_parse_structural_metadata`.
    #[allow(clippy::too_many_lines)]
    fn mxf_parse_structural_metadata(
        &mut self,
        ctx: &mut AVFormatContext,
    ) -> Result<(), i32> {
        // TODO: handle multiple material packages (OP3x)
        let mut material_package: Option<usize> = None;
        for i in 0..self.packages_refs.len() {
            let uid = self.packages_refs[i];
            if let Some(idx) = self.resolve_material_package(&uid) {
                material_package = Some(idx);
                break;
            }
        }
        let Some(mp) = material_package else {
            return Err(AVERROR_INVALIDDATA);
        };

        let umid = mxf_umid_to_str(
            &self.groups.material_packages[mp].package_ul,
            &self.groups.material_packages[mp].package_uid,
        );
        dict_set(&mut self.metadata, "material_package_umid", &umid);
        if let Some(name) = self.groups.material_packages[mp].name.clone() {
            if !name.is_empty() {
                dict_set(&mut self.metadata, "material_package_name", &name);
            }
        }
        // mxf_parse_package_comments
        for r in self.groups.material_packages[mp].comment_refs.clone() {
            let Some(tv) = self.resolve_tagged_value(&r) else {
                continue;
            };
            let tag = self.groups.tagged_values[tv].clone();
            if let (Some(name), Some(value)) = (tag.name, tag.value) {
                dict_set(&mut self.metadata, &format!("comment_{name}"), &value);
            }
        }

        let track_refs = self.groups.material_packages[mp].tracks_refs.clone();
        for track_ref in &track_refs {
            let Some(mat_track_idx) = self.resolve_track(track_ref) else {
                continue;
            };
            let seq_ref = self.groups.tracks[mat_track_idx].sequence_ref;

            if let Some(tc) = self.mxf_resolve_timecode_component(&seq_ref) {
                let flags = if tc.drop_frame == 1 {
                    AV_TIMECODE_FLAG_DROPFRAME
                } else {
                    0
                };
                if let Ok(tc) = av_timecode_init(tc.rate, flags, tc.start_frame as i32) {
                    mxf_add_timecode_metadata(&mut self.metadata, "timecode", &tc);
                }
            }

            let Some(mat_seq_idx) = self.resolve_sequence(&seq_ref) else {
                continue;
            };
            self.groups.tracks[mat_track_idx].sequence = Some(mat_seq_idx);
            let comps = self.groups.sequences[mat_seq_idx]
                .structural_components_refs
                .clone();

            for comp_ref in &comps {
                let Some(tc_idx) = self.resolve_timecode_component_set(comp_ref) else {
                    continue;
                };
                let tc = self.groups.timecode_components[tc_idx];
                let flags = if tc.drop_frame == 1 {
                    AV_TIMECODE_FLAG_DROPFRAME
                } else {
                    0
                };
                if let Ok(tc) = av_timecode_init(tc.rate, flags, tc.start_frame as i32) {
                    mxf_add_timecode_metadata(&mut self.metadata, "timecode", &tc);
                    break;
                }
            }

            let mut source_package: Option<usize> = None;
            let mut source_track: Option<usize> = None;
            let mut component: Option<StructuralComponent> = None;

            for comp_ref in &comps {
                let resolved = self.mxf_resolve_sourceclip(comp_ref);
                component = resolved.clone();
                let Some(comp) = resolved else {
                    continue;
                };
                let Some(sp) = self.mxf_resolve_source_package(
                    comp.source_package_ul,
                    comp.source_package_uid,
                ) else {
                    continue;
                };
                source_package = Some(sp);

                let sp_tracks = self.groups.source_packages[sp].tracks_refs.clone();
                for tr in sp_tracks {
                    let Some(ti) = self.resolve_track(&tr) else {
                        continue;
                    };
                    if self.groups.tracks[ti].track_id == comp.source_track_id {
                        source_track = Some(ti);
                        break;
                    }
                }
                if source_track.is_none() {
                    break;
                }

                for k in 0..self.essence_container_data_refs.len() {
                    let uid = self.essence_container_data_refs[k];
                    let Some(ed_idx) = self.resolve_essence_container_data(&uid) else {
                        continue;
                    };
                    let ed = self.groups.essence_container_data[ed_idx];
                    if comp.source_package_ul == ed.package_ul
                        && comp.source_package_uid == ed.package_uid
                    {
                        let ti = source_track.unwrap();
                        self.groups.tracks[ti].body_sid = ed.body_sid;
                        self.groups.tracks[ti].index_sid = ed.index_sid;
                        break;
                    }
                }

                if source_track.is_some() && component.is_some() {
                    break;
                }
            }

            let (Some(sp_idx), Some(src_idx), Some(comp)) =
                (source_package, source_track, component.clone())
            else {
                self.mxf_add_metadata_stream(ctx, mat_track_idx)?;
                continue;
            };

            let src_seq_ref = self.groups.tracks[src_idx].sequence_ref;
            let Some(src_seq_idx) = self.resolve_sequence(&src_seq_ref) else {
                return Err(AVERROR_INVALIDDATA);
            };
            self.groups.tracks[src_idx].sequence = Some(src_seq_idx);

            // Two files can share a SourcePackageID; sanity-check the
            // DataDefinition.
            if self.groups.sequences[mat_seq_idx].data_definition_ul
                != self.groups.sequences[src_seq_idx].data_definition_ul
            {
                continue;
            }

            ctx.new_stream();
            let st_idx = ctx.streams.len() - 1;
            self.stream_tracks.push(Some(src_idx));
            ctx.streams[st_idx].id = self.groups.tracks[mat_track_idx].track_id;

            let descriptor = self.mxf_resolve_descriptor(
                &self.groups.source_packages[sp_idx].descriptor_ref,
                self.groups.tracks[src_idx].track_id,
            );

            // A SourceClip from an EssenceGroup may only be a single frame;
            // Descriptor duration, when present, is the real duration.
            let mut duration = if let Some(d) = &descriptor {
                if d.duration != AV_NOPTS_VALUE {
                    d.duration.min(comp.duration)
                } else {
                    comp.duration
                }
            } else {
                comp.duration
            };
            self.groups.tracks[src_idx].original_duration = duration;
            if duration == -1 {
                duration = AV_NOPTS_VALUE;
            }
            ctx.streams[st_idx].duration = duration;
            ctx.streams[st_idx].start_time = comp.start_position;

            let mut edit_rate = self.groups.tracks[mat_track_idx].edit_rate;
            if edit_rate.num <= 0 || edit_rate.den <= 0 {
                edit_rate = AVRational::new(25, 1);
                self.groups.tracks[mat_track_idx].edit_rate = edit_rate;
            }
            ctx.streams[st_idx].time_base = AVRational::new(edit_rate.den, edit_rate.num);
            // only MaterialTrack is accessible through st->priv_data upstream
            self.groups.tracks[src_idx].edit_rate = edit_rate;

            let data_def = self.groups.sequences[src_seq_idx].data_definition_ul;
            let codec_ul = mxf_get_codec_ul(DATA_DEFINITION_ULS, &data_def);
            ctx.streams[st_idx].codecpar.codec_type = codec_ul.id;

            let Some(descriptor) = descriptor else {
                continue;
            };

            let mut essence_container_ul = descriptor.essence_container_ul;
            let wrapping = if self.op == MxfOp::OpAtom {
                WrappingScheme::Clip
            } else {
                mxf_get_wrapping_kind(&essence_container_ul)
            };
            self.groups.tracks[src_idx].wrapping = wrapping;

            // HACK: encrypted essence container replacement (s429-6).
            if essence_container_ul == MXF_ENCRYPTED_ESSENCE_CONTAINER {
                if let Some(cc) = self.groups.crypto_contexts.first() {
                    essence_container_ul = cc.source_container_ul;
                }
            }

            let mut codec_id = mxf_get_codec_ul(CODEC_ULS, &descriptor.essence_codec_ul).id;
            if codec_id == AV_CODEC_ID_NONE {
                codec_id = mxf_get_codec_ul(CODEC_ULS, &descriptor.codec_ul).id;
            }
            ctx.streams[st_idx].codecpar.codec_id = codec_id;

            // package/track metadata
            let umid = mxf_umid_to_str(
                &self.groups.source_packages[sp_idx].package_ul,
                &self.groups.source_packages[sp_idx].package_uid,
            );
            dict_set(&mut ctx.streams[st_idx].metadata, "file_package_umid", &umid);
            if let Some(name) = self.groups.source_packages[sp_idx].name.clone() {
                if !name.is_empty() {
                    dict_set(&mut ctx.streams[st_idx].metadata, "file_package_name", &name);
                }
            }
            if let Some(name) = self.groups.tracks[mat_track_idx].name.clone() {
                if !name.is_empty() {
                    dict_set(&mut ctx.streams[st_idx].metadata, "track_name", &name);
                }
            }

            self.mxf_parse_physical_source_package(src_idx, &mut ctx.streams[st_idx])?;

            if ctx.streams[st_idx].codecpar.codec_type == AVMEDIA_TYPE_VIDEO {
                self.groups.tracks[src_idx].intra_only =
                    i32::from(mxf_is_intra_only(&descriptor));
                let container_ul =
                    mxf_get_codec_ul(PICTURE_ESSENCE_CONTAINER_ULS, &essence_container_ul);
                if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_NONE {
                    ctx.streams[st_idx].codecpar.codec_id = container_ul.id;
                }
                ctx.streams[st_idx].codecpar.width = descriptor.width;
                ctx.streams[st_idx].codecpar.height = descriptor.height;
                match descriptor.frame_layout {
                    frame_layout::FULL_FRAME => {
                        ctx.streams[st_idx].codecpar.field_order = field_order::PROGRESSIVE;
                    }
                    frame_layout::ONE_FIELD => {
                        // not currently supported; keep compatibility behavior
                    }
                    frame_layout::MIXED_FIELDS => {}
                    frame_layout::SEGMENTED_FRAME | frame_layout::SEPARATE_FIELDS => {
                        if descriptor.frame_layout == frame_layout::SEGMENTED_FRAME {
                            ctx.streams[st_idx].codecpar.field_order =
                                field_order::PROGRESSIVE;
                        }
                        if descriptor.video_line_map[0] > 0 && descriptor.video_line_map[1] > 0 {
                            if (descriptor.video_line_map[0] + descriptor.video_line_map[1]) % 2
                                != 0
                            {
                                ctx.streams[st_idx].codecpar.field_order =
                                    match descriptor.field_dominance {
                                        0 | 1 => field_order::TT,
                                        2 => field_order::TB,
                                        _ => field_order::UNKNOWN,
                                    };
                            } else {
                                ctx.streams[st_idx].codecpar.field_order =
                                    match descriptor.field_dominance {
                                        0 | 1 => field_order::BB,
                                        2 => field_order::BT,
                                        _ => field_order::UNKNOWN,
                                    };
                            }
                        }
                        // Turn field height into frame height.
                        ctx.streams[st_idx].codecpar.height =
                            ctx.streams[st_idx].codecpar.height.wrapping_mul(2);
                    }
                    _ => {}
                }

                if mxf_is_st_422(&essence_container_ul) {
                    match essence_container_ul[14] {
                        2 | 3 | 4 | 6 => {
                            ctx.streams[st_idx].avg_frame_rate =
                                self.groups.tracks[src_idx].edit_rate;
                            ctx.streams[st_idx].r_frame_rate =
                                ctx.streams[st_idx].avg_frame_rate;
                        }
                        5 => {
                            let r = av_mul_q(
                                AVRational::new(2, 1),
                                self.groups.tracks[src_idx].edit_rate,
                            );
                            ctx.streams[st_idx].avg_frame_rate = r;
                            ctx.streams[st_idx].r_frame_rate = r;
                        }
                        _ => {}
                    }
                }

                if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_PRORES {
                    ctx.streams[st_idx].codecpar.codec_tag = match descriptor.essence_codec_ul
                        [14]
                    {
                        1 => u32::from_le_bytes(*b"apco"),
                        2 => u32::from_le_bytes(*b"apcs"),
                        3 => u32::from_le_bytes(*b"apcn"),
                        4 => u32::from_le_bytes(*b"apch"),
                        5 => u32::from_le_bytes(*b"ap4h"),
                        6 => u32::from_le_bytes(*b"ap4x"),
                        _ => ctx.streams[st_idx].codecpar.codec_tag,
                    };
                }

                if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_RAWVIDEO {
                    ctx.streams[st_idx].codecpar.format = descriptor.pix_fmt;
                    if ctx.streams[st_idx].codecpar.format == -1 {
                        let pf =
                            mxf_get_codec_ul(PIXEL_FORMAT_ULS, &descriptor.essence_codec_ul);
                        ctx.streams[st_idx].codecpar.format = pf.id;
                        if pf.id == -1 {
                            ctx.streams[st_idx].codecpar.codec_tag =
                                mxf_get_codec_ul(CODEC_TAG_ULS, &descriptor.essence_codec_ul).id
                                    as u32;
                            if ctx.streams[st_idx].codecpar.codec_tag == 0
                                && descriptor.horiz_subsampling == 2
                                && descriptor.vert_subsampling == 1
                                && descriptor.component_depth == 8
                            {
                                // support files created before RP224v10
                                ctx.streams[st_idx].codecpar.format = 15; // UYVY422
                            }
                        }
                    }
                }

                if self.groups.tracks[mat_track_idx].origin != 0 {
                    dict_set_int(
                        &mut ctx.streams[st_idx].metadata,
                        "material_track_origin",
                        self.groups.tracks[mat_track_idx].origin,
                    );
                }
                if self.groups.tracks[src_idx].origin != 0 {
                    dict_set_int(
                        &mut ctx.streams[st_idx].metadata,
                        "source_track_origin",
                        self.groups.tracks[src_idx].origin,
                    );
                }
                ctx.streams[st_idx].codecpar.color_range = mxf_get_color_range(&descriptor);
                ctx.streams[st_idx].codecpar.color_primaries =
                    mxf_get_codec_ul(COLOR_PRIMARIES_ULS, &descriptor.color_primaries_ul).id;
                ctx.streams[st_idx].codecpar.color_trc =
                    mxf_get_codec_ul(COLOR_TRC_ULS, &descriptor.color_trc_ul).id;
                ctx.streams[st_idx].codecpar.color_space =
                    mxf_get_codec_ul(COLOR_SPACE_ULS, &descriptor.color_space_ul).id;
            } else if ctx.streams[st_idx].codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
                let container_ul =
                    mxf_get_codec_ul(SOUND_ESSENCE_CONTAINER_ULS, &essence_container_ul);
                let cid = ctx.streams[st_idx].codecpar.codec_id;
                // Only overwrite if unset or A-law (SMPTE RP 224 default).
                if cid == AV_CODEC_ID_NONE
                    || (cid == AV_CODEC_ID_PCM_ALAW && container_ul.id != AV_CODEC_ID_NONE)
                {
                    ctx.streams[st_idx].codecpar.codec_id = container_ul.id;
                }
                ctx.streams[st_idx].codecpar.ch_layout.nb_channels = descriptor.channels;

                if descriptor.sample_rate.den > 0 {
                    ctx.streams[st_idx].codecpar.sample_rate =
                        descriptor.sample_rate.num / descriptor.sample_rate.den;
                    ctx.streams[st_idx].time_base = AVRational::new(
                        descriptor.sample_rate.den,
                        descriptor.sample_rate.num,
                    );
                } else {
                    ctx.streams[st_idx].time_base = AVRational::new(1, 48000);
                }

                // If duration is set, rescale from EditRate to SampleRate.
                if ctx.streams[st_idx].duration != AV_NOPTS_VALUE {
                    ctx.streams[st_idx].duration = av_rescale_q(
                        ctx.streams[st_idx].duration,
                        edit_rate.inv_q(),
                        ctx.streams[st_idx].time_base,
                    );
                }

                let cid = ctx.streams[st_idx].codecpar.codec_id;
                if cid == AV_CODEC_ID_PCM_S16LE {
                    if descriptor.bits_per_sample > 16 && descriptor.bits_per_sample <= 24 {
                        ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_PCM_S24LE;
                    } else if descriptor.bits_per_sample == 32 {
                        ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_PCM_S32LE;
                    }
                } else if cid == AV_CODEC_ID_PCM_S16BE {
                    if descriptor.bits_per_sample > 16 && descriptor.bits_per_sample <= 24 {
                        ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_PCM_S24BE;
                    } else if descriptor.bits_per_sample == 32 {
                        ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_PCM_S32BE;
                    }
                }
                // MP2/AAC would set need_parsing = FULL upstream.

                ctx.streams[st_idx].codecpar.bits_per_coded_sample =
                    av_get_bits_per_sample(ctx.streams[st_idx].codecpar.codec_id);

                if descriptor.channels <= 0 || descriptor.channels >= 512 {
                    return Err(AVERROR_INVALIDDATA);
                }

                let (mask, language) = self.parse_mca_labels(&descriptor)?;
                if mask != 0 {
                    ctx.streams[st_idx].codecpar.ch_layout.mask = mask;
                }
                if let Some(language) = language {
                    Self::set_language(&mut ctx.streams[st_idx].metadata, &language);
                }
            } else if ctx.streams[st_idx].codecpar.codec_type == AVMEDIA_TYPE_DATA {
                let container_ul =
                    mxf_get_codec_ul(DATA_ESSENCE_CONTAINER_ULS, &essence_container_ul);
                if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_NONE {
                    ctx.streams[st_idx].codecpar.codec_id = container_ul.id;
                }
                // avcodec_get_type for the codecs reachable from MXF data
                // essence (the full descriptor table is not ported).
                let type_ = match ctx.streams[st_idx].codecpar.codec_id {
                    AV_CODEC_ID_TTML | AV_CODEC_ID_EIA_608 => AVMEDIA_TYPE_SUBTITLE,
                    _ => AVMEDIA_TYPE_DATA,
                };
                if type_ == AVMEDIA_TYPE_SUBTITLE {
                    ctx.streams[st_idx].codecpar.codec_type = type_;
                }
                if let Some(desc) = container_ul.desc {
                    dict_set(&mut ctx.streams[st_idx].metadata, "data_type", desc);
                }
                if self.eia608_extract
                    && ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_SMPTE_436M_ANC
                {
                    ctx.streams[st_idx].codecpar.codec_type = AVMEDIA_TYPE_SUBTITLE;
                    ctx.streams[st_idx].codecpar.codec_id = AV_CODEC_ID_EIA_608;
                }
            }

            let mut descriptor = descriptor;
            if descriptor.extradata.is_empty() {
                self.parse_ffv1_sub_descriptor(&mut descriptor);
            }
            if !descriptor.extradata.is_empty() {
                ctx.streams[st_idx].codecpar.extradata = descriptor.extradata.clone();
            } else if ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_H264
                && self.groups.tracks[src_idx].intra_only != 0
            {
                let coded_width =
                    mxf_get_codec_ul(INTRA_ONLY_PICTURE_CODED_WIDTH, &descriptor.essence_codec_ul)
                        .id;
                if coded_width != 0 {
                    ctx.streams[st_idx].codecpar.width = coded_width;
                }
                ff_generate_avci_extradata(&mut ctx.streams[st_idx].codecpar);
            }
            // need_parsing for non-frame-wrapped streams is not representable.
        }

        // Fill unknown wrapping from other streams sharing the BodySID.
        for i in 0..ctx.streams.len() {
            let Some(t1) = self.stream_tracks[i] else {
                continue;
            };
            if self.groups.tracks[t1].body_sid == 0 {
                continue;
            }
            for j in (i + 1)..ctx.streams.len() {
                let Some(t2) = self.stream_tracks[j] else {
                    continue;
                };
                let body1 = self.groups.tracks[t1].body_sid;
                let body2 = self.groups.tracks[t2].body_sid;
                let w1 = self.groups.tracks[t1].wrapping;
                let w2 = self.groups.tracks[t2].wrapping;
                if body1 == body2 && w1 != w2 {
                    if w1 == WrappingScheme::Unknown {
                        self.groups.tracks[t1].wrapping = w2;
                    } else if w2 == WrappingScheme::Unknown {
                        self.groups.tracks[t2].wrapping = w1;
                    }
                }
            }
        }
        Ok(())
    }

    // -- essence containers / index heuristics ----------------------------

    /// `mxf_get_wrapping_by_body_sid`.
    fn mxf_get_wrapping_by_body_sid(&self, body_sid: i32) -> WrappingScheme {
        for st in &self.stream_tracks {
            let Some(t) = st else { continue };
            let track = &self.groups.tracks[*t];
            if track.body_sid == body_sid && track.wrapping != WrappingScheme::Unknown {
                return track.wrapping;
            }
        }
        WrappingScheme::Unknown
    }

    /// `mxf_compute_essence_containers`.
    fn mxf_compute_essence_containers(&mut self) {
        let n = self.partitions.len();
        for x in 0..n {
            let body_sid = self.partitions[x].body_sid;
            if body_sid == 0 {
                continue; // BodySID == 0 -> no essence
            }
            let wrapping = if self.op == MxfOp::OpAtom {
                WrappingScheme::Clip
            } else {
                self.mxf_get_wrapping_by_body_sid(body_sid)
            };
            let first = self.partitions[x].first_essence_klv.unwrap_or_default();
            if wrapping == WrappingScheme::Clip {
                self.partitions[x].essence_offset = first.next_klv - first.length as i64;
                self.partitions[x].essence_length = first.length as i64;
            } else {
                self.partitions[x].essence_offset = first.offset;
                if x < n - 1 {
                    self.partitions[x].essence_length = self.partitions[x + 1].pack_ofs
                        - self.run_in
                        - self.partitions[x].essence_offset;
                }
                if self.partitions[x].essence_length < 0 {
                    self.partitions[x].essence_length = 0;
                }
            }
        }
    }

    /// `mxf_find_index_table`.
    fn find_index_table(&self, index_sid: i32) -> Option<usize> {
        self.index_tables
            .iter()
            .position(|t| t.index_sid == index_sid)
    }

    /// `mxf_compute_edit_units_per_packet`.
    fn mxf_compute_edit_units_per_packet(
        &mut self,
        ctx: &AVFormatContext,
        st_idx: usize,
    ) {
        let Some(track_idx) = self.stream_tracks[st_idx] else {
            return;
        };
        self.groups.tracks[track_idx].edit_units_per_packet = 1;
        if self.groups.tracks[track_idx].wrapping != WrappingScheme::Clip {
            return;
        }
        let index_sid = self.groups.tracks[track_idx].index_sid;
        let t = self.find_index_table(index_sid);
        // expect PCM with exactly one index table segment and a small EUBC
        if ctx.streams[st_idx].codecpar.codec_type != AVMEDIA_TYPE_AUDIO
            || !is_pcm(ctx.streams[st_idx].codecpar.codec_id)
            || t.is_none()
            || self.index_tables[t.unwrap()].nb_segments != 1
            || self.groups.index_table_segments[self.index_tables[t.unwrap()].segments[0]]
                .edit_unit_byte_count
                >= 32
        {
            return;
        }
        let er = self.groups.tracks[track_idx].edit_rate;
        let v = if er.den != 0 { er.num / er.den / 25 } else { 0 };
        self.groups.tracks[track_idx].edit_units_per_packet = 1.max(v);
    }

    /// `mxf_handle_missing_index_segment`.
    fn mxf_handle_missing_index_segment(
        &mut self,
        ctx: &AVFormatContext,
        st_idx: usize,
    ) -> Result<(), i32> {
        let Some(track_idx) = self.stream_tracks[st_idx] else {
            return Ok(());
        };
        if self.groups.tracks[track_idx].wrapping != WrappingScheme::Clip {
            return Ok(());
        }
        // check if track already has an IndexTableSegment
        let body_sid = self.groups.tracks[track_idx].body_sid;
        if self
            .groups
            .index_table_segments
            .iter()
            .any(|s| s.body_sid == body_sid)
        {
            return Ok(());
        }
        // find the essence partition
        let mut p: Option<usize> = None;
        let mut essence_partition_count = 0;
        for i in 0..self.partitions.len() {
            if self.partitions[i].body_sid != body_sid {
                continue;
            }
            p = Some(i);
            essence_partition_count += 1;
        }
        // only handle files with a single essence partition
        if essence_partition_count != 1 {
            return Ok(());
        }
        let p = p.unwrap();
        let mut edit_unit_byte_count: i32 = 0;
        let codec = &ctx.streams[st_idx].codecpar;
        if codec.codec_type == AVMEDIA_TYPE_AUDIO && is_pcm(codec.codec_id) {
            edit_unit_byte_count =
                (av_get_bits_per_sample(codec.codec_id) * codec.ch_layout.nb_channels) >> 3;
        } else if ctx.streams[st_idx].duration > 0 {
            let first_len = self.partitions[p].first_essence_klv.unwrap_or_default().length;
            let dur = ctx.streams[st_idx].duration as u64;
            if first_len > 0 && first_len % dur == 0 {
                edit_unit_byte_count = (first_len / dur) as i32;
            }
        }
        if edit_unit_byte_count <= 0 {
            return Ok(());
        }

        self.groups
            .index_table_segments
            .push(IndexTableSegment::default());
        let seg_idx = self.groups.index_table_segments.len() - 1;

        // Make sure we have a nonzero unique index_sid.
        if self.groups.tracks[track_idx].index_sid == 0 {
            self.groups.tracks[track_idx].index_sid = self.groups.tracks[track_idx].body_sid;
        }
        let index_sid = self.groups.tracks[track_idx].index_sid;
        let tb = ctx.streams[st_idx].time_base;
        let seg = &mut self.groups.index_table_segments[seg_idx];
        seg.edit_unit_byte_count = edit_unit_byte_count as u32;
        seg.index_start_position = 0;
        seg.index_duration = ctx.streams[st_idx].duration as u64;
        seg.index_edit_rate = tb.inv_q();
        seg.index_sid = index_sid;
        seg.body_sid = self.partitions[p].body_sid;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Packet reading
// ---------------------------------------------------------------------------

impl MxfDemuxer {
    /// `mxf_get_stream_index`.
    fn mxf_get_stream_index(
        &self,
        ctx: &AVFormatContext,
        klv: &KlvPacket,
        body_sid: i32,
    ) -> i32 {
        for i in 0..ctx.streams.len() {
            let Some(t) = self.stream_tracks.get(i).copied().flatten() else {
                continue;
            };
            let track = &self.groups.tracks[t];
            // SMPTE 379M 7.3
            if (body_sid == 0 || track.body_sid == 0 || track.body_sid == body_sid)
                && klv.key[12..16] == track.track_number
            {
                return i as i32;
            }
        }
        // return 0 if only one stream, for OP Atom files with 0 as track number
        if ctx.streams.len() == 1
            && self.stream_tracks.first().copied().flatten().is_some()
        {
            0
        } else {
            -1
        }
    }

    /// `mxf_compute_sample_count`.
    fn mxf_compute_sample_count(
        &self,
        ctx: &AVFormatContext,
        st_idx: usize,
        edit_unit: i64,
    ) -> i64 {
        let Some(track_idx) = self.stream_tracks[st_idx] else {
            return edit_unit;
        };
        let track = &self.groups.tracks[track_idx];
        let time_base = track.edit_rate.inv_q();
        let sample_rate = ctx.streams[st_idx].time_base.inv_q();
        // For non-audio sample_count equals current edit unit.
        if ctx.streams[st_idx].codecpar.codec_type != AVMEDIA_TYPE_AUDIO {
            return edit_unit;
        }
        let sr_int = if sample_rate.den != 0 {
            sample_rate.num / sample_rate.den
        } else {
            0
        };
        if sr_int == 48000 {
            return av_rescale_q(edit_unit, sample_rate, track.edit_rate);
        }
        if time_base.den != 0 && sample_rate.den != 0 {
            let _remainder = (i64::from(sample_rate.num) * i64::from(time_base.num))
                % (i64::from(time_base.den) * i64::from(sample_rate.den));
            // upstream warns when the remainder is nonzero
        }
        av_rescale_q(edit_unit, sample_rate, track.edit_rate)
    }

    /// `mxf_get_next_track_edit_unit`.
    fn mxf_get_next_track_edit_unit(
        &self,
        track_idx: usize,
        current_offset: i64,
    ) -> Result<i64, i32> {
        let track = &self.groups.tracks[track_idx];
        let Some(t) = self.find_index_table(track.index_sid) else {
            return Err(-1);
        };
        if track.original_duration <= 0 {
            return Err(-1);
        }
        let mut a: i64 = -1;
        let mut b: i64 = track.original_duration;
        while b - 1 > a {
            // C: m = (a + (uint64_t)b) >> 1 (unsigned add)
            let m = (((a as u64).wrapping_add(b as u64)) >> 1) as i64;
            let Ok((_, offset, _)) =
                self.mxf_edit_unit_absolute_offset(t, m, track.edit_rate, false)
            else {
                return Err(-1);
            };
            if offset < current_offset {
                a = m;
            } else {
                b = m;
            }
        }
        Ok(b)
    }

    /// `mxf_set_current_edit_unit`: keep `sample_count` in sync and return
    /// the offset of the next edit unit (or <0).
    fn mxf_set_current_edit_unit(
        &mut self,
        ctx: &AVFormatContext,
        st_idx: usize,
        current_offset: i64,
        resync: bool,
    ) -> i64 {
        let Some(track_idx) = self.stream_tracks[st_idx] else {
            return -1;
        };
        let time_base = ctx.streams[st_idx].time_base;
        let edit_rate = self.groups.tracks[track_idx].edit_rate;
        let sample_count = self.groups.tracks[track_idx].sample_count;
        let edit_unit = av_rescale_q(sample_count as i64, time_base, edit_rate.inv_q());
        let eupp = i64::from(self.groups.tracks[track_idx].edit_units_per_packet);
        let wrapping = self.groups.tracks[track_idx].wrapping;
        let index_sid = self.groups.tracks[track_idx].index_sid;

        let Some(t) = self.find_index_table(index_sid) else {
            return -1;
        };
        if wrapping == WrappingScheme::Unknown || edit_unit > i64::MAX - eupp {
            return -1;
        }

        let mut next_ofs: i64 = -1;
        let ok = match self.mxf_edit_unit_absolute_offset(t, edit_unit + eupp, edit_rate, false)
        {
            Ok((_, offset, _)) => {
                next_ofs = offset;
                true
            }
            Err(_) => false,
        };
        if !ok {
            next_ofs = self.mxf_essence_container_end(self.index_tables[t].body_sid);
            if next_ofs <= 0 {
                return -1;
            }
        }
        if next_ofs > current_offset {
            return next_ofs;
        }
        if !resync {
            return -1;
        }
        let Ok(mut new_edit_unit) = self.mxf_get_next_track_edit_unit(track_idx, current_offset + 1)
        else {
            return -1;
        };
        if new_edit_unit <= 0 {
            return -1;
        }
        new_edit_unit -= 1;
        let sc = self.mxf_compute_sample_count(ctx, st_idx, new_edit_unit);
        self.groups.tracks[track_idx].sample_count = sc as u64;
        self.mxf_set_current_edit_unit(ctx, st_idx, current_offset, false)
    }

    /// `mxf_set_audio_pts`.
    fn mxf_set_audio_pts(
        &mut self,
        ctx: &AVFormatContext,
        st_idx: usize,
        pkt: &mut AVPacket,
    ) -> i32 {
        let Some(track_idx) = self.stream_tracks[st_idx] else {
            return 0;
        };
        let par = &ctx.streams[st_idx].codecpar;
        let mut bits_per_sample = par.bits_per_coded_sample;
        if bits_per_sample == 0 {
            bits_per_sample = av_get_bits_per_sample(par.codec_id);
        }
        let sc = self.groups.tracks[track_idx].sample_count;
        pkt.pts = sc as i64;
        let channels = i64::from(par.ch_layout.nb_channels);
        if par.ch_layout.nb_channels <= 0
            || bits_per_sample <= 0
            || channels * i64::from(bits_per_sample) < 8
        {
            let time_base = ctx.streams[st_idx].time_base;
            let edit_rate = self.groups.tracks[track_idx].edit_rate;
            let eu = av_rescale_q(sc as i64, time_base, edit_rate.inv_q()).wrapping_add(1);
            let new = self.mxf_compute_sample_count(ctx, st_idx, eu);
            self.groups.tracks[track_idx].sample_count = new as u64;
        } else {
            let div = channels * i64::from(bits_per_sample) / 8;
            self.groups.tracks[track_idx].sample_count = sc
                .wrapping_add(pkt.size() as u64 / div as u64);
        }
        0
    }

    /// `mxf_set_pts`.
    fn mxf_set_pts(
        &mut self,
        ctx: &AVFormatContext,
        st_idx: usize,
        pkt: &mut AVPacket,
    ) -> i32 {
        let codec_type = ctx.streams[st_idx].codecpar.codec_type;
        let Some(track_idx) = self.stream_tracks[st_idx] else {
            return 0;
        };
        if codec_type == AVMEDIA_TYPE_VIDEO {
            let index_sid = self.groups.tracks[track_idx].index_sid;
            if let Some(t) = self.find_index_table(index_sid) {
                let sc = self.groups.tracks[track_idx].sample_count;
                if sc < self.index_tables[t].nb_ptses as u64 {
                    pkt.dts = (sc as i64).wrapping_add(self.index_tables[t].first_dts);
                    pkt.pts = self.index_tables[t].ptses[sc as usize];
                } else if self.groups.tracks[track_idx].intra_only != 0 {
                    pkt.pts = sc as i64;
                }
            } else if self.groups.tracks[track_idx].intra_only != 0 {
                pkt.pts = self.groups.tracks[track_idx].sample_count as i64;
            }
            self.groups.tracks[track_idx].sample_count =
                self.groups.tracks[track_idx].sample_count.wrapping_add(1);
        } else if codec_type == AVMEDIA_TYPE_AUDIO {
            return self.mxf_set_audio_pts(ctx, st_idx, pkt);
        } else {
            let sc = self.groups.tracks[track_idx].sample_count;
            pkt.dts = sc as i64;
            pkt.pts = sc as i64;
            pkt.duration = 1;
            self.groups.tracks[track_idx].sample_count = sc.wrapping_add(1);
        }
        0
    }

    /// `mxf_get_d10_aes3_packet`: repack SMPTE 331M AES3 into the packet.
    fn mxf_get_d10_aes3_packet(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioRead,
        st_idx: usize,
        length: i64,
    ) -> Result<AVPacket, i32> {
        if length > 61444 {
            // worst case PAL 1920 samples 8 channels
            return Err(AVERROR_INVALIDDATA);
        }
        let mut data = av_get_packet(io, length)?;
        let par = &ctx.streams[st_idx].codecpar;
        let channels = par.ch_layout.nb_channels;
        if channels > 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        let end = data.len() as i64;
        let mut buf: i64 = 4; // skip SMPTE 331M header
        let mut out: usize = 0;
        while end - buf >= i64::from(channels) * 4 {
            for _ in 0..channels {
                let b = buf as usize;
                let sample = u32::from_le_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]]);
                buf += 4;
                if par.bits_per_coded_sample == 24 {
                    let v = (sample >> 4) & 0x00ff_ffff;
                    data[out] = v as u8;
                    data[out + 1] = (v >> 8) as u8;
                    data[out + 2] = (v >> 16) as u8;
                    out += 3;
                } else {
                    let v = (sample >> 12) & 0xffff;
                    data[out] = v as u8;
                    data[out + 1] = (v >> 8) as u8;
                    out += 2;
                }
            }
            // always 8 channels stored SMPTE 331M
            buf += 32 - i64::from(channels) * 4;
        }
        data.truncate(out);
        Ok(AVPacket::new(&data))
    }

    /// `mxf_get_eia608_packet` (only used with `eia608_extract`).
    fn mxf_get_eia608_packet(
        &mut self,
        io: &mut dyn AvioRead,
        length: i64,
    ) -> Result<AVPacket, i32> {
        let mut data: Vec<u8> = Vec::new();
        let count = i32::from(avio_rb16(io));
        let mut length = length;
        for _ in 0..count {
            if length < 6 {
                return Err(AVERROR_INVALIDDATA);
            }
            let line_num = i32::from(avio_rb16(io));
            avio_r8(io); // wrapping type
            let sample_coding = avio_r8(io);
            let sample_count = avio_rb16(io);
            length -= 6 + 8 + i64::from(sample_count);
            if line_num != 9 && line_num != 11 {
                continue;
            }
            if sample_coding == 7 || sample_coding == 8 || sample_coding == 9 {
                continue;
            }
            if length < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_rb32(io); // array count
            avio_rb32(io); // array elem size
            let did = avio_r8(io);
            let sdid = avio_r8(io);
            let data_length = avio_r8(io);
            if did != 0x61 || sdid != 1 {
                continue;
            }
            let cdp_identifier = avio_rb16(io);
            if cdp_identifier != 0x9669 {
                return Err(AVERROR_INVALIDDATA);
            }
            let cdp_length = avio_r8(io);
            avio_r8(io); // cdp_frame_rate
            avio_r8(io); // cdp_flags
            avio_rb16(io); // cdp_hdr_sequence_cntr
            let ccdata_id = avio_r8(io);
            if ccdata_id != 0x72 {
                return Err(AVERROR_INVALIDDATA);
            }
            let cc_count = avio_r8(io) & 0x1f;
            data = av_get_packet(io, i64::from(cc_count) * 3)?;
            if i32::from(cdp_length) - 9 - 4 < i32::from(cc_count) * 3 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_skip(
                io,
                i64::from(data_length) - 9 - 4 - i64::from(cc_count) * 3,
            );
            let cdp_footer_id = avio_r8(io);
            if cdp_footer_id != 0x74 {
                return Err(AVERROR_INVALIDDATA);
            }
            avio_rb16(io); // cdp_ftr_sequence_cntr
            avio_r8(io); // packet_checksum
            break;
        }
        Ok(AVPacket::new(&data))
    }

    /// `mxf_decrypt_triplet`. The AES decryption key (`s->key`) has no
    /// equivalent in this API, so `aesc` is always absent: exactly the
    /// upstream behavior when no key is supplied.
    fn mxf_decrypt_triplet(
        &mut self,
        ctx: &AVFormatContext,
        io: &mut dyn AvioRead,
        klv: &KlvPacket,
    ) -> Result<AVPacket, i32> {
        const CHECKV: [u8; 16] = [
            0x43, 0x48, 0x55, 0x4b, 0x43, 0x48, 0x55, 0x4b, 0x43, 0x48, 0x55, 0x4b, 0x43, 0x48,
            0x55, 0x4b,
        ];
        let end = avio_tell(io) + klv.length as i64;
        // crypto context
        let mut llen = 0;
        let size = klv_decode_ber_length(io, &mut llen)? as i64;
        avio_skip(io, size);
        // plaintext offset
        klv_decode_ber_length(io, &mut llen)?;
        let plaintext_size = avio_rb64(io);
        // source klv key
        klv_decode_ber_length(io, &mut llen)?;
        let mut source_key = [0u8; 16];
        let _ = avio_read(io, &mut source_key);
        if !is_klv_key(&source_key, &MXF_ESSENCE_ELEMENT_KEY) {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut source_klv = *klv;
        source_klv.key = source_key;
        let body_sid = self.find_body_sid_by_absolute_offset(klv.offset);
        let index = self.mxf_get_stream_index(ctx, &source_klv, body_sid);
        if index < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        // source size
        klv_decode_ber_length(io, &mut llen)?;
        let orig_size = avio_rb64(io);
        if orig_size < plaintext_size {
            return Err(AVERROR_INVALIDDATA);
        }
        // enc. code
        let mut size = klv_decode_ber_length(io, &mut llen)?;
        if size < 32 || size - 32 < orig_size || orig_size != (orig_size as i32) as u64 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut ivec = [0u8; 16];
        let _ = avio_read(io, &mut ivec);
        let mut tmpbuf = [0u8; 16];
        ffio_read_size(io, &mut tmpbuf)?;
        // mxf->aesc is never initialized without a key.
        if tmpbuf != CHECKV {
            // upstream: "probably incorrect decryption key"
        }
        size -= 32;
        // av_get_packet takes an int in C.
        let mut data = av_get_packet(io, i64::from(size as i32))?;
        if (data.len() as u64) < plaintext_size {
            return Err(AVERROR_INVALIDDATA);
        }
        // av_shrink_packet takes an int; orig_size is uint64_t in C.
        av_shrink_packet(&mut data, orig_size as i32);
        let mut pkt = AVPacket::new(&data);
        pkt.stream_index = index;
        let skip = end - avio_tell(io);
        avio_skip(io, skip);
        Ok(pkt)
    }

    /// `mxf_read_packet`.
    fn mxf_read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        loop {
            let mut pos = avio_tell(io);
            let klv;
            let max_data_size;

            let want_new = match self.current_klv_data {
                Some(c) => {
                    pos < c.next_klv - c.length as i64 || pos >= c.next_klv
                }
                None => true,
            };
            if want_new {
                self.current_klv_data = None;
                let k = match klv_read_packet(io, self.run_in) {
                    Ok(k) => k,
                    Err(e) => {
                        return if avio_feof(io) { Err(AVERROR_EOF) } else { Err(e) };
                    }
                };
                max_data_size = k.length as i64;
                pos = k.next_klv - k.length as i64;
                if mxf_match_uid(&k.key, &MXF_ENCRYPTED_TRIPLET_KEY) {
                    return self.mxf_decrypt_triplet(ctx, io, &k);
                }
                klv = k;
            } else {
                klv = self.current_klv_data.unwrap();
                max_data_size = klv.next_klv - pos;
            }

            if is_klv_key(&klv.key, &MXF_ESSENCE_ELEMENT_KEY)
                || is_klv_key(&klv.key, &MXF_CANOPUS_ESSENCE_ELEMENT_KEY)
                || is_klv_key(&klv.key, &MXF_AVID_ESSENCE_ELEMENT_KEY)
            {
                let body_sid = self.find_body_sid_by_absolute_offset(klv.offset);
                let index = self.mxf_get_stream_index(ctx, &klv, body_sid);
                if index < 0 {
                    avio_skip(io, max_data_size);
                    self.current_klv_data = None;
                    continue;
                }
                let st_idx = index as usize;
                let track_wrapping = self.stream_tracks[st_idx]
                    .map(|t| self.groups.tracks[t].wrapping)
                    .unwrap_or(WrappingScheme::Unknown);

                let next_ofs = self.mxf_set_current_edit_unit(ctx, st_idx, pos, true);

                let mut read_klv = klv;
                if track_wrapping != WrappingScheme::Frame {
                    let mut size: i64;
                    if next_ofs <= 0 {
                        // No way to packetize: return chunks.
                        size = max_data_size.min(MXF_MAX_CHUNK_SIZE);
                    } else {
                        size = next_ofs - pos;
                        if size <= 0 {
                            self.current_klv_data = None;
                            return Err(AVERROR_INVALIDDATA);
                        }
                        // Must not overread: next edit unit may be elsewhere.
                        size = size.min(max_data_size);
                    }
                    self.current_klv_data = Some(klv);
                    read_klv.offset = pos;
                    read_klv.length = size as u64;
                    read_klv.next_klv = read_klv.offset + size;
                }

                let mut pkt;
                // check for 8 channels AES3 element
                if read_klv.key[12] == 0x06
                    && read_klv.key[13] == 0x01
                    && read_klv.key[14] == 0x10
                {
                    pkt = self.mxf_get_d10_aes3_packet(ctx, io, st_idx, read_klv.length as i64)?;
                } else if self.eia608_extract
                    && ctx.streams[st_idx].codecpar.codec_id == AV_CODEC_ID_EIA_608
                {
                    pkt = self.mxf_get_eia608_packet(io, read_klv.length as i64)?;
                } else {
                    let data = av_get_packet(io, read_klv.length as i64)?;
                    pkt = AVPacket::new(&data);
                }
                pkt.stream_index = index;
                pkt.pos = read_klv.offset;
                let ret = self.mxf_set_pts(ctx, st_idx, &mut pkt);
                if ret < 0 {
                    self.current_klv_data = None;
                    return Err(ret);
                }
                // seek for truncated packets
                let _ = avio_seek(io, read_klv.next_klv, SEEK_SET);
                return Ok(pkt);
            }
            avio_skip(io, max_data_size);
            self.current_klv_data = None;
        }
    }
}

// ---------------------------------------------------------------------------
// Seeking
// ---------------------------------------------------------------------------

/// `ff_index_search_timestamp` (libavformat/demux.c family).
fn ff_index_search_timestamp(
    entries: &[AvIndexEntry],
    wanted_timestamp: i64,
    flags: i32,
) -> i32 {
    let nb_entries = entries.len() as i32;
    let mut a: i32 = -1;
    let mut b: i32 = nb_entries;
    // Optimize appending index entries at the end.
    if b > 0 && entries[(b - 1) as usize].timestamp < wanted_timestamp {
        a = b - 1;
    }
    while b - a > 1 {
        let m = (a + b) >> 1;
        let timestamp = entries[m as usize].timestamp;
        if timestamp >= wanted_timestamp {
            b = m;
        }
        if timestamp <= wanted_timestamp {
            a = m;
        }
    }
    let mut m = if flags & AVSEEK_FLAG_BACKWARD != 0 { a } else { b };
    if flags & AVSEEK_FLAG_ANY == 0 {
        // do not return the exact entry if it is not a keyframe
        if m >= 0 && m < nb_entries && entries[m as usize].flags & AVINDEX_KEYFRAME == 0 {
            if flags & AVSEEK_FLAG_BACKWARD != 0 {
                while m >= 0 && entries[m as usize].flags & AVINDEX_KEYFRAME == 0 {
                    m -= 1;
                }
            } else {
                while m < nb_entries && entries[m as usize].flags & AVINDEX_KEYFRAME == 0 {
                    m += 1;
                }
            }
        }
    }
    if m == nb_entries {
        return -1;
    }
    m
}

impl MxfDemuxer {
    /// `mxf_read_seek` with explicit stream index and flags. `sample_time`
    /// is in `stream_index`'s time base (the `read_seek` callback contract).
    /// The [`InputFormat::read_seek`] callback uses stream 0 and
    /// [`AVSEEK_FLAG_BACKWARD`] like `av_seek_frame`.
    pub fn seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        sample_time: i64,
        flags: i32,
    ) -> Result<(), i32> {
        self.mxf_read_seek(ctx, io, stream_index, sample_time, flags)
    }

    /// `mxf_read_seek`. `sample_time` is in `stream_index`'s time base
    /// (the `read_seek` callback contract).
    fn mxf_read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        stream_index: i32,
        mut sample_time: i64,
        flags: i32,
    ) -> Result<(), i32> {
        let mut st_idx = stream_index as usize;
        let mut seekpos: i64 = 0;
        let Some(mut source_track) = self.stream_tracks[st_idx] else {
            return Ok(());
        };

        // if audio then truncate sample_time to EditRate
        if ctx.streams[st_idx].codecpar.codec_type == AVMEDIA_TYPE_AUDIO {
            sample_time = av_rescale_q(
                sample_time,
                ctx.streams[st_idx].time_base,
                self.groups.tracks[source_track].edit_rate.inv_q(),
            );
        }

        if self.nb_index_tables == 0 {
            if ctx.bit_rate == 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if sample_time < 0 {
                sample_time = 0;
            }
            let seconds = av_rescale(
                sample_time,
                i64::from(ctx.streams[st_idx].time_base.num),
                i64::from(ctx.streams[st_idx].time_base.den),
            );
            let r = avio_seek(io, (ctx.bit_rate * seconds) >> 3, SEEK_SET);
            if r.is_err() {
                return Err(r.unwrap_err());
            }
            self.current_klv_data = None;
        } else {
            let t = 0usize;
            if self.index_tables[t].index_sid != self.groups.tracks[source_track].index_sid {
                // If the first index table does not belong to the stream,
                // find a stream which does.
                let mut found = false;
                for i in 0..ctx.streams.len() {
                    let Some(nt) = self.stream_tracks[i] else {
                        continue;
                    };
                    if self.groups.tracks[nt].index_sid == self.index_tables[t].index_sid {
                        sample_time = av_rescale_q(
                            sample_time,
                            self.groups.tracks[nt].edit_rate,
                            self.groups.tracks[source_track].edit_rate,
                        );
                        source_track = nt;
                        st_idx = i;
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Err(AVERROR_INVALIDDATA);
                }
            }

            // clamp above zero
            sample_time = sample_time.max(0);

            if !self.index_tables[t].fake_index.is_empty() {
                let pts0 = self.index_tables[t]
                    .ptses
                    .first()
                    .copied()
                    .unwrap_or(AV_NOPTS_VALUE);
                if flags & AVSEEK_FLAG_ANY == 0
                    && flags & AVSEEK_FLAG_BACKWARD != 0
                    && pts0 != AV_NOPTS_VALUE
                    && sample_time < pts0
                    && (self.index_tables[t].fake_index[pts0 as usize].flags & AVINDEX_KEYFRAME)
                        != 0
                {
                    sample_time = pts0;
                }
                let m = ff_index_search_timestamp(&self.index_tables[t].fake_index, sample_time, flags);

                if m < 0 {
                    return Err(m);
                }
                sample_time = i64::from(m);
                sample_time = sample_time
                    .wrapping_add(i64::from(self.index_tables[t].offsets[m as usize]));
            } else {
                // no IndexEntryArray (CBR segments)
                sample_time = sample_time.min(
                    self.groups.tracks[source_track]
                        .original_duration
                        .wrapping_sub(1),
                );
            }

            let edit_rate = self.groups.tracks[source_track].edit_rate;
            let (new_sample_time, offset, partition) =
                self.mxf_edit_unit_absolute_offset(t, sample_time, edit_rate, true)?;
            sample_time = new_sample_time;
            seekpos = offset;

            if self.groups.tracks[source_track].wrapping == WrappingScheme::Clip {
                let klv = self.partitions[partition].first_essence_klv.unwrap_or_default();
                if seekpos < klv.next_klv - klv.length as i64 || seekpos >= klv.next_klv {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.current_klv_data = Some(klv);
            } else {
                self.current_klv_data = None;
            }
            let r = avio_seek(io, seekpos, SEEK_SET);
            if r.is_err() {
                return Err(r.unwrap_err());
            }
        }

        // Update all tracks sample count
        for i in 0..ctx.streams.len() {
            let Some(cur_track) = self.stream_tracks[i] else {
                continue;
            };
            let mut track_edit_unit = sample_time;
            if st_idx != i {
                if let Ok(v) = self.mxf_get_next_track_edit_unit(cur_track, seekpos) {
                    track_edit_unit = v;
                }
            }
            let sc = self.mxf_compute_sample_count(ctx, i, track_edit_unit);
            self.groups.tracks[cur_track].sample_count = sc as u64;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Probe
// ---------------------------------------------------------------------------

impl MxfDemuxer {
    /// `mxf_probe`: skip the Run-In sequence and look for the header
    /// partition pack key (SMPTE 377M 5.5).
    pub fn probe_bytes(data: &[u8]) -> i32 {
        const KEY_LEN: usize = MXF_HEADER_PARTITION_PACK_KEY.len();
        if data.len() < KEY_LEN {
            return 0;
        }
        let end = data.len().min((RUN_IN_MAX as usize) + 1 + KEY_LEN) - KEY_LEN;
        let mut bufp = 0usize;
        while bufp < end {
            if (i32::from(data[bufp + 13]) - 1) & 0xF2 == 0 {
                if data[bufp..bufp + 4] == MXF_HEADER_PARTITION_PACK_KEY[0..4]
                    && data[bufp + 4..bufp + 8] == MXF_HEADER_PARTITION_PACK_KEY[4..8]
                    && data[bufp + 8..bufp + 12] == MXF_HEADER_PARTITION_PACK_KEY[8..12]
                    && data[bufp + 12..bufp + 14] == MXF_HEADER_PARTITION_PACK_KEY[12..14]
                {
                    return if bufp == 0 { 100 } else { 99 };
                }
                bufp += 1;
            } else {
                bufp += 10;
            }
        }
        0
    }
}

// ---------------------------------------------------------------------------
// AVC-Intra extradata (libavformat/demux_utils.c)
// ---------------------------------------------------------------------------

fn ff_generate_avci_extradata(par: &mut rustmpeg_codec_core::codec_par::AVCodecParameters) {
    use rustmpeg_codec_core::codec_par::field_order;
    static AVCI100_1080P: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29, 0xb6, 0xd4, 0x20, 0x22, 0x33, 0x19, 0xc6,
        0x63, 0x23, 0x21, 0x01, 0x11, 0x98, 0xce, 0x33, 0x19, 0x18, 0x21, 0x02, 0x56, 0xb9, 0x3d,
        0x7d, 0x7e, 0x4f, 0xe3, 0x3f, 0x11, 0xf1, 0x9e, 0x08, 0xb8, 0x8c, 0x54, 0x43, 0xc0, 0x78,
        0x02, 0x27, 0xe2, 0x70, 0x1e, 0x30, 0x10, 0x10, 0x14, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00,
        0x00, 0x03, 0x00, 0xca, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x68, 0xce, 0x33, 0x48, 0xd0,
    ];
    static AVCI100_1080I: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29, 0xb6, 0xd4, 0x20, 0x22, 0x33, 0x19, 0xc6,
        0x63, 0x23, 0x21, 0x01, 0x11, 0x98, 0xce, 0x33, 0x19, 0x18, 0x21, 0x03, 0x3a, 0x46, 0x65,
        0x6a, 0x65, 0x24, 0xad, 0xe9, 0x12, 0x32, 0x14, 0x1a, 0x26, 0x34, 0xad, 0xa4, 0x41, 0x82,
        0x23, 0x01, 0x50, 0x2b, 0x1a, 0x24, 0x69, 0x48, 0x30, 0x40, 0x2e, 0x11, 0x12, 0x08, 0xc6,
        0x8c, 0x04, 0x41, 0x28, 0x4c, 0x34, 0xf0, 0x1e, 0x01, 0x13, 0xf2, 0xe0, 0x3c, 0x60, 0x20,
        0x20, 0x28, 0x00, 0x00, 0x03, 0x00, 0x08, 0x00, 0x00, 0x03, 0x01, 0x94, 0x20, 0x00, 0x00,
        0x00, 0x01, 0x68, 0xce, 0x33, 0x48, 0xd0,
    ];
    static AVCI50_1080P: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x28, 0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71,
        0x18, 0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c, 0x44, 0x30, 0x21, 0x02, 0x56, 0x4e,
        0x6f, 0x37, 0xcd, 0xf9, 0xbf, 0x81, 0x6b, 0xf3, 0x7c, 0xde, 0x6e, 0x6c, 0xd3, 0x3c, 0x05,
        0xa0, 0x22, 0x7e, 0x5f, 0xfc, 0x00, 0x0c, 0x00, 0x13, 0x8c, 0x04, 0x04, 0x05, 0x00, 0x00,
        0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x32, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x68, 0xee, 0x31, 0x12, 0x11,
    ];
    static AVCI50_1080I: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x28, 0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71,
        0x18, 0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c, 0x44, 0x30, 0x21, 0x02, 0x56, 0x4e,
        0x6e, 0x61, 0x87, 0x3e, 0x73, 0x4d, 0x98, 0x0c, 0x03, 0x06, 0x9c, 0x0b, 0x73, 0xe6, 0xc0,
        0xb5, 0x18, 0x63, 0x0d, 0x39, 0xe0, 0x5b, 0x02, 0xd4, 0xc6, 0x19, 0x1a, 0x79, 0x8c, 0x32,
        0x34, 0x24, 0xf0, 0x16, 0x81, 0x13, 0xf7, 0xff, 0x80, 0x02, 0x00, 0x01, 0xf1, 0x80, 0x80,
        0x80, 0xa0, 0x00, 0x00, 0x03, 0x00, 0x20, 0x00, 0x00, 0x06, 0x50, 0x80, 0x00, 0x00, 0x00,
        0x01, 0x68, 0xee, 0x31, 0x12, 0x11,
    ];
    static AVCI100_720P: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x7a, 0x10, 0x29, 0xb6, 0xd4, 0x20, 0x2a, 0x33, 0x1d, 0xc7,
        0x62, 0xa1, 0x08, 0x40, 0x54, 0x66, 0x3b, 0x8e, 0xc5, 0x42, 0x02, 0x10, 0x25, 0x64, 0x2c,
        0x89, 0xe8, 0x85, 0xe4, 0x21, 0x4b, 0x90, 0x83, 0x06, 0x95, 0xd1, 0x06, 0x46, 0x97, 0x20,
        0xc8, 0xd7, 0x43, 0x08, 0x11, 0xc2, 0x1e, 0x4c, 0x91, 0x0f, 0x01, 0x40, 0x16, 0xec, 0x07,
        0x8c, 0x04, 0x04, 0x05, 0x00, 0x00, 0x03, 0x00, 0x01, 0x00, 0x00, 0x03, 0x00, 0x64, 0x84,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x31, 0x12, 0x11,
    ];
    static AVCI50_720P: &[u8] = &[
        0x00, 0x00, 0x00, 0x01, 0x67, 0x6e, 0x10, 0x20, 0xa6, 0xd4, 0x20, 0x32, 0x33, 0x0c, 0x71,
        0x18, 0x88, 0x62, 0x10, 0x19, 0x19, 0x86, 0x38, 0x8c, 0x44, 0x30, 0x21, 0x02, 0x56, 0x4e,
        0x6f, 0x37, 0xcd, 0xf9, 0xbf, 0x81, 0x6b, 0xf3, 0x7c, 0xde, 0x6e, 0x6c, 0xd3, 0x3c, 0x0f,
        0x01, 0x6e, 0xff, 0xc0, 0x00, 0xc0, 0x01, 0x38, 0xc0, 0x40, 0x40, 0x50, 0x00, 0x00, 0x03,
        0x00, 0x10, 0x00, 0x00, 0x06, 0x48, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x68, 0xee, 0x31, 0x12, 0x11,
    ];

    let data: &[u8] = if par.width == 1920 {
        if par.field_order == field_order::PROGRESSIVE {
            AVCI100_1080P
        } else {
            AVCI100_1080I
        }
    } else if par.width == 1440 {
        if par.field_order == field_order::PROGRESSIVE {
            AVCI50_1080P
        } else {
            AVCI50_1080I
        }
    } else if par.width == 1280 {
        AVCI100_720P
    } else if par.width == 960 {
        AVCI50_720P
    } else {
        return;
    };
    par.extradata = data.to_vec();
}

// ---------------------------------------------------------------------------
// InputFormat
// ---------------------------------------------------------------------------

impl InputFormat for MxfDemuxer {
    fn probe(&self, data: &[u8]) -> i32 {
        Self::probe_bytes(data)
    }

    fn name(&self) -> &'static str {
        "mxf"
    }

    fn long_name(&self) -> &'static str {
        "MXF (Material eXchange Format)"
    }

    fn read_header(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<(), i32> {
        ctx.format_name = "mxf".to_string();
        ctx.format_long_name = "MXF (Material eXchange Format)".to_string();
        self.mxf_read_header(ctx, io)
    }

    fn read_packet(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
    ) -> Result<AVPacket, i32> {
        self.mxf_read_packet(ctx, io)
    }

    fn read_seek(
        &mut self,
        ctx: &mut AVFormatContext,
        io: &mut dyn AvioRead,
        ts: i64,
        _by_bytes: bool,
    ) -> Result<(), i32> {
        self.mxf_read_seek(ctx, io, 0, ts, AVSEEK_FLAG_BACKWARD)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;

    #[test]
    fn ber_length_short_long_and_invalid() {
        let mut io = MemoryIo::from_slice(&[0x05]);
        let mut llen = 0;
        assert_eq!(klv_decode_ber_length(&mut io, &mut llen), Ok(5));
        assert_eq!(llen, 1);

        let mut io = MemoryIo::from_slice(&[0x83, 0x01, 0x02, 0x03]);
        let mut llen = 0;
        assert_eq!(klv_decode_ber_length(&mut io, &mut llen), Ok(0x010203));
        assert_eq!(llen, 4);

        // SMPTE 379M 5.3.4: more than 8 length bytes is invalid
        let mut io = MemoryIo::from_slice(&[0x89, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            klv_decode_ber_length(&mut io, &mut 0),
            Err(AVERROR_INVALIDDATA)
        );
    }

    #[test]
    fn matching_uid_ignores_version_byte() {
        let key: Uid = [0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x0A, 0x04, 0x01, 0x02, 0x02,
            0x03, 0x01, 0x01, 0x00];
        let prefix: [u8; 14] = [0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x05, 0x04, 0x01,
            0x02, 0x02, 0x03, 0x01];
        assert!(mxf_match_uid(&key, &prefix));
        let mut bad = prefix;
        bad[13] = 0x02;
        assert!(!mxf_match_uid(&key, &bad));
    }

    #[test]
    fn wrapping_kind_indicators() {
        // J2K: only 0x02 means clip-wrapped
        let mut ul: Uid = [0x06, 0x0e, 0x2b, 0x34, 0x04, 0x01, 0x01, 0x07, 0x0d, 0x01, 0x03,
            0x01, 0x02, 0x0c, 0x01, 0x00];
        ul[14] = 0x02;
        assert_eq!(mxf_get_wrapping_kind(&ul), WrappingScheme::Clip);
        ul[14] = 0x04;
        assert_eq!(mxf_get_wrapping_kind(&ul), WrappingScheme::Frame);
        // unknown UL
        assert_eq!(
            mxf_get_wrapping_kind(&[0u8; 16]),
            WrappingScheme::Unknown
        );
    }

    #[test]
    fn partition_score_ordering() {
        let mut p = MxfPartition::default();
        p.pack_ofs = 100;
        p.closed = true;
        let s_closed = MxfDemuxer::partition_score(Some(&p));
        p.complete = true;
        let s_complete = MxfDemuxer::partition_score(Some(&p));
        p.r#type = PartitionType::Footer;
        let s_footer = MxfDemuxer::partition_score(Some(&p));
        assert!(s_footer > s_complete && s_complete > s_closed);
        assert_eq!(MxfDemuxer::partition_score(None), 0);
    }

    #[test]
    fn index_search_timestamp() {
        let mut entries = vec![AvIndexEntry::default(); 6];
        for (i, e) in entries.iter_mut().enumerate() {
            e.timestamp = i as i64;
            // keyframe only at even timestamps
            e.flags = if i % 2 == 0 { AVINDEX_KEYFRAME } else { 0 };
        }
        assert_eq!(ff_index_search_timestamp(&entries, 2, 0), 2);
        assert_eq!(ff_index_search_timestamp(&entries, 2, AVSEEK_FLAG_BACKWARD), 2);
        // between entries: forward -> next, backward -> previous
        assert_eq!(ff_index_search_timestamp(&entries, 3, 0), 4);
        assert_eq!(
            ff_index_search_timestamp(&entries, 3, AVSEEK_FLAG_BACKWARD),
            2
        );
        // exact non-keyframe with ANY is returned, without ANY it moves
        assert_eq!(ff_index_search_timestamp(&entries, 3, AVSEEK_FLAG_ANY), 3);
        // past the end
        assert_eq!(ff_index_search_timestamp(&entries, 100, 0), -1);
        assert_eq!(
            ff_index_search_timestamp(&entries, 100, AVSEEK_FLAG_BACKWARD),
            4
        );
    }

    #[test]
    fn no_index_seek_uses_bit_rate() {
        let mut d = MxfDemuxer::new();
        let mut ctx = AVFormatContext::new("x.mxf");
        {
            let st = ctx.new_stream();
            st.codecpar.codec_type = AVMEDIA_TYPE_DATA;
            st.time_base = AVRational::new(1, 25);
        }
        d.stream_tracks = vec![Some(0)];
        d.groups.tracks.push(Track {
            edit_rate: AVRational::new(25, 1),
            ..Track::default()
        });
        let mut io = MemoryIo::from_slice(&[]);
        // no bit_rate -> AVERROR_INVALIDDATA
        assert_eq!(
            d.mxf_read_seek(&mut ctx, &mut io, 0, 100, 0),
            Err(AVERROR_INVALIDDATA)
        );
        ctx.bit_rate = 100_000;
        d.mxf_read_seek(&mut ctx, &mut io, 0, 100, 0).unwrap();
        // seconds = av_rescale(100, 1, 25) = 4; seekpos = (100000 * 4) >> 3
        assert_eq!(io.avio_tell(), 50_000);
        assert_eq!(d.groups.tracks[0].sample_count, 100);
    }
}






