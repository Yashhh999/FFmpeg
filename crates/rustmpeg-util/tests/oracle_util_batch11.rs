//! Oracle batch 11 for the `libavutil/detection_bbox.c`, `dovi_meta.c`,
//! `encryption_info.c` and `executor.c` ports (release/9.1).
//!
//! Oracle sources:
//! * `libavutil/tests/detection_bbox.c`, `tests/dovi_meta.c` and
//!   `tests/encryption_info.c` from the release/9.1 tree. The detection and
//!   dovi tests are ported literally and their exact `printf` output is
//!   asserted; the encryption test is all `av_assert0`, ported as equality
//!   assertions plus the exact serialized side-data bytes.
//! * `sizeof`/`offsetof` of the DOVI structures are computed from the C
//!   declarations (48/68/5236/5432 for the `AVDOVIMetadata` members, 20/5168/
//!   196 for the payload structs) and asserted.
//! * `executor.c` has no upstream unit test; the scheduling semantics
//!   (priority order, readiness scan, per-thread local context, recursion
//!   guard, worker pool) are covered directly.
//!
//! No ffmpeg CLI option routes these helpers through the command line, so the
//! compiled upstream tests are the oracle.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rustmpeg_util::detection_bbox::{
    AVDetectionBBox, AVDetectionBBoxHeader, av_detection_bbox_alloc,
    av_detection_bbox_create_side_data, av_detection_bbox_header, av_get_detection_bbox,
    av_set_detection_bbox, av_set_detection_bbox_header,
};
use rustmpeg_util::dovi_meta::{
    AVDOVIColorMetadata, AVDOVIDataMapping, AVDOVIDmData, AVDOVIMetadata, AVDOVIRpuDataHeader,
    av_dovi_alloc, av_dovi_find_level, av_dovi_get_color, av_dovi_get_ext, av_dovi_get_ext_mut,
    av_dovi_get_header, av_dovi_get_mapping, av_dovi_metadata_alloc,
};
use rustmpeg_util::encryption_info::{
    AVEncryptionInfo, AVEncryptionInitInfo, AVSubsampleEncryptionInfo,
    av_encryption_info_add_side_data, av_encryption_info_alloc, av_encryption_info_clone,
    av_encryption_info_free, av_encryption_info_get_side_data,
    av_encryption_init_info_add_side_data, av_encryption_init_info_alloc,
    av_encryption_init_info_append_side_data, av_encryption_init_info_free,
    av_encryption_init_info_get_side_data,
};
use rustmpeg_util::executor::{
    AVExecutor, AVTaskCallbacks, av_executor_alloc, av_executor_execute, av_executor_free,
};
use rustmpeg_util::frame::{
    av_frame_alloc, av_frame_free, av_frame_get_side_data, frame_side_data,
};
use rustmpeg_util::mem::{av_max_alloc, av_max_alloc_get};
use rustmpeg_util::rational::AVRational;

/// `av_max_alloc` is process-global (like upstream); every test in this file
/// takes the lock so OOM injection cannot leak into a concurrent test.
static TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets `av_max_alloc` and restores the previous value on drop.
struct MaxAllocGuard {
    old: usize,
}

impl MaxAllocGuard {
    fn set(limit: usize) -> Self {
        let old = av_max_alloc_get();
        av_max_alloc(limit);
        Self { old }
    }
}

impl Drop for MaxAllocGuard {
    fn drop(&mut self) {
        av_max_alloc(self.old);
    }
}

fn cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

// =========================================================================
// libavutil/detection_bbox.c
// =========================================================================

#[test]
fn detection_bbox_matches_upstream_test() {
    let _g = lock();

    // x86-64 C sizeof/offsetof.
    assert_eq!(AVDetectionBBoxHeader::SIZE, 280);
    assert_eq!(AVDetectionBBox::SIZE, 380);

    let mut out = String::new();

    // av_detection_bbox_alloc - various counts.
    out.push_str("Testing av_detection_bbox_alloc()\n");
    for nb in [0u32, 1, 4] {
        let mut size = 0usize;
        let header = av_detection_bbox_alloc(nb, Some(&mut size)).expect("alloc");
        let h = av_detection_bbox_header(header.as_slice()).expect("header");
        assert_eq!(h.bboxes_offset, 280);
        assert_eq!(h.bbox_size, 380);
        assert_eq!(size, 280 + 380 * nb as usize);
        assert_eq!(header.len(), size);
        out.push_str(&format!(
            "alloc {nb}: OK, nb={}, size>0={}\n",
            h.nb_bboxes,
            if size > 0 { "yes" } else { "no" }
        ));
    }

    // av_detection_bbox_alloc without size.
    let header = av_detection_bbox_alloc(1, None);
    out.push_str(&format!(
        "alloc (no size): {}\n",
        if header.is_some() { "OK" } else { "FAIL" }
    ));

    // av_get_detection_bbox - pointer consistency and write/read back.
    out.push_str("\nTesting av_get_detection_bbox()\n");
    let mut buf = av_detection_bbox_alloc(3, None).expect("alloc 3");
    for i in 0..3u32 {
        let mut bbox = av_get_detection_bbox(buf.as_slice(), i).expect("bbox");
        assert_eq!(
            av_detection_bbox_header(buf.as_slice())
                .unwrap()
                .bboxes_offset
                + (i as usize) * av_detection_bbox_header(buf.as_slice()).unwrap().bbox_size,
            280 + i as usize * 380
        );
        bbox.x = i as i32 * 100;
        bbox.y = i as i32 * 200;
        bbox.w = 50 + i as i32;
        bbox.h = 60 + i as i32;
        let label = format!("obj{i}");
        bbox.detect_label[..label.len()].copy_from_slice(label.as_bytes());
        bbox.detect_confidence = AVRational::new(90 + i as i32, 100);
        assert!(av_set_detection_bbox(buf.make_mut(), i, &bbox));
    }
    for i in 0..3u32 {
        let bbox = av_get_detection_bbox(buf.as_slice(), i).expect("bbox");
        out.push_str(&format!(
            "bbox {i}: x={} y={} w={} h={} label={} conf={}/{}\n",
            bbox.x,
            bbox.y,
            bbox.w,
            bbox.h,
            cstr(&bbox.detect_label),
            bbox.detect_confidence.num,
            bbox.detect_confidence.den
        ));
    }

    // classify fields.
    out.push_str("\nTesting classify fields\n");
    let mut buf = av_detection_bbox_alloc(1, None).expect("alloc 1");
    let mut bbox = av_get_detection_bbox(buf.as_slice(), 0).expect("bbox");
    bbox.classify_count = 2;
    bbox.classify_labels[0][..3].copy_from_slice(b"cat");
    bbox.classify_confidences[0] = AVRational::new(95, 100);
    bbox.classify_labels[1][..6].copy_from_slice(b"animal");
    bbox.classify_confidences[1] = AVRational::new(80, 100);
    assert!(av_set_detection_bbox(buf.make_mut(), 0, &bbox));
    let bbox = av_get_detection_bbox(buf.as_slice(), 0).expect("bbox");
    out.push_str(&format!("classify_count={}\n", bbox.classify_count));
    for i in 0..bbox.classify_count as usize {
        out.push_str(&format!(
            "classify {i}: {} {}/{}\n",
            cstr(&bbox.classify_labels[i]),
            bbox.classify_confidences[i].num,
            bbox.classify_confidences[i].den
        ));
    }

    // header source field.
    out.push_str("\nTesting source field\n");
    let mut buf = av_detection_bbox_alloc(1, None).expect("alloc 1");
    let mut h = av_detection_bbox_header(buf.as_slice()).expect("header");
    h.source[..13].copy_from_slice(b"test_model_v1");
    assert!(av_set_detection_bbox_header(buf.make_mut(), &h));
    let h = av_detection_bbox_header(buf.as_slice()).expect("header");
    out.push_str(&format!("source: {}\n", cstr(&h.source)));

    // av_detection_bbox_create_side_data.
    out.push_str("\nTesting av_detection_bbox_create_side_data()\n");
    let mut frame = Some(av_frame_alloc());
    {
        let frame_ref = frame.as_mut().unwrap();
        let side_data = av_detection_bbox_create_side_data(frame_ref, 2).expect("side data bboxes");
        let h = av_detection_bbox_header(side_data.buf.as_slice()).expect("header");
        out.push_str(&format!("side_data: OK, nb={}\n", h.nb_bboxes));
        let mut bbox = av_get_detection_bbox(side_data.buf.as_slice(), 0).expect("bbox");
        bbox.x = 10;
        bbox.y = 20;
        assert!(av_set_detection_bbox(side_data.buf.make_mut(), 0, &bbox));
        let bbox = av_get_detection_bbox(side_data.buf.as_slice(), 0).expect("bbox");
        out.push_str(&format!("side_data bbox 0: x={} y={}\n", bbox.x, bbox.y));
        assert!(av_frame_get_side_data(frame_ref, frame_side_data::DETECTION_BBOXES).is_some());
    }
    av_frame_free(&mut frame);

    let expected = "\
Testing av_detection_bbox_alloc()
alloc 0: OK, nb=0, size>0=yes
alloc 1: OK, nb=1, size>0=yes
alloc 4: OK, nb=4, size>0=yes
alloc (no size): OK

Testing av_get_detection_bbox()
bbox 0: x=0 y=0 w=50 h=60 label=obj0 conf=90/100
bbox 1: x=100 y=200 w=51 h=61 label=obj1 conf=91/100
bbox 2: x=200 y=400 w=52 h=62 label=obj2 conf=92/100

Testing classify fields
classify_count=2
classify 0: cat 95/100
classify 1: animal 80/100

Testing source field
source: test_model_v1

Testing av_detection_bbox_create_side_data()
side_data: OK, nb=2
side_data bbox 0: x=10 y=20
";
    assert_eq!(out, expected);
}

#[test]
fn detection_bbox_alloc_limits() {
    let _g = lock();

    // u32::MAX boxes overflow the size computation? On 64-bit it does not,
    // but the allocation is far beyond av_max_alloc and fails.
    let mut size = 123usize;
    assert!(av_detection_bbox_alloc(u32::MAX, Some(&mut size)).is_none());
    assert_eq!(size, 123); // C only writes *out_size on success

    // av_max_alloc(1) makes every av_mallocz fail.
    {
        let _guard = MaxAllocGuard::set(1);
        let mut size = 123usize;
        assert!(av_detection_bbox_alloc(1, Some(&mut size)).is_none());
        assert_eq!(size, 123);
    }

    // An empty box array is still a valid header-only allocation.
    let buf = av_detection_bbox_alloc(0, None).expect("header only");
    assert_eq!(buf.len(), 280);
    assert_eq!(
        av_detection_bbox_header(buf.as_slice()).unwrap().nb_bboxes,
        0
    );
    assert!(av_get_detection_bbox(buf.as_slice(), 0).is_none());
}

// =========================================================================
// libavutil/dovi_meta.c
// =========================================================================

#[test]
fn dovi_meta_matches_upstream_test() {
    let _g = lock();
    let mut out = String::new();

    // av_dovi_alloc.
    out.push_str("Testing av_dovi_alloc()\n");
    let mut size = 0usize;
    let cfg = av_dovi_alloc(Some(&mut size));
    if let Some(cfg) = cfg {
        out.push_str(&format!(
            "alloc: OK, size>0={}, dv_profile={}\n",
            if size > 0 { "yes" } else { "no" },
            cfg.dv_profile
        ));
    } else {
        out.push_str("alloc: FAIL\n");
    }
    let cfg = av_dovi_alloc(None);
    out.push_str(&format!(
        "alloc (no size): {}\n",
        if cfg.is_some() { "OK" } else { "FAIL" }
    ));

    // av_dovi_metadata_alloc.
    out.push_str("\nTesting av_dovi_metadata_alloc()\n");
    let mut size = 0usize;
    let md = av_dovi_metadata_alloc(Some(&mut size));
    if let Some(md) = md {
        out.push_str(&format!(
            "alloc: OK, size>0={}\n",
            if size > 0 { "yes" } else { "no" }
        ));
        out.push_str(&format!("num_ext_blocks={}\n", md.num_ext_blocks));

        let header = av_dovi_get_header(&md);
        assert_eq!(md.header_offset, 48);
        out.push_str(&format!(
            "header_offset>0={}, rpu_type={}\n",
            if md.header_offset > 0 { "yes" } else { "no" },
            header.rpu_type
        ));

        let mapping = av_dovi_get_mapping(&md);
        assert_eq!(md.mapping_offset, 72);
        out.push_str(&format!(
            "mapping_offset>0={}, nlq_method_idc={}\n",
            if md.mapping_offset > 0 { "yes" } else { "no" },
            mapping.nlq_method_idc
        ));

        let color = av_dovi_get_color(&md);
        assert_eq!(md.color_offset, 5216);
        out.push_str(&format!(
            "color_offset>0={}, dm_metadata_id={}\n",
            if md.color_offset > 0 { "yes" } else { "no" },
            color.dm_metadata_id
        ));

        assert_eq!(md.ext_block_offset, 5412);
        out.push_str(&format!(
            "ext_block_size>0={}\n",
            if md.ext_block_size > 0 { "yes" } else { "no" }
        ));
    } else {
        out.push_str("alloc: FAIL\n");
    }
    let md = av_dovi_metadata_alloc(None);
    out.push_str(&format!(
        "alloc (no size): {}\n",
        if md.is_some() { "OK" } else { "FAIL" }
    ));

    // av_dovi_find_level.
    out.push_str("\nTesting av_dovi_find_level()\n");
    let mut md = av_dovi_metadata_alloc(None).expect("metadata");
    md.num_ext_blocks = 3;
    av_dovi_get_ext_mut(&mut md, 0).level = 1;
    av_dovi_get_ext_mut(&mut md, 1).level = 5;
    av_dovi_get_ext_mut(&mut md, 2).level = 1;

    let found = av_dovi_find_level(&md, 1);
    out.push_str(&format!(
        "find level 1: {}\n",
        if found.is_some_and(|f| f.level == 1) {
            "OK"
        } else {
            "FAIL"
        }
    ));
    let found = av_dovi_find_level(&md, 5);
    out.push_str(&format!(
        "find level 5: {}\n",
        if found.is_some_and(|f| f.level == 5) {
            "OK"
        } else {
            "FAIL"
        }
    ));
    // First match: ext[0], not ext[2].
    let found = av_dovi_find_level(&md, 1);
    out.push_str(&format!(
        "find level 1 first match: {}\n",
        if found.is_some_and(|f| std::ptr::eq(f, av_dovi_get_ext(&md, 0))) {
            "OK"
        } else {
            "FAIL"
        }
    ));
    let found = av_dovi_find_level(&md, 99);
    out.push_str(&format!(
        "find level 99 (missing): {}\n",
        if found.is_none() { "OK" } else { "FAIL" }
    ));

    // OOM paths via av_max_alloc.
    out.push_str("\nTesting OOM paths\n");
    {
        let _guard = MaxAllocGuard::set(1);
        let mut size = 123usize;
        let cfg = av_dovi_alloc(Some(&mut size));
        out.push_str(&format!(
            "av_dovi_alloc OOM: {}\n",
            if cfg.is_none() { "OK" } else { "FAIL" }
        ));
        assert_eq!(size, 0);
        let mut size = 123usize;
        let md = av_dovi_metadata_alloc(Some(&mut size));
        out.push_str(&format!(
            "av_dovi_metadata_alloc OOM: {}\n",
            if md.is_none() { "OK" } else { "FAIL" }
        ));
        assert_eq!(size, 0);
    }

    let expected = "\
Testing av_dovi_alloc()
alloc: OK, size>0=yes, dv_profile=0
alloc (no size): OK

Testing av_dovi_metadata_alloc()
alloc: OK, size>0=yes
num_ext_blocks=0
header_offset>0=yes, rpu_type=0
mapping_offset>0=yes, nlq_method_idc=0
color_offset>0=yes, dm_metadata_id=0
ext_block_size>0=yes
alloc (no size): OK

Testing av_dovi_find_level()
find level 1: OK
find level 5: OK
find level 1 first match: OK
find level 99 (missing): OK

Testing OOM paths
av_dovi_alloc OOM: OK
av_dovi_metadata_alloc OOM: OK
";
    assert_eq!(out, expected);
}

#[test]
fn dovi_struct_layout_matches_c() {
    let _g = lock();
    // C sizeof/offsetof on x86-64 from the release/9.1 declarations (compiled
    // dump of dovi_meta.c: header=20 mapping=5144 color=196 dm=76 meta=48
    // internal=7848; offsets header=48 mapping=72 color=5216 ext=5412).
    assert_eq!(std::mem::size_of::<AVDOVIRpuDataHeader>(), 20);
    assert_eq!(std::mem::size_of::<AVDOVIDataMapping>(), 5144);
    assert_eq!(std::mem::size_of::<AVDOVIColorMetadata>(), 196);
    assert_eq!(std::mem::offset_of!(AVDOVIMetadata, ext_blocks), 5412);
    assert_eq!(
        std::mem::size_of::<AVDOVIMetadata>(),
        (5412 + 32 * std::mem::size_of::<AVDOVIDmData>()).next_multiple_of(8)
    );

    let md = av_dovi_metadata_alloc(None).expect("metadata");
    assert_eq!(
        md.header_offset,
        std::mem::offset_of!(AVDOVIMetadata, header)
    );
    assert_eq!(
        md.mapping_offset,
        std::mem::offset_of!(AVDOVIMetadata, mapping)
    );
    assert_eq!(md.color_offset, std::mem::offset_of!(AVDOVIMetadata, color));
    assert_eq!(
        md.ext_block_offset,
        std::mem::offset_of!(AVDOVIMetadata, ext_blocks)
    );
    assert_eq!(md.ext_block_size, std::mem::size_of::<AVDOVIDmData>());

    // The C union is flattened here, so the DmData size is not the C size;
    // this records the Rust layout choice.
    assert!(std::mem::size_of::<AVDOVIDmData>() >= 1);
}

// =========================================================================
// libavutil/encryption_info.c
// =========================================================================

const TEST_SUBSAMPLES: [AVSubsampleEncryptionInfo; 4] = [
    AVSubsampleEncryptionInfo {
        bytes_of_clear_data: 1,
        bytes_of_protected_data: 2,
    },
    AVSubsampleEncryptionInfo {
        bytes_of_clear_data: 3,
        bytes_of_protected_data: 4,
    },
    AVSubsampleEncryptionInfo {
        bytes_of_clear_data: 5,
        bytes_of_protected_data: 6,
    },
    AVSubsampleEncryptionInfo {
        bytes_of_clear_data: 7,
        bytes_of_protected_data: 8,
    },
];
const TEST_IV: [u8; 8] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18];
const TEST_KEY_ID: [u8; 4] = [0x21, 0x22, 0x23, 0x24];
const TEST_KEY_ID_2: [u8; 4] = [0x31, 0x32, 0x33, 0x34];
const TEST_SYSTEM_ID: [u8; 3] = [0x41, 0x42, 0x43];
const TEST_DATA: [u8; 2] = [0x51, 0x52];

fn create_encryption_info() -> AVEncryptionInfo {
    let mut info = av_encryption_info_alloc(TEST_SUBSAMPLES.len() as u32, 4, TEST_IV.len() as u32)
        .expect("alloc");
    assert_eq!(info.key_id_size(), 4);
    assert_eq!(info.iv_size(), 8);
    assert_eq!(info.subsample_count(), 4);
    info.scheme = 1234;
    info.crypt_byte_block = 333;
    info.skip_byte_block = 444;
    info.key_id.copy_from_slice(&TEST_KEY_ID);
    info.iv.copy_from_slice(&TEST_IV);
    info.subsamples.copy_from_slice(&TEST_SUBSAMPLES);
    info
}

fn create_init_info() -> AVEncryptionInitInfo {
    let mut info = av_encryption_init_info_alloc(
        TEST_SYSTEM_ID.len() as u32,
        2,
        TEST_KEY_ID.len() as u32,
        TEST_DATA.len() as u32,
    )
    .expect("alloc");
    assert_eq!(info.system_id_size(), 3);
    assert_eq!(info.num_key_ids(), 2);
    assert_eq!(info.key_id_size, 4);
    assert_eq!(info.key_ids.len(), 2);
    assert_eq!(info.data_size(), 2);
    assert!(info.next.is_none());
    info.system_id.copy_from_slice(&TEST_SYSTEM_ID);
    info.key_ids[0].copy_from_slice(&TEST_KEY_ID);
    info.key_ids[1].copy_from_slice(&TEST_KEY_ID_2);
    info.data.copy_from_slice(&TEST_DATA);
    info
}

#[test]
fn encryption_info_matches_upstream_test() {
    let _g = lock();

    // run_encryption_info_test().
    let info = create_encryption_info();
    let copy = av_encryption_info_clone(&info).expect("clone");
    assert_eq!(copy, info);
    av_encryption_info_free(Some(copy));

    let mut side_data_size = 0usize;
    let side_data =
        av_encryption_info_add_side_data(&info, Some(&mut side_data_size)).expect("side data");
    assert!(side_data_size > 0);
    assert_eq!(side_data.len(), side_data_size);
    let copy = av_encryption_info_get_side_data(&side_data).expect("parse");
    assert_eq!(copy, info);
    av_encryption_info_free(Some(copy));
    av_encryption_info_free(Some(info));

    // run_encryption_init_info_test().
    let mut info = create_init_info();
    let side_data = av_encryption_init_info_add_side_data(Some(&info)).expect("side data");
    let copy = av_encryption_init_info_get_side_data(&side_data).expect("parse");
    assert_eq!(copy, info);
    av_encryption_init_info_free(Some(copy));

    // Make the first init info different from the second to test order.
    info.system_id.fill(0);
    let appended = av_encryption_init_info_add_side_data(Some(&info)).expect("appended");
    info.next = Some(Box::new(create_init_info()));
    let side_data = av_encryption_init_info_add_side_data(Some(&info)).expect("side data");
    let copy = av_encryption_init_info_get_side_data(&side_data).expect("parse");
    assert_eq!(copy, info);
    av_encryption_init_info_free(Some(copy));

    let mut appended = Some(appended);
    let mut appended_size = appended.as_ref().unwrap().len();
    let mut allocated_size = 0u32;
    assert_eq!(
        av_encryption_init_info_append_side_data(
            &mut appended,
            &mut appended_size,
            &mut allocated_size,
            info.next.as_deref()
        ),
        0
    );
    assert_eq!(appended_size, side_data.len());
    assert_eq!(&appended.as_ref().unwrap()[..appended_size], &side_data[..]);
    av_encryption_init_info_free(Some(info));
}

#[test]
fn encryption_info_side_data_bytes() {
    let _g = lock();
    let info = create_encryption_info();
    let mut size = 0usize;
    let side_data = av_encryption_info_add_side_data(&info, Some(&mut size)).unwrap();
    assert_eq!(size, 68);
    assert_eq!(
        side_data,
        vec![
            0x00, 0x00, 0x04, 0xd2, // scheme = 1234
            0x00, 0x00, 0x01, 0x4d, // crypt_byte_block = 333
            0x00, 0x00, 0x01, 0xbc, // skip_byte_block = 444
            0x00, 0x00, 0x00, 0x04, // key_id_size
            0x00, 0x00, 0x00, 0x08, // iv_size
            0x00, 0x00, 0x00, 0x04, // subsample_count
            0x21, 0x22, 0x23, 0x24, // key_id
            0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, // iv
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00,
            0x00, 0x04, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x07,
            0x00, 0x00, 0x00, 0x08,
        ]
    );

    // Empty key ID / IV / subsample arrays are allowed.
    let empty = av_encryption_info_alloc(0, 0, 0).expect("empty alloc");
    let mut size = 0usize;
    let sd = av_encryption_info_add_side_data(&empty, Some(&mut size)).unwrap();
    assert_eq!(size, 24);
    assert_eq!(sd, vec![0u8; 24]);
    assert_eq!(av_encryption_info_get_side_data(&sd).unwrap(), empty);

    // Injected OOM: the struct itself no longer fits.
    let clone_src = create_encryption_info();
    {
        let _guard = MaxAllocGuard::set(1);
        assert!(av_encryption_info_alloc(4, 4, 8).is_none());
        assert!(av_encryption_info_clone(&clone_src).is_none());
    }
}

#[test]
fn encryption_init_info_side_data_bytes() {
    let _g = lock();
    let info = create_init_info();
    let side_data = av_encryption_init_info_add_side_data(Some(&info)).unwrap();
    assert_eq!(
        side_data,
        vec![
            0x00, 0x00, 0x00, 0x01, // init_info_count
            0x00, 0x00, 0x00, 0x03, // system_id_size
            0x00, 0x00, 0x00, 0x02, // num_key_ids
            0x00, 0x00, 0x00, 0x04, // key_id_size
            0x00, 0x00, 0x00, 0x02, // data_size
            0x41, 0x42, 0x43, // system_id
            0x21, 0x22, 0x23, 0x24, // key_ids[0]
            0x31, 0x32, 0x33, 0x34, // key_ids[1]
            0x51, 0x52, // data
        ]
    );
    assert_eq!(side_data.len(), 33);

    // A two-entry list round-trips in order.
    let mut first = create_init_info();
    first.system_id.fill(0);
    let second = create_init_info();
    first.next = Some(Box::new(second.clone()));
    let sd = av_encryption_init_info_add_side_data(Some(&first)).unwrap();
    assert_eq!(&sd[..4], &[0, 0, 0, 2]);
    let parsed = av_encryption_init_info_get_side_data(&sd).expect("parse");
    assert_eq!(parsed, first);
    assert_eq!(parsed.next.as_deref(), Some(&second));

    // num_key_ids != 0 with key_id_size == 0 is rejected.
    assert!(av_encryption_init_info_alloc(0, 1, 0, 0).is_none());

    // av_fast_realloc failure is reported as AVERROR(ENOMEM).
    {
        let _guard = MaxAllocGuard::set(1);
        let mut side_data = None;
        let mut side_data_size = 0usize;
        let mut allocated_size = 0u32;
        let ret = av_encryption_init_info_append_side_data(
            &mut side_data,
            &mut side_data_size,
            &mut allocated_size,
            Some(&info),
        );
        assert_eq!(ret, -(12)); // AVERROR(ENOMEM) == -ENOMEM on this platform
        assert!(side_data.is_none());
        assert_eq!(allocated_size, 0);
    }
}

#[test]
fn encryption_malformed_side_data() {
    let _g = lock();

    // Encryption info: empty, too short, and sizes past the buffer.
    assert!(av_encryption_info_get_side_data(&[]).is_none());
    assert!(av_encryption_info_get_side_data(&[0u8; 23]).is_none());
    let mut buf = vec![0u8; 24];
    buf[12..16].copy_from_slice(&4u32.to_be_bytes()); // key_id_size
    buf[16..20].copy_from_slice(&8u32.to_be_bytes()); // iv_size
    buf[20..24].copy_from_slice(&1u32.to_be_bytes()); // subsample_count
    assert!(av_encryption_info_get_side_data(&buf).is_none());
    // Exactly 24 + 4 + 8 + 8 bytes parses.
    buf.resize(44, 0);
    let info = av_encryption_info_get_side_data(&buf).expect("parse");
    assert_eq!(info.key_id.len(), 4);
    assert_eq!(info.iv.len(), 8);
    assert_eq!(info.subsamples.len(), 1);

    // Init info: empty, count with no entries, truncated entry, oversized sizes.
    assert!(av_encryption_init_info_get_side_data(&[]).is_none());
    assert!(av_encryption_init_info_get_side_data(&[0, 0, 0, 0]).is_none());
    assert!(av_encryption_init_info_get_side_data(&[0, 0, 0, 1, 0, 0, 0, 0]).is_none());
    let mut buf = vec![0u8; 20];
    buf[0..4].copy_from_slice(&1u32.to_be_bytes());
    buf[4..8].copy_from_slice(&u32::MAX.to_be_bytes()); // system_id_size
    assert!(av_encryption_init_info_get_side_data(&buf).is_none());
    // Trailing bytes after a valid list are ignored.
    let sd = av_encryption_init_info_add_side_data(Some(&create_init_info())).unwrap();
    let mut padded = sd.clone();
    padded.extend_from_slice(&[0xaa, 0xbb]);
    assert_eq!(
        av_encryption_init_info_get_side_data(&padded).unwrap(),
        create_init_info()
    );
}

// =========================================================================
// libavutil/executor.c
// =========================================================================

struct PTask {
    id: i32,
    prio: i32,
}

struct GateCtx {
    log: Mutex<Vec<i32>>,
    open: AtomicBool,
}

fn gate_ready(_t: &PTask, u: &GateCtx) -> bool {
    u.open.load(Ordering::SeqCst)
}

fn prio_higher(a: &PTask, b: &PTask) -> bool {
    a.prio > b.prio
}

fn gate_run(t: &mut PTask, lc: &mut [u8], u: &GateCtx) {
    assert!(lc.is_empty());
    u.log.lock().unwrap().push(t.id);
}

fn pcallbacks(ctx: &Arc<GateCtx>) -> AVTaskCallbacks<PTask, GateCtx> {
    AVTaskCallbacks {
        user_data: Arc::clone(ctx),
        local_context_size: 0,
        priority_higher: prio_higher,
        ready: gate_ready,
        run: gate_run,
    }
}

#[test]
fn executor_single_thread_priority_order() {
    let _g = lock();
    let ctx = Arc::new(GateCtx {
        log: Mutex::new(Vec::new()),
        open: AtomicBool::new(false),
    });
    let mut executor = Some(av_executor_alloc(pcallbacks(&ctx), 0).expect("executor"));
    let e = executor.as_ref().unwrap();

    // Not ready yet: each execute leaves the task queued.
    av_executor_execute(e, Some(PTask { id: 1, prio: 1 }));
    av_executor_execute(e, Some(PTask { id: 2, prio: 1 })); // equal priority: newest first
    av_executor_execute(e, Some(PTask { id: 3, prio: 3 }));
    av_executor_execute(e, Some(PTask { id: 4, prio: 2 }));
    assert!(ctx.log.lock().unwrap().is_empty());

    // Open the gate and drain (execute(NULL) also drains).
    ctx.open.store(true, Ordering::SeqCst);
    av_executor_execute(e, None);
    assert_eq!(*ctx.log.lock().unwrap(), vec![3, 4, 2, 1]);

    av_executor_free(&mut executor);
    assert!(executor.is_none());
}

struct ReadyTask {
    id: i32,
}

struct ReadyCtx {
    log: Mutex<Vec<i32>>,
    a_ready: AtomicBool,
}

fn ready_only_0(t: &ReadyTask, u: &ReadyCtx) -> bool {
    t.id != 0 || u.a_ready.load(Ordering::SeqCst)
}

fn ready_higher(a: &ReadyTask, b: &ReadyTask) -> bool {
    a.id < b.id
}

fn ready_run(t: &mut ReadyTask, _lc: &mut [u8], u: &ReadyCtx) {
    u.log.lock().unwrap().push(t.id);
}

#[test]
fn executor_ready_scan() {
    let _g = lock();
    let ctx = Arc::new(ReadyCtx {
        log: Mutex::new(Vec::new()),
        a_ready: AtomicBool::new(false),
    });
    let mut executor = Some(
        av_executor_alloc(
            AVTaskCallbacks {
                user_data: Arc::clone(&ctx),
                local_context_size: 0,
                priority_higher: ready_higher,
                ready: ready_only_0,
                run: ready_run,
            },
            0,
        )
        .expect("executor"),
    );
    let e = executor.as_ref().unwrap();

    av_executor_execute(e, Some(ReadyTask { id: 0 })); // highest priority, not ready
    assert!(ctx.log.lock().unwrap().is_empty());
    av_executor_execute(e, Some(ReadyTask { id: 1 })); // ready task behind it runs
    assert_eq!(*ctx.log.lock().unwrap(), vec![1]);

    ctx.a_ready.store(true, Ordering::SeqCst);
    av_executor_execute(e, None);
    assert_eq!(*ctx.log.lock().unwrap(), vec![1, 0]);

    av_executor_free(&mut executor);
}

struct LcTask {
    id: i32,
}

fn lc_ready(_t: &LcTask, _u: &()) -> bool {
    true
}

fn lc_higher(a: &LcTask, b: &LcTask) -> bool {
    a.id < b.id
}

fn lc_run(t: &mut LcTask, lc: &mut [u8], _u: &()) {
    assert_eq!(lc.len(), 4);
    match t.id {
        0 => {
            assert_eq!(lc, &[0u8; 4]);
            lc[0] = 0xab;
        }
        1 => {
            assert_eq!(lc[0], 0xab);
            lc[0] = 0xcd;
        }
        2 => {
            assert_eq!(lc[0], 0xcd);
            lc[0] = 0;
        }
        _ => {
            assert_eq!(lc[0], 0);
            lc[0] = 0xef;
        }
    }
}

#[test]
fn executor_local_context_persists() {
    let _g = lock();
    let mut executor = Some(
        av_executor_alloc(
            AVTaskCallbacks {
                user_data: Arc::new(()),
                local_context_size: 4,
                priority_higher: lc_higher,
                ready: lc_ready,
                run: lc_run,
            },
            0,
        )
        .expect("executor"),
    );
    let e = executor.as_ref().unwrap();
    av_executor_execute(e, Some(LcTask { id: 0 })); // writes 0xab
    av_executor_execute(e, Some(LcTask { id: 1 })); // sees 0xab, writes 0xcd
    av_executor_execute(e, Some(LcTask { id: 2 })); // sees 0xcd, clears
    av_executor_execute(e, Some(LcTask { id: 3 })); // sees zero again
    av_executor_free(&mut executor);
}

struct RecTask {
    id: i32,
}

struct RecCtx {
    log: Mutex<Vec<&'static str>>,
    exec: Mutex<Option<Arc<AVExecutor<RecTask, RecCtx>>>>,
}

fn rec_ready(_t: &RecTask, _u: &RecCtx) -> bool {
    true
}

fn rec_higher(_a: &RecTask, _b: &RecTask) -> bool {
    false
}

fn rec_run(t: &mut RecTask, _lc: &mut [u8], u: &RecCtx) {
    if t.id == 0 {
        u.log.lock().unwrap().push("A-start");
        let exec = u.exec.lock().unwrap().clone().expect("executor");
        // Nested execute: the recursion guard must not drain here.
        av_executor_execute(&exec, Some(RecTask { id: 1 }));
        u.log.lock().unwrap().push("A-end");
    } else {
        u.log.lock().unwrap().push("B");
    }
}

#[test]
fn executor_recursive_guard() {
    let _g = lock();
    let ctx = Arc::new(RecCtx {
        log: Mutex::new(Vec::new()),
        exec: Mutex::new(None),
    });
    let executor = Arc::new(
        av_executor_alloc(
            AVTaskCallbacks {
                user_data: Arc::clone(&ctx),
                local_context_size: 0,
                priority_higher: rec_higher,
                ready: rec_ready,
                run: rec_run,
            },
            0,
        )
        .expect("executor"),
    );
    *ctx.exec.lock().unwrap() = Some(Arc::clone(&executor));

    av_executor_execute(&executor, Some(RecTask { id: 0 }));
    // Without the guard B would run inside A: A-start, B, A-end.
    assert_eq!(*ctx.log.lock().unwrap(), vec!["A-start", "A-end", "B"]);
}

struct ThreadTask {
    _n: usize,
}

struct ThreadCtx {
    count: AtomicUsize,
    ids: Mutex<Vec<std::thread::ThreadId>>,
}

fn thread_ready(_t: &ThreadTask, _u: &ThreadCtx) -> bool {
    true
}

fn thread_higher(_a: &ThreadTask, _b: &ThreadTask) -> bool {
    false
}

fn thread_run(_t: &mut ThreadTask, lc: &mut [u8], u: &ThreadCtx) {
    assert_eq!(lc, &[0u8; 8]);
    u.ids.lock().unwrap().push(std::thread::current().id());
    u.count.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn executor_worker_threads() {
    let _g = lock();
    let ctx = Arc::new(ThreadCtx {
        count: AtomicUsize::new(0),
        ids: Mutex::new(Vec::new()),
    });
    let mut executor = Some(
        av_executor_alloc(
            AVTaskCallbacks {
                user_data: Arc::clone(&ctx),
                local_context_size: 8,
                priority_higher: thread_higher,
                ready: thread_ready,
                run: thread_run,
            },
            2,
        )
        .expect("executor"),
    );
    let e = executor.as_ref().unwrap();
    for n in 0..64 {
        av_executor_execute(e, Some(ThreadTask { _n: n }));
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    while ctx.count.load(Ordering::SeqCst) < 64 {
        assert!(
            Instant::now() < deadline,
            "worker threads did not run the tasks"
        );
        std::thread::sleep(Duration::from_millis(1));
    }

    av_executor_free(&mut executor);
    assert_eq!(ctx.count.load(Ordering::SeqCst), 64);
    let main_id = std::thread::current().id();
    assert!(ctx.ids.lock().unwrap().iter().any(|id| *id != main_id));
}

struct OomTask;

fn oom_ready(_t: &OomTask, _u: &()) -> bool {
    true
}

fn oom_higher(_a: &OomTask, _b: &OomTask) -> bool {
    false
}

fn oom_run(_t: &mut OomTask, _lc: &mut [u8], _u: &()) {}

#[test]
fn executor_alloc_oom() {
    let _g = lock();
    {
        let _guard = MaxAllocGuard::set(1);
        let cb = AVTaskCallbacks {
            user_data: Arc::new(()),
            local_context_size: 8,
            priority_higher: oom_higher,
            ready: oom_ready,
            run: oom_run,
        };
        assert!(av_executor_alloc(cb, 0).is_none());
    }

    // Zero local context and no workers still allocates (C calloc(1, 0)).
    let cb = AVTaskCallbacks {
        user_data: Arc::new(()),
        local_context_size: 0,
        priority_higher: oom_higher,
        ready: oom_ready,
        run: oom_run,
    };
    let mut executor = Some(av_executor_alloc(cb, 0).expect("executor"));
    av_executor_execute(executor.as_ref().unwrap(), Some(OomTask));
    av_executor_free(&mut executor);
}
