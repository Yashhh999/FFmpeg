//! `libavutil/encryption_info.c` + `encryption_info.h` (release/9.1) port:
//! CENC encryption metadata side data.
//!
//! API mapping vs the C header:
//! * `AVEncryptionInfo` keeps the C scalar fields; the C pointer+size pairs
//!   become `Vec`s (`key_id` / `iv` / `subsamples`), with
//!   `key_id_size()` / `iv_size()` / `subsample_count()` accessors.
//! * `AVEncryptionInitInfo` keeps `key_id_size` and turns the C `next`
//!   pointer into `Option<Box<...>>` and `key_ids` into `Vec<Vec<u8>>`.
//! * `av_encryption_info_get_side_data(buffer, size)` takes a slice;
//!   `av_encryption_info_add_side_data()` returns the bytes (`Option<Vec<u8>>`)
//!   and writes the size out-parameter.
//! * `av_encryption_init_info_append_side_data()` is the literal C signature:
//!   `uint8_t **side_data` is `&mut Option<Vec<u8>>`, plus the size and
//!   allocated-size in/out parameters, and the `AVERROR` code is returned.
//! * `*_free()` consume the value (Rust drops the allocation).

use crate::error::averror;
use crate::mem::{EINVAL, ENOMEM, av_calloc, av_fast_realloc, av_mallocz, av_max_alloc_get};

/// `AVSubsampleEncryptionInfo` (encryption_info.h).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVSubsampleEncryptionInfo {
    /// The number of bytes that are clear.
    pub bytes_of_clear_data: u32,
    /// The number of bytes that are protected.
    pub bytes_of_protected_data: u32,
}

/// `AVEncryptionInfo` (encryption_info.h): per-packet CENC information.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVEncryptionInfo {
    /// FourCC encryption scheme, big-endian byte order.
    pub scheme: u32,
    /// Number of 16-byte blocks encrypted (pattern encryption).
    pub crypt_byte_block: u32,
    /// Number of 16-byte blocks clear (pattern encryption).
    pub skip_byte_block: u32,
    /// Key ID bytes.
    pub key_id: Vec<u8>,
    /// Initialization vector bytes.
    pub iv: Vec<u8>,
    /// Per-subsample clear/protected byte counts.
    pub subsamples: Vec<AVSubsampleEncryptionInfo>,
}

impl AVEncryptionInfo {
    /// C `key_id_size`.
    #[must_use]
    pub fn key_id_size(&self) -> u32 {
        self.key_id.len() as u32
    }
    /// C `iv_size`.
    #[must_use]
    pub fn iv_size(&self) -> u32 {
        self.iv.len() as u32
    }
    /// C `subsample_count`.
    #[must_use]
    pub fn subsample_count(&self) -> u32 {
        self.subsamples.len() as u32
    }
}

/// `AVEncryptionInitInfo` (encryption_info.h): key-system initialization
/// data, linked list via [`AVEncryptionInitInfo::next`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVEncryptionInitInfo {
    /// Unique identifier for the key system.
    pub system_id: Vec<u8>,
    /// Key IDs this initialization data is for.
    pub key_ids: Vec<Vec<u8>>,
    /// Bytes in each key ID.
    pub key_id_size: u32,
    /// Key-system specific initialization data.
    pub data: Vec<u8>,
    /// Optional next initialization info in the list.
    pub next: Option<Box<AVEncryptionInitInfo>>,
}

impl AVEncryptionInitInfo {
    /// C `system_id_size`.
    #[must_use]
    pub fn system_id_size(&self) -> u32 {
        self.system_id.len() as u32
    }
    /// C `num_key_ids`.
    #[must_use]
    pub fn num_key_ids(&self) -> u32 {
        self.key_ids.len() as u32
    }
    /// C `data_size`.
    #[must_use]
    pub fn data_size(&self) -> u32 {
        self.data.len() as u32
    }
}

fn rb32(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes(buf[off..off + 4].try_into().expect("4 bytes"))
}

fn wb32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_be_bytes());
}

/// `av_encryption_info_alloc()`.
pub fn av_encryption_info_alloc(
    subsample_count: u32,
    key_id_size: u32,
    iv_size: u32,
) -> Option<AVEncryptionInfo> {
    // info = av_mallocz(sizeof(*info)).
    if av_max_alloc_get() < std::mem::size_of::<AVEncryptionInfo>() {
        return None;
    }
    let key_id = av_mallocz(key_id_size as usize)?;
    let iv = av_mallocz(iv_size as usize)?;
    let subsamples = if subsample_count > 0 {
        let _gate = av_calloc(
            subsample_count as usize,
            std::mem::size_of::<AVSubsampleEncryptionInfo>(),
        )?;
        vec![AVSubsampleEncryptionInfo::default(); subsample_count as usize]
    } else {
        Vec::new()
    };
    Some(AVEncryptionInfo {
        scheme: 0,
        crypt_byte_block: 0,
        skip_byte_block: 0,
        key_id,
        iv,
        subsamples,
    })
}

/// `av_encryption_info_clone()`.
pub fn av_encryption_info_clone(info: &AVEncryptionInfo) -> Option<AVEncryptionInfo> {
    let mut ret =
        av_encryption_info_alloc(info.subsample_count(), info.key_id_size(), info.iv_size())?;
    ret.scheme = info.scheme;
    ret.crypt_byte_block = info.crypt_byte_block;
    ret.skip_byte_block = info.skip_byte_block;
    ret.key_id.clone_from(&info.key_id);
    ret.iv.clone_from(&info.iv);
    ret.subsamples.clone_from(&info.subsamples);
    Some(ret)
}

/// `av_encryption_info_free()`: consumes the value.
pub fn av_encryption_info_free(info: Option<AVEncryptionInfo>) {
    drop(info);
}

/// `av_encryption_info_get_side_data()`.
pub fn av_encryption_info_get_side_data(buffer: &[u8]) -> Option<AVEncryptionInfo> {
    const FF_ENCRYPTION_INFO_EXTRA: u64 = 24;
    if buffer.len() < FF_ENCRYPTION_INFO_EXTRA as usize {
        return None;
    }
    let key_id_size = u64::from(rb32(buffer, 12));
    let iv_size = u64::from(rb32(buffer, 16));
    let subsample_count = u64::from(rb32(buffer, 20));

    if (buffer.len() as u64)
        < FF_ENCRYPTION_INFO_EXTRA + key_id_size + iv_size + subsample_count * 8
    {
        return None;
    }

    let mut info =
        av_encryption_info_alloc(subsample_count as u32, key_id_size as u32, iv_size as u32)?;
    info.scheme = rb32(buffer, 0);
    info.crypt_byte_block = rb32(buffer, 4);
    info.skip_byte_block = rb32(buffer, 8);
    let key_id_len = info.key_id.len();
    let iv_len = info.iv.len();
    info.key_id.copy_from_slice(&buffer[24..24 + key_id_len]);
    info.iv
        .copy_from_slice(&buffer[24 + key_id_len..24 + key_id_len + iv_len]);

    let mut pos = 24 + key_id_len + iv_len;
    for subsample in &mut info.subsamples {
        subsample.bytes_of_clear_data = rb32(buffer, pos);
        subsample.bytes_of_protected_data = rb32(buffer, pos + 4);
        pos += 8;
    }
    Some(info)
}

/// `av_encryption_info_add_side_data()`.
pub fn av_encryption_info_add_side_data(
    info: &AVEncryptionInfo,
    mut size: Option<&mut usize>,
) -> Option<Vec<u8>> {
    const FF_ENCRYPTION_INFO_EXTRA: u32 = 24;
    let key_id_size = info.key_id_size();
    let iv_size = info.iv_size();
    let subsample_count = info.subsample_count();

    if u32::MAX - FF_ENCRYPTION_INFO_EXTRA < key_id_size
        || u32::MAX - FF_ENCRYPTION_INFO_EXTRA - key_id_size < iv_size
        || (u32::MAX - FF_ENCRYPTION_INFO_EXTRA - key_id_size - iv_size) / 8 < subsample_count
    {
        return None;
    }

    let total = FF_ENCRYPTION_INFO_EXTRA as usize
        + key_id_size as usize
        + iv_size as usize
        + subsample_count as usize * 8;
    if let Some(size_out) = size.as_mut() {
        **size_out = total;
    }
    let mut buffer = av_mallocz(total)?;

    wb32(&mut buffer, 0, info.scheme);
    wb32(&mut buffer, 4, info.crypt_byte_block);
    wb32(&mut buffer, 8, info.skip_byte_block);
    wb32(&mut buffer, 12, key_id_size);
    wb32(&mut buffer, 16, iv_size);
    wb32(&mut buffer, 20, subsample_count);
    let mut cur = 24;
    buffer[cur..cur + key_id_size as usize].copy_from_slice(&info.key_id);
    cur += key_id_size as usize;
    buffer[cur..cur + iv_size as usize].copy_from_slice(&info.iv);
    cur += iv_size as usize;
    for subsample in &info.subsamples {
        wb32(&mut buffer, cur, subsample.bytes_of_clear_data);
        wb32(&mut buffer, cur + 4, subsample.bytes_of_protected_data);
        cur += 8;
    }
    Some(buffer)
}

/// `av_encryption_init_info_alloc()`.
pub fn av_encryption_init_info_alloc(
    system_id_size: u32,
    num_key_ids: u32,
    key_id_size: u32,
    data_size: u32,
) -> Option<AVEncryptionInitInfo> {
    if num_key_ids != 0 && key_id_size == 0 {
        return None;
    }
    if av_max_alloc_get() < std::mem::size_of::<AVEncryptionInitInfo>() {
        return None;
    }
    let system_id = av_mallocz(system_id_size as usize)?;
    let data = av_mallocz(data_size as usize)?;
    let mut key_ids = Vec::new();
    if key_id_size != 0 {
        for _ in 0..num_key_ids {
            key_ids.push(av_mallocz(key_id_size as usize)?);
        }
    }
    Some(AVEncryptionInitInfo {
        system_id,
        key_ids,
        key_id_size,
        data,
        next: None,
    })
}

/// `av_encryption_init_info_free()`: consumes the whole list.
pub fn av_encryption_init_info_free(info: Option<AVEncryptionInitInfo>) {
    drop(info);
}

/// `av_encryption_init_info_get_side_data()`.
pub fn av_encryption_init_info_get_side_data(side_data: &[u8]) -> Option<AVEncryptionInitInfo> {
    const FF_ENCRYPTION_INIT_INFO_EXTRA: u64 = 16;
    if side_data.len() < 4 {
        return None;
    }
    let init_info_count = u64::from(rb32(side_data, 0));
    let mut pos = 4usize;
    let mut list: Vec<AVEncryptionInitInfo> = Vec::new();
    for _ in 0..init_info_count {
        let remaining = side_data.len() - pos;
        if (remaining as u64) < FF_ENCRYPTION_INIT_INFO_EXTRA {
            return None;
        }
        let system_id_size = u64::from(rb32(side_data, pos));
        let num_key_ids = u64::from(rb32(side_data, pos + 4));
        let key_id_size = u64::from(rb32(side_data, pos + 8));
        let data_size = u64::from(rb32(side_data, pos + 12));

        // UINT32_MAX + UINT32_MAX + UINT32_MAX * UINT32_MAX == UINT64_MAX.
        if (remaining as u64) - FF_ENCRYPTION_INIT_INFO_EXTRA
            < system_id_size + data_size + num_key_ids * key_id_size
        {
            return None;
        }
        pos += FF_ENCRYPTION_INIT_INFO_EXTRA as usize;

        // C truncates these uint64_t values to the uint32_t parameters; sizes
        // above UINT32_MAX are rejected here instead of wrapping (a >4 GiB
        // side-data buffer is the only way to reach that).
        let info = av_encryption_init_info_alloc(
            system_id_size.try_into().ok()?,
            num_key_ids.try_into().ok()?,
            key_id_size.try_into().ok()?,
            data_size.try_into().ok()?,
        )?;

        let system_id_size = system_id_size as usize;
        let key_id_size = key_id_size as usize;
        let data_size = data_size as usize;
        let mut info = info;
        info.system_id
            .copy_from_slice(&side_data[pos..pos + system_id_size]);
        pos += system_id_size;
        for key_id in &mut info.key_ids {
            key_id.copy_from_slice(&side_data[pos..pos + key_id_size]);
            pos += key_id_size;
        }
        info.data.copy_from_slice(&side_data[pos..pos + data_size]);
        pos += data_size;
        list.push(info);
    }

    // Link the parsed entries into the C list order.
    let mut head: Option<Box<AVEncryptionInitInfo>> = None;
    for mut info in list.into_iter().rev() {
        info.next = head;
        head = Some(Box::new(info));
    }
    head.map(|b| *b)
}

/// `av_encryption_init_info_append_side_data()`: append `info` to an existing
/// side-data buffer, growing it with `av_fast_realloc()`.
///
/// `side_data` is the C `uint8_t **` (NULL = `None`), `side_data_size` the
/// logical size, `allocated_size` the `av_fast_realloc()` capacity. Returns 0
/// or a negative `AVERROR`; on failure nothing is changed.
pub fn av_encryption_init_info_append_side_data(
    side_data: &mut Option<Vec<u8>>,
    side_data_size: &mut usize,
    allocated_size: &mut u32,
    info: Option<&AVEncryptionInitInfo>,
) -> i32 {
    const FF_ENCRYPTION_INIT_INFO_EXTRA: u64 = 16;
    let mut init_info_count = side_data.as_ref().map_or(0, |sd| u64::from(rb32(sd, 0)));
    let old_side_data_size: usize = if side_data.is_some() {
        *side_data_size
    } else {
        4
    };
    let mut new_side_data_size = old_side_data_size as u64;

    let mut cur_info = info;
    while let Some(cur) = cur_info {
        new_side_data_size +=
            FF_ENCRYPTION_INIT_INFO_EXTRA + cur.system_id_size() as u64 + cur.data_size() as u64;
        if init_info_count == u64::from(u32::MAX) || new_side_data_size > u64::from(u32::MAX) {
            return averror(EINVAL);
        }
        init_info_count += 1;

        if cur.num_key_ids() != 0 {
            new_side_data_size += u64::from(cur.num_key_ids()) * u64::from(cur.key_id_size);
            if new_side_data_size > u64::from(u32::MAX) {
                return averror(EINVAL);
            }
        }
        cur_info = cur.next.as_deref();
    }

    // av_fast_realloc() consumes its buffer in this crate's memory model; the
    // known failure condition (max_alloc_size) is checked first so the C
    // guarantee "on failure *side_data is unchanged" holds for it.
    if new_side_data_size as usize > av_max_alloc_get().min(u32::MAX as usize) {
        *allocated_size = 0;
        return averror(ENOMEM);
    }
    let Some(mut buffer) = av_fast_realloc(
        side_data.take(),
        allocated_size,
        new_side_data_size as usize,
    ) else {
        return averror(ENOMEM);
    };

    wb32(&mut buffer, 0, init_info_count as u32);
    let mut cur_offset = old_side_data_size;
    let mut cur_info = info;
    while let Some(cur) = cur_info {
        wb32(&mut buffer, cur_offset, cur.system_id_size());
        wb32(&mut buffer, cur_offset + 4, cur.num_key_ids());
        wb32(&mut buffer, cur_offset + 8, cur.key_id_size);
        wb32(&mut buffer, cur_offset + 12, cur.data_size());
        cur_offset += FF_ENCRYPTION_INIT_INFO_EXTRA as usize;

        let n = cur.system_id.len();
        buffer[cur_offset..cur_offset + n].copy_from_slice(&cur.system_id);
        cur_offset += n;
        for key_id in &cur.key_ids {
            buffer[cur_offset..cur_offset + key_id.len()].copy_from_slice(key_id);
            cur_offset += key_id.len();
        }
        if cur.data_size() > 0 {
            let n = cur.data.len();
            buffer[cur_offset..cur_offset + n].copy_from_slice(&cur.data);
            cur_offset += n;
        }
        cur_info = cur.next.as_deref();
    }

    *side_data = Some(buffer);
    *side_data_size = new_side_data_size as usize;
    0
}

/// `av_encryption_init_info_add_side_data()`.
///
/// The returned `Vec` is truncated to the logical side-data size (C returns
/// the possibly larger `av_fast_realloc()` block plus a size out-parameter).
pub fn av_encryption_init_info_add_side_data(
    info: Option<&AVEncryptionInitInfo>,
) -> Option<Vec<u8>> {
    let mut side_data = None;
    let mut allocated_size = 0u32;
    let mut side_data_size = 0usize;
    let ret = av_encryption_init_info_append_side_data(
        &mut side_data,
        &mut side_data_size,
        &mut allocated_size,
        info,
    );
    if ret < 0 {
        return None;
    }
    let mut side_data = side_data?;
    side_data.truncate(side_data_size);
    Some(side_data)
}
