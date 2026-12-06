//! The decoded-result store: the bytes a BCPack request with a file source
//! decoded to, kept across runs so that the same request again is a read
//! of the store and a copy, with no inflate and no BCPack decode.
//!
//! An entry is keyed by what decides its bytes: the file as the title
//! opened it (its path, size and modification time), the source offset and
//! size, the size between the zlib and BCPack stages (with zlib), the
//! options' decoding bits and the destination size. A request from a
//! memory source is never served, and a decode that failed is never
//! stored.
//!
//! Two files in `dstorage` of the cache: `data.bin`, records appended one
//! after another (magic, path length, key, path, decoded bytes), and
//! `index.bin`, one fixed record per entry (key, where its data record
//! starts, its lengths, the decoded bytes' CRC-32, the record's own CRC-32),
//! written after the data record. Both start with the store's identity: a
//! magic and the BLAKE3 of the store's format, the BCPack decoder's source
//! and tables, and this module's sources; another identity empties both.
//! At the start the index is read whole: a record whose CRC fails or that
//! points past the data is ignored, a torn record at the end and data no
//! record names (a run killed while writing) are cut off. A hit reads the
//! record and checks its magic, key, path and CRC before it is served; one
//! that fails is dropped from the index and decoded again.
//!
//! Entries are written by one thread from a queue of at most 64 MiB of
//! decoded bytes; a result that does not fit is not stored (counted). The
//! store stops taking entries at `LARP_DSTORAGE_CACHE_GB` of data
//! (256 by default).

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::hash::{BuildHasherDefault, Hasher};
use std::os::windows::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};

use super::{BCPACK, MEMORY_SOURCE, Request, ZLIB};

/// `LARP_DSTORAGE_CACHE_CHECK=1`, diagnostics builds: a hit is decoded
/// as well and the two compared.
pub(crate) fn check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *CHECK.get_or_init(|| std::env::var_os("LARP_DSTORAGE_CACHE_CHECK").is_some_and(|v| v == "1"))
}

const MAGIC: &[u8; 16] = b"larp dstorage\0\0\0";
/// The layout of the two files.
const FORMAT: u32 = 1;
/// Magic and identity.
const HEADER: u64 = 48;
const KEY: usize = 48;
/// Key, data offset, path length, decoded length, decoded CRC, own CRC.
const INDEX_RECORD: usize = KEY + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"LDSR");
/// Magic, path length, key.
const RECORD_HEAD: usize = 4 + 4 + KEY;
/// Decoded bytes waiting for the writer.
const QUEUE_BYTES: u64 = 64 << 20;
const DEFAULT_CAP_GB: u64 = 256;
/// Maximum retained thread-local record buffer size in [`Wanted::read`].
const MAX_RETAINED_RECORD: usize = 4 << 20;

/// Non-cryptographic hasher for `u64` FNV keys in [`Store::index`].
#[derive(Default)]
struct U64Hasher(u64);

impl Hasher for U64Hasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u64(&mut self, x: u64) {
        let h = (self.0 ^ x ^ (x >> 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 29);
    }
}

type IndexMap = HashMap<u64, Loc, BuildHasherDefault<U64Hasher>>;

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;

/// Not opened yet, being read, serving, or failed to open (nothing served
/// or stored).
const OFF: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
static STATE: AtomicU8 = AtomicU8::new(OFF);
/// Cleared when a write fails or the cap is reached: nothing more is stored.
static WRITING: AtomicBool = AtomicBool::new(true);
static FULL: AtomicBool = AtomicBool::new(false);
static PENDING: AtomicU64 = AtomicU64::new(0);

// Counts since the last report (the last two are the store's size).
static HITS: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static BAD: AtomicU64 = AtomicU64::new(0);
static MEMORY: AtomicU64 = AtomicU64::new(0);
static UNREADY: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_FILE: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);
static STORED_BYTES: AtomicU64 = AtomicU64::new(0);
static DUPLICATES: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static OVER_CAP: AtomicU64 = AtomicU64::new(0);
static CHECKED: AtomicU64 = AtomicU64::new(0);
static DIFFERENT: AtomicU64 = AtomicU64::new(0);
static ENTRIES: AtomicU64 = AtomicU64::new(0);
static DATA_END: AtomicU64 = AtomicU64::new(0);

struct Store {
    data: PathBuf,
    cap: u64,
    /// By the hash of the key: where the entry's data record is.
    index: RwLock<IndexMap>,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Loc {
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }
}

struct Entry {
    key: Key,
    path: Box<str>,
    bytes: Kept,
}

static STORE: OnceLock<Store> = OnceLock::new();

/// Keeps decoded results in `dir` (a folder of the cache) across runs. The
/// store is read on a thread of its own; until it is, nothing is served.
pub(crate) fn open(dir: PathBuf) {
    let cap = std::env::var("LARP_DSTORAGE_CACHE_GB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GB)
        << 30;
    let store = Store {
        data: dir.join("data.bin"),
        cap,
        index: RwLock::new(IndexMap::default()),
        queue: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    };
    if STORE.set(store).is_err() {
        return;
    }
    STATE.store(LOADING, Relaxed);
    let started = std::thread::Builder::new()
        .name("dstorage store".into())
        .spawn(move || {
            let Some(store) = STORE.get() else { return };
            match load(store, &dir) {
                Ok(files) => {
                    STATE.store(READY, Relaxed);
                    write(store, files);
                }
                Err(error) => {
                    STATE.store(FAILED, Relaxed);
                    tracing::warn!(dir = %dir.display(), %error, "dstorage store: cannot be opened; nothing is stored or served");
                }
            }
        });
    if started.is_err() {
        STATE.store(FAILED, Relaxed);
    }
}

/// The store's identity: its format and the decoder (its source and
/// tables), which fix an entry's bytes. A change to what a key means or
/// to the stages before the decoder (`super::unpacked_source`) raises
/// [`FORMAT`].
fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&FORMAT.to_le_bytes());
    for part in larp_formats::bcpack::IDENTITY {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    // the A/B switch changes what the decoder writes for BC7
    hash.update(&[u8::from(larp_formats::bcpack::old_bc7_reading())]);
    *hash.finalize().as_bytes()
}

/// The open data and index files and where each ends.
struct Files {
    data: std::fs::File,
    index: std::fs::File,
    data_end: u64,
    index_end: u64,
}

fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match file.seek_read(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

/// Opens the two files (emptied if another identity made them) and reads
/// the index.
fn load(store: &Store, dir: &Path) -> std::io::Result<Files> {
    let open = |name: &str| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            // A second process does not write the same store.
            .share_mode(FILE_SHARE_READ)
            .open(dir.join(name))
    };
    let (data, index) = (open("data.bin")?, open("index.bin")?);
    let mut header = [0u8; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&identity());
    let ours = |file: &std::fs::File| {
        let mut found = [0u8; HEADER as usize];
        read_all_at(file, &mut found, 0).is_ok() && found == header
    };
    if !(ours(&data) && ours(&index)) {
        let had = data.metadata()?.len();
        data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&data, &header, 0)?;
        write_all_at(&index, &header, 0)?;
        tracing::info!(
            dir = %dir.display(),
            emptied_mb = had >> 20,
            "dstorage store: new (another decoder, format or none before)"
        );
        return Ok(Files {
            data,
            index,
            data_end: HEADER,
            index_end: HEADER,
        });
    }
    let data_len = data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = (index_len - HEADER) as usize / INDEX_RECORD;
    let mut records = vec![0u8; whole * INDEX_RECORD];
    read_all_at(&index, &mut records, HEADER)?;
    let mut map = IndexMap::with_capacity_and_hasher(whole, Default::default());
    let (mut data_end, mut bad) = (HEADER, 0u64);
    for record in records.chunks_exact(INDEX_RECORD) {
        let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default());
        let own = word(INDEX_RECORD - 4);
        let loc = Loc {
            offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
            path_len: word(KEY + 8),
            len: word(KEY + 12),
            crc: word(KEY + 16),
        };
        if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
            || loc.offset < HEADER
            || loc.offset.saturating_add(loc.record_len()) > data_len
        {
            bad += 1;
            continue;
        }
        let key = Key(record[..KEY].try_into().unwrap_or([0; KEY]));
        // A later record of a key (one stored again after a bad read) wins.
        map.insert(key.hash(), loc);
        data_end = data_end.max(loc.offset + loc.record_len());
    }
    let index_end = HEADER + (whole * INDEX_RECORD) as u64;
    if index_len > index_end {
        index.set_len(index_end)?;
    }
    if data_len > data_end {
        data.set_len(data_end)?;
    }
    ENTRIES.store(map.len() as u64, Relaxed);
    DATA_END.store(data_end, Relaxed);
    tracing::info!(
        dir = %dir.display(),
        entries = map.len(),
        mb = data_end >> 20,
        cap_gb = store.cap >> 30,
        bad_records = bad,
        torn_index_bytes = index_len - index_end,
        unindexed_data_bytes = data_len - data_end,
        "dstorage store: read"
    );
    *store.index.write().unwrap_or_else(|e| e.into_inner()) = map;
    Ok(Files {
        data,
        index,
        data_end,
        index_end,
    })
}

/// The writer: appends each queued entry not already stored, data record
/// first, then its index record, then makes it visible.
fn write(store: &Store, mut files: Files) {
    loop {
        let entry = {
            let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match queue.pop_front() {
                    Some(entry) => break entry,
                    None => queue = store.wake.wait(queue).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let hash = entry.key.hash();
        if store.index.read().unwrap_or_else(|e| e.into_inner()).contains_key(&hash) {
            DUPLICATES.fetch_add(1, Relaxed);
            continue;
        }
        let bytes = &entry.bytes.0;
        let loc = Loc {
            offset: files.data_end,
            path_len: entry.path.len() as u32,
            len: bytes.len() as u32,
            crc: zlib_rs::crc32::crc32(0, bytes),
        };
        if files.data_end + loc.record_len() > store.cap {
            if !FULL.swap(true, Relaxed) {
                tracing::debug!(
                    cap_gb = store.cap >> 30,
                    "dstorage store: full (LARP_DSTORAGE_CACHE_GB); nothing more is stored"
                );
            }
            OVER_CAP.fetch_add(1, Relaxed);
            continue;
        }
        let mut head = Vec::with_capacity(RECORD_HEAD + entry.path.len());
        head.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
        head.extend_from_slice(&loc.path_len.to_le_bytes());
        head.extend_from_slice(&entry.key.0);
        head.extend_from_slice(entry.path.as_bytes());
        let mut record = Vec::with_capacity(INDEX_RECORD);
        record.extend_from_slice(&entry.key.0);
        record.extend_from_slice(&loc.offset.to_le_bytes());
        for word in [loc.path_len, loc.len, loc.crc] {
            record.extend_from_slice(&word.to_le_bytes());
        }
        record.extend_from_slice(&zlib_rs::crc32::crc32(0, &record).to_le_bytes());
        let written = write_all_at(&files.data, &head, loc.offset)
            .and_then(|()| write_all_at(&files.data, bytes, loc.offset + head.len() as u64))
            .and_then(|()| write_all_at(&files.index, &record, files.index_end));
        if let Err(error) = written {
            WRITING.store(false, Relaxed);
            tracing::warn!(%error, "dstorage store: a write failed; nothing more is stored in this run");
            store.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
            continue;
        }
        files.data_end += loc.record_len();
        files.index_end += INDEX_RECORD as u64;
        let entries = {
            let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
            index.insert(hash, loc);
            index.len()
        };
        STORED.fetch_add(1, Relaxed);
        STORED_BYTES.fetch_add(u64::from(loc.len), Relaxed);
        ENTRIES.store(entries as u64, Relaxed);
        DATA_END.store(files.data_end, Relaxed);
    }
}

/// A file the title opened, as the store tells it apart: its path as the
/// title gave it (lower case), its size and its modification time.
pub(crate) struct FileId {
    path: Box<str>,
    path_hash: u64,
    size: u64,
    time: u64,
}

impl FileId {
    pub(crate) fn of(path: &str, file: &std::fs::File) -> Option<FileId> {
        let meta = file.metadata().ok()?;
        let path: Box<str> = path.to_lowercase().into();
        Some(FileId {
            path_hash: fnv(path.as_bytes()),
            path,
            size: meta.file_size(),
            time: meta.last_write_time(),
        })
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// What decides a request's decoded bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Key([u8; KEY]);

impl Key {
    fn of(file: &FileId, request: &Request) -> Key {
        let mut key = [0u8; KEY];
        let decoding = request.options & (ZLIB | BCPACK);
        let intermediate = if decoding & ZLIB != 0 { request.intermediate_size } else { 0 };
        let words = [file.path_hash, file.size, file.time, request.offset];
        for (i, w) in words.iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let small = [request.source_size, intermediate, request.destination_size, decoding as u32];
        for (i, w) in small.iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Key(key)
    }

    fn hash(&self) -> u64 {
        fnv(&self.0)
    }
}

/// A request the store could serve or keep.
pub(crate) struct Wanted<'a> {
    key: Key,
    file: &'a FileId,
}

/// The store's interest in a request: a BCPack request (with or without
/// zlib) from a file the store can tell apart, while the store is open.
/// zlib alone is not stored: its inflate is a small part of the requests'
/// time, and a hit would read more bytes than the source it saves.
pub(crate) fn wanted<'a>(request: &Request, file: Option<&'a FileId>) -> Option<Wanted<'a>> {
    if request.options & BCPACK == 0 {
        return None;
    }
    match STATE.load(Relaxed) {
        LOADING | READY => {}
        _ => return None,
    }
    if request.options & MEMORY_SOURCE != 0 {
        MEMORY.fetch_add(1, Relaxed);
        return None;
    }
    let Some(file) = file else {
        UNKNOWN_FILE.fetch_add(1, Relaxed);
        return None;
    };
    Some(Wanted {
        key: Key::of(file, request),
        file,
    })
}

thread_local! {
    static RECORD_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_record_scratch(len: usize) -> Vec<u8> {
    let mut record = RECORD_SCRATCH
        .try_with(|cell| cell.try_borrow_mut().map(|mut b| std::mem::take(&mut *b)).unwrap_or_default())
        .unwrap_or_default();
    if record.len() < len {
        if len <= MAX_RETAINED_RECORD && record.capacity() < len {
            let target = len.next_power_of_two().min(MAX_RETAINED_RECORD);
            let extra = target - record.len();
            record.reserve_exact(extra);
        }
        record.resize(len, 0);
    }
    record
}

/// A stored result read back: the data record, the decoded bytes at its end.
pub(crate) struct Stored {
    record: Vec<u8>,
    start: usize,
    end: usize,
}

impl Stored {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.record[self.start..self.end]
    }
}

impl Drop for Stored {
    fn drop(&mut self) {
        let mut buf = std::mem::take(&mut self.record);
        if buf.capacity() > MAX_RETAINED_RECORD {
            buf.clear();
            buf.shrink_to(MAX_RETAINED_RECORD);
        }
        let _ = RECORD_SCRATCH.try_with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut()
                && (slot.is_empty() || slot.capacity() < buf.capacity())
            {
                *slot = buf;
            }
        });
    }
}

/// Why a stored result was not served: this thread has no handle on the
/// data file, or the record did not check (dropped from the index).
enum Unread {
    NoReader,
    Bad,
}

/// Decoded bytes held for the writer; their room in its queue is given
/// back when they are dropped.
pub(crate) struct Kept(Vec<u8>);

impl Drop for Kept {
    fn drop(&mut self) {
        PENDING.fetch_sub(self.0.len() as u64, Relaxed);
    }
}

impl Wanted<'_> {
    /// The stored result, checked, if there is one.
    pub(crate) fn get(&self) -> Option<Stored> {
        if STATE.load(Relaxed) != READY {
            UNREADY.fetch_add(1, Relaxed);
            return None;
        }
        let store = STORE.get()?;
        let hash = self.key.hash();
        let Some(loc) = store.index.read().unwrap_or_else(|e| e.into_inner()).get(&hash).copied() else {
            MISSES.fetch_add(1, Relaxed);
            return None;
        };
        match self.read(store, loc) {
            Ok(stored) => {
                HITS.fetch_add(1, Relaxed);
                HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
                Some(stored)
            }
            Err(Unread::NoReader) => {
                UNREADY.fetch_add(1, Relaxed);
                None
            }
            Err(Unread::Bad) => {
                BAD.fetch_add(1, Relaxed);
                let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
                if index.get(&hash) == Some(&loc) {
                    index.remove(&hash);
                }
                None
            }
        }
    }

    /// Reads and checks the record at `loc`, through this thread's own
    /// handle on the data file.
    fn read(&self, store: &Store, loc: Loc) -> Result<Stored, Unread> {
        thread_local! {
            static READER: std::cell::OnceCell<Option<std::fs::File>> = const { std::cell::OnceCell::new() };
        }
        let len = loc.record_len() as usize;
        let start = RECORD_HEAD + loc.path_len as usize;
        let mut stored = Stored {
            record: take_record_scratch(len),
            start,
            end: len,
        };
        let record = &mut stored.record[..len];
        let read = READER.with(|reader| {
            let file = reader.get_or_init(|| {
                OpenOptions::new()
                    .read(true)
                    .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                    .open(&store.data)
                    .ok()
            });
            file.as_ref().map(|f| read_all_at(f, record, loc.offset).is_ok())
        });
        let Some(read) = read else {
            return Err(Unread::NoReader);
        };
        let ok = read
            && record[..4] == RECORD_MAGIC.to_le_bytes()
            && record[4..8] == loc.path_len.to_le_bytes()
            && record[8..RECORD_HEAD] == self.key.0
            && record[RECORD_HEAD..start] == *self.file.path.as_bytes()
            && zlib_rs::crc32::crc32(0, &record[start..]) == loc.crc;
        if ok { Ok(stored) } else { Err(Unread::Bad) }
    }

    /// A copy of `bytes` for the writer, if its queue has room for them.
    pub(crate) fn keep(&self, bytes: &[u8]) -> Option<Kept> {
        if !WRITING.load(Relaxed) || STATE.load(Relaxed) == FAILED {
            return None;
        }
        if FULL.load(Relaxed) {
            OVER_CAP.fetch_add(1, Relaxed);
            return None;
        }
        let n = bytes.len() as u64;
        if PENDING.fetch_add(n, Relaxed) + n > QUEUE_BYTES {
            PENDING.fetch_sub(n, Relaxed);
            DROPPED.fetch_add(1, Relaxed);
            return None;
        }
        Some(Kept(bytes.to_vec()))
    }

    /// Hands a request's decoded bytes (its decode and destination done) to
    /// the writer.
    pub(crate) fn put(self, bytes: Kept) {
        let Some(store) = STORE.get() else { return };
        let entry = Entry {
            key: self.key,
            path: self.file.path.clone(),
            bytes,
        };
        store.queue.lock().unwrap_or_else(|e| e.into_inner()).push_back(entry);
        store.wake.notify_one();
    }

    /// The check's result: the stored bytes against a decode of the same
    /// request (`None`: the decode failed). The first mismatches are said.
    pub(crate) fn checked(&self, request: &Request, stored: &[u8], decoded: Option<&[u8]>) {
        CHECKED.fetch_add(1, Relaxed);
        if decoded == Some(stored) {
            return;
        }
        let n = DIFFERENT.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let first = decoded.map(|d| d.iter().zip(stored).position(|(a, b)| a != b));
            tracing::warn!(
                mismatches = n,
                path = &*self.file.path,
                offset = request.offset,
                source_size = request.source_size,
                destination_size = request.destination_size,
                options = format_args!("{:#x}", request.options),
                stored = stored.len(),
                decoded = ?decoded.map(<[u8]>::len),
                first_difference = ?first,
                "dstorage store: a stored result differs from its decode"
            );
        }
    }
}

/// The store's line of the diagnostics report.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let state = match STATE.load(Relaxed) {
        OFF => "off",
        LOADING => "being read",
        READY if FULL.load(Relaxed) => "full",
        READY if !WRITING.load(Relaxed) => "on, not writing",
        READY => "on",
        _ => "failed",
    };
    let mb = |b: u64| b as f64 / 1e6;
    tracing::debug!(
        "dstorage store ({state}): BCPack requests served {} ({:.1} MB), not found {}, bad entries {}, \
         not looked up: memory source {}, store not read yet {}, file not known {}; stored {} ({:.1} MB), \
         already stored {}, not stored: writer's queue full {}, over the cap {}; in the store {} entries, \
         {:.2} GB; checked {}, different {}",
        take(&HITS),
        mb(take(&HIT_BYTES)),
        take(&MISSES),
        take(&BAD),
        take(&MEMORY),
        take(&UNREADY),
        take(&UNKNOWN_FILE),
        take(&STORED),
        mb(take(&STORED_BYTES)),
        take(&DUPLICATES),
        take(&DROPPED),
        take(&OVER_CAP),
        ENTRIES.load(Relaxed),
        DATA_END.load(Relaxed) as f64 / 1e9,
        take(&CHECKED),
        take(&DIFFERENT),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u64_hasher_index_map_roundtrip() {
        let mut map = IndexMap::default();
        let loc = Loc { offset: 48, path_len: 10, len: 64, crc: 0x1234_5678 };
        let k1 = fnv(b"alpha");
        let k2 = fnv(b"beta");
        map.insert(k1, loc);
        assert_eq!(map.get(&k1).copied().map(|l| l.offset), Some(48));
        assert!(!map.contains_key(&k2));
    }

    #[test]
    fn record_scratch_reuses_buffer_and_caps_at_four_mib() {
        RECORD_SCRATCH.with(|c| c.borrow_mut().clear());
        {
            let s = Stored {
                record: take_record_scratch(1024),
                start: 16,
                end: 1024,
            };
            assert_eq!(s.bytes().len(), 1008);
        }
        let retained_cap = RECORD_SCRATCH.with(|c| c.borrow().capacity());
        assert!((1024..=MAX_RETAINED_RECORD).contains(&retained_cap));

        // Oversized read (> 4 MiB) is shrunk back down to MAX_RETAINED_RECORD on drop.
        {
            let big = MAX_RETAINED_RECORD + (2 << 20);
            let s = Stored {
                record: take_record_scratch(big),
                start: 16,
                end: big,
            };
            assert!(s.record.capacity() >= big);
        }
        let after_spike_cap = RECORD_SCRATCH.with(|c| c.borrow().capacity());
        assert!(after_spike_cap <= MAX_RETAINED_RECORD);
    }
}
