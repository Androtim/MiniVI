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
//! `data.bin` is written as a ring buffer bounded by `LARP_DSTORAGE_CACHE_GB`
//! (default 8 GiB): once a record would cross the cap it wraps to the start
//! after evicting overlapping index entries and atomically rewriting
//! `index.bin`. Growth is also skipped while the cache drive has under 20 GiB
//! free. Entries are written asynchronously from a bounded queue ([`QUEUE_BYTES`]).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::OpenOptions;
use std::hash::{BuildHasherDefault, Hasher};
use std::os::windows::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use super::{BCPACK, MEMORY_SOURCE, Request, ZLIB};

/// `LARP_DSTORAGE_CACHE_CHECK=1`, diagnostics builds: a hit is decoded
/// as well and the two compared.
pub(crate) fn check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *CHECK.get_or_init(|| std::env::var_os("LARP_DSTORAGE_CACHE_CHECK").is_some_and(|v| v == "1"))
}

/// `LARP_DSTORAGE_HIT_DIRECT` (on unless `0`): a hit targeting a transient
/// [`Destination::Buffer`] reads directly into the destination and verifies CRC in place.
pub(crate) fn direct() -> bool {
    static DIRECT: OnceLock<bool> = OnceLock::new();
    *DIRECT.get_or_init(|| std::env::var_os("LARP_DSTORAGE_HIT_DIRECT").is_none_or(|v| v != "0"))
}

const MAGIC: &[u8; 16] = b"larp dstorage\0\0\0";
/// The layout of the two files (2: ring-buffer wrap + replayed index).
const FORMAT: u32 = 2;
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
const DEFAULT_CAP_GB: u64 = 8;
/// Refuse growing `data.bin` when free disk space drops below 20 GiB.
const MIN_FREE: u64 = 20 << 30;
const ROOM_EVERY: Duration = Duration::from_secs(5);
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
/// Cleared when a write fails: nothing more is stored.
static WRITING: AtomicBool = AtomicBool::new(true);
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
static NO_ROOM: AtomicU64 = AtomicU64::new(0);
static EVICTED: AtomicU64 = AtomicU64::new(0);
static TURNS: AtomicU64 = AtomicU64::new(0);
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

/// Where an entry's data record is (its key kept for rewriting the index).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Loc {
    key: Key,
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }

    /// The decoded bytes' length.
    pub(crate) fn decoded_len(&self) -> usize {
        self.len as usize
    }

    /// Its index record.
    fn index_record(&self) -> Vec<u8> {
        let mut record = Vec::with_capacity(INDEX_RECORD);
        record.extend_from_slice(&self.key.0);
        record.extend_from_slice(&self.offset.to_le_bytes());
        for word in [self.path_len, self.len, self.crc] {
            record.extend_from_slice(&word.to_le_bytes());
        }
        record.extend_from_slice(&zlib_rs::crc32::crc32(0, &record).to_le_bytes());
        record
    }
}

/// Lets go of the entries whose data records meet `[at, end)` (about to be
/// written over).
fn evict(map: &mut IndexMap, by_off: &mut BTreeMap<u64, u64>, at: u64, end: u64) {
    let before = by_off.range(..at).next_back().map(|(&o, &h)| (o, h));
    let inside: Vec<(u64, u64)> = by_off.range(at..end).map(|(&o, &h)| (o, h)).collect();
    for (offset, hash) in before.into_iter().chain(inside) {
        match map.get(&hash).filter(|l| l.offset == offset).map(|l| offset + l.record_len()) {
            Some(reach) if reach > at => {
                map.remove(&hash);
                by_off.remove(&offset);
                EVICTED.fetch_add(1, Relaxed);
            }
            Some(_) => {}
            None => {
                by_off.remove(&offset);
            }
        }
    }
}

struct Entry {
    key: Key,
    path: Box<str>,
    bytes: Kept,
}

static STORE: OnceLock<Store> = OnceLock::new();

/// Parses `LARP_DSTORAGE_CACHE_GB` into a byte cap, or `None` when disabled
/// (`0`, `off`, `false`, `no`, case-insensitive).
fn parse_cap_bytes(raw: Option<&str>) -> Option<u64> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_CAP_GB << 30);
    };
    if matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
        return None;
    }
    let gb = match trimmed.parse::<u64>() {
        Ok(0) => return None,
        Ok(n) => n,
        Err(_) => DEFAULT_CAP_GB,
    };
    Some(gb.saturating_mul(1 << 30))
}

/// Disables further writes and drops any queued entries under `store.queue`'s
/// lock so no racing producer can push an entry after the queue is cleared.
fn stop_writing_with(store: &Store, writing: &AtomicBool) {
    let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    writing.store(false, Release);
    queue.clear();
}

/// Marks store startup as failed, disables writes, and drains any entries
/// queued while `STATE == LOADING` so their decoded buffers are not leaked
/// for the rest of the process lifetime.
fn fail_open_with(store: &Store, state: &AtomicU8, writing: &AtomicBool) {
    state.store(FAILED, Release);
    stop_writing_with(store, writing);
}

/// Enqueues `entry` if writing is still enabled under `store.queue`'s lock.
/// Returns `false` (dropping `entry` immediately) once `stop_writing_with`
/// has disabled writes.
fn enqueue_entry(store: &Store, writing: &AtomicBool, entry: Entry) -> bool {
    let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
    if !writing.load(Acquire) {
        return false;
    }
    queue.push_back(entry);
    drop(queue);
    store.wake.notify_one();
    true
}

/// Keeps decoded results in `dir` (a folder of the cache) across runs. The
/// store is read on a thread of its own; until it is, nothing is served.
pub(crate) fn open(dir: PathBuf) {
    let raw = std::env::var("LARP_DSTORAGE_CACHE_GB").ok();
    let Some(cap) = parse_cap_bytes(raw.as_deref()) else {
        tracing::info!("dstorage store: disabled (LARP_DSTORAGE_CACHE_GB)");
        return;
    };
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
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            };
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            let Some(store) = STORE.get() else { return };
            match load(store, &dir) {
                Ok(files) => {
                    STATE.store(READY, Release);
                    write(store, files);
                }
                Err(error) => {
                    fail_open_with(store, &STATE, &WRITING);
                    tracing::warn!(dir = %dir.display(), %error, "dstorage store: cannot be opened; nothing is stored or served");
                }
            }
        });
    if started.is_err() {
        if let Some(store) = STORE.get() {
            fail_open_with(store, &STATE, &WRITING);
        } else {
            STATE.store(FAILED, Release);
            WRITING.store(false, Release);
        }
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

/// The open data and index files, where the next record goes, and the
/// data records by their start.
struct Files {
    dir: PathBuf,
    data: std::fs::File,
    /// `None` after the index could not be opened again (nothing more is stored).
    index: Option<std::fs::File>,
    /// Where the next data record goes (the end of the last one written).
    head: u64,
    data_len: u64,
    index_end: u64,
    by_off: BTreeMap<u64, u64>,
    /// Cached free-space check for the drive holding `dir`.
    room: Option<(Instant, bool)>,
}

impl Files {
    /// Whether `data.bin`'s drive has at least [`MIN_FREE`] free bytes.
    fn room(&mut self) -> bool {
        match self.room {
            Some((at, room)) if at.elapsed() < ROOM_EVERY => room,
            _ => {
                let room = free_bytes(&self.dir).is_none_or(|free| free >= MIN_FREE);
                self.room = Some((Instant::now(), room));
                room
            }
        }
    }
}

fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0u64;
    // SAFETY: NUL-terminated path and valid out pointer.
    (unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) } != 0)
        .then_some(free)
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

fn header() -> [u8; HEADER as usize] {
    let mut header = [0u8; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&identity());
    header
}

fn open_file(path: &Path) -> std::io::Result<std::fs::File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        // A second process does not write the same store.
        .share_mode(FILE_SHARE_READ)
        .open(path)
}

/// Opens the two files (emptied if another identity made them) and replays
/// the index in order.
fn load(store: &Store, dir: &Path) -> std::io::Result<Files> {
    let (data, index) = (open_file(&dir.join("data.bin"))?, open_file(&dir.join("index.bin"))?);
    let header = header();
    let ours = |file: &std::fs::File| {
        let mut found = [0u8; HEADER as usize];
        read_all_at(file, &mut found, 0).is_ok() && found == header
    };
    let mut files = Files {
        dir: dir.to_path_buf(),
        data,
        index: None,
        head: HEADER,
        data_len: HEADER,
        index_end: HEADER,
        by_off: BTreeMap::new(),
        room: None,
    };
    if !(ours(&files.data) && ours(&index)) {
        let had = files.data.metadata()?.len();
        files.data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&files.data, &header, 0)?;
        write_all_at(&index, &header, 0)?;
        files.index = Some(index);
        tracing::info!(
            dir = %dir.display(),
            emptied_mb = had >> 20,
            "dstorage store: new (another decoder, format or none before)"
        );
        return Ok(files);
    }
    let data_len = files.data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = (index_len - HEADER) as usize / INDEX_RECORD;
    let mut records = vec![0u8; whole * INDEX_RECORD];
    read_all_at(&index, &mut records, HEADER)?;
    let mut map = IndexMap::with_capacity_and_hasher(whole, Default::default());
    let mut bad = 0u64;
    for record in records.chunks_exact(INDEX_RECORD) {
        let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default());
        let own = word(INDEX_RECORD - 4);
        let loc = Loc {
            key: Key(record[..KEY].try_into().unwrap_or([0; KEY])),
            offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
            path_len: word(KEY + 8),
            len: word(KEY + 12),
            crc: word(KEY + 16),
        };
        let end = loc.offset.saturating_add(loc.record_len());
        if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
            || loc.offset < HEADER
            || end > data_len.min(store.cap)
        {
            bad += 1;
            continue;
        }
        // Replayed in order: a record drops those whose data it overwrote,
        // and a later record of a key wins.
        let hash = loc.key.hash();
        evict(&mut map, &mut files.by_off, loc.offset, end);
        map.insert(hash, loc);
        files.by_off.insert(loc.offset, hash);
        files.head = end;
    }
    EVICTED.store(0, Relaxed);
    files.index_end = HEADER + (whole * INDEX_RECORD) as u64;
    if index_len > files.index_end {
        index.set_len(files.index_end)?;
    }
    files.data_len = map.values().map(|l| l.offset + l.record_len()).max().unwrap_or(HEADER);
    if data_len > files.data_len {
        files.data.set_len(files.data_len)?;
    }
    files.index = Some(index);
    ENTRIES.store(map.len() as u64, Relaxed);
    DATA_END.store(files.data_len, Relaxed);
    tracing::info!(
        dir = %dir.display(),
        entries = map.len(),
        mb = files.data_len >> 20,
        cap_gb = store.cap >> 30,
        bad_records = bad,
        torn_index_bytes = index_len - files.index_end,
        unindexed_data_bytes = data_len - files.data_len,
        "dstorage store: read"
    );
    *store.index.write().unwrap_or_else(|e| e.into_inner()) = map;
    Ok(files)
}

/// Writes `index.bin` anew with live entries: aside to `index.tmp`, then
/// renamed over `index.bin` so older runs never see an unbounded index file.
fn rewrite_index(store: &Store, files: &mut Files) -> std::io::Result<()> {
    let mut bytes = header().to_vec();
    for loc in store.index.read().unwrap_or_else(|e| e.into_inner()).values() {
        bytes.extend_from_slice(&loc.index_record());
    }
    let tmp = files.dir.join("index.tmp");
    let written = std::fs::File::create(&tmp).and_then(|mut f| {
        std::io::Write::write_all(&mut f, &bytes)?;
        f.sync_all()
    });
    drop(files.index.take());
    let renamed = written.and_then(|()| std::fs::rename(&tmp, files.dir.join("index.bin")));
    let index = open_file(&files.dir.join("index.bin"))?;
    if renamed.is_ok() {
        files.index_end = bytes.len() as u64;
    }
    files.index = Some(index);
    renamed
}

/// The writer: stores each queued entry.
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
        if let Err(error) = write_one(store, &mut files, &entry) {
            tracing::warn!(%error, "dstorage store: a write failed; nothing more is stored in this run");
            stop_writing_with(store, &WRITING);
            return;
        }
    }
}

/// Stores one entry not already stored: writes at `files.head` or wraps back
/// to `HEADER` past `store.cap` after evicting overwritten entries.
fn write_one(store: &Store, files: &mut Files, entry: &Entry) -> std::io::Result<()> {
    let hash = entry.key.hash();
    if store.index.read().unwrap_or_else(|e| e.into_inner()).contains_key(&hash) {
        DUPLICATES.fetch_add(1, Relaxed);
        return Ok(());
    }
    let bytes = &entry.bytes.0;
    let mut loc = Loc {
        key: entry.key,
        offset: 0,
        path_len: entry.path.len() as u32,
        len: bytes.len() as u32,
        crc: zlib_rs::crc32::crc32(0, bytes),
    };
    let len = loc.record_len();
    if HEADER + len > store.cap {
        OVER_CAP.fetch_add(1, Relaxed);
        return Ok(());
    }
    let turn = files.head + len > store.cap;
    loc.offset = if turn { HEADER } else { files.head };
    let end = loc.offset + len;
    if end > files.data_len && !files.room() {
        NO_ROOM.fetch_add(1, Relaxed);
        return Ok(());
    }
    {
        let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
        evict(&mut index, &mut files.by_off, loc.offset, end);
        ENTRIES.store(index.len() as u64, Relaxed);
    }
    if turn {
        TURNS.fetch_add(1, Relaxed);
        if let Err(error) = rewrite_index(store, files) {
            tracing::debug!(%error, "dstorage store: the index was not written anew; it is replayed whole next start");
        }
    }
    let Some(index_file) = &files.index else {
        return Err(std::io::ErrorKind::NotFound.into());
    };
    let mut head = Vec::with_capacity(RECORD_HEAD + entry.path.len());
    head.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
    head.extend_from_slice(&loc.path_len.to_le_bytes());
    head.extend_from_slice(&entry.key.0);
    head.extend_from_slice(entry.path.as_bytes());
    write_all_at(&files.data, &head, loc.offset)?;
    write_all_at(&files.data, bytes, loc.offset + head.len() as u64)?;
    write_all_at(index_file, &loc.index_record(), files.index_end)?;
    files.head = end;
    files.data_len = files.data_len.max(end);
    files.index_end += INDEX_RECORD as u64;
    files.by_off.insert(loc.offset, hash);
    let entries = {
        let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
        index.insert(hash, loc);
        index.len()
    };
    STORED.fetch_add(1, Relaxed);
    STORED_BYTES.fetch_add(u64::from(loc.len), Relaxed);
    ENTRIES.store(entries as u64, Relaxed);
    DATA_END.store(files.data_len, Relaxed);
    Ok(())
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
    /// Where the stored result is, if present (a miss costs no file read).
    pub(crate) fn find(&self) -> Option<Loc> {
        if STATE.load(Relaxed) != READY {
            UNREADY.fetch_add(1, Relaxed);
            return None;
        }
        let store = STORE.get()?;
        let found = store.index.read().unwrap_or_else(|e| e.into_inner()).get(&self.key.hash()).copied();
        if found.is_none() {
            MISSES.fetch_add(1, Relaxed);
        }
        found
    }

    /// Reads and validates the result at `loc`.
    pub(crate) fn fetch(&self, loc: Loc) -> Option<Stored> {
        let store = STORE.get()?;
        self.counted(store, loc, self.read(store, loc))
    }

    /// Reads the result at `loc` directly into `out`, verifying its CRC in place.
    pub(crate) fn fetch_into(&self, loc: Loc, out: &mut [u8]) -> Option<usize> {
        let store = STORE.get()?;
        self.counted(store, loc, self.read_into(store, loc, out))
    }

    fn counted<T>(&self, store: &Store, loc: Loc, read: Result<T, Unread>) -> Option<T> {
        match read {
            Ok(t) => {
                HITS.fetch_add(1, Relaxed);
                HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
                Some(t)
            }
            Err(Unread::NoReader) => {
                UNREADY.fetch_add(1, Relaxed);
                None
            }
            Err(Unread::Bad) => {
                BAD.fetch_add(1, Relaxed);
                let hash = self.key.hash();
                let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
                if index.get(&hash) == Some(&loc) {
                    index.remove(&hash);
                }
                None
            }
        }
    }

    /// Runs `f` with this thread's handle on `store.data`.
    fn with_reader<T>(store: &Store, f: impl FnOnce(&std::fs::File) -> T) -> Option<T> {
        thread_local! {
            static READER: std::cell::RefCell<Option<(PathBuf, std::fs::File)>> = const { std::cell::RefCell::new(None) };
        }
        READER.with_borrow_mut(|reader| {
            if reader.as_ref().is_none_or(|(path, _)| *path != store.data) {
                *reader = OpenOptions::new()
                    .read(true)
                    .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                    .open(&store.data)
                    .ok()
                    .map(|file| (store.data.clone(), file));
            }
            reader.as_ref().map(|(_, file)| f(file))
        })
    }

    /// Verifies record header bytes (magic, path length, key, path).
    fn head_is_mine(&self, head: &[u8], loc: Loc) -> bool {
        head.len() == RECORD_HEAD + loc.path_len as usize
            && head[..4] == RECORD_MAGIC.to_le_bytes()
            && head[4..8] == loc.path_len.to_le_bytes()
            && head[8..RECORD_HEAD] == self.key.0
            && head[RECORD_HEAD..] == *self.file.path.as_bytes()
    }

    /// Reads and checks the record at `loc` using retained thread-local scratch.
    fn read(&self, store: &Store, loc: Loc) -> Result<Stored, Unread> {
        let len = loc.record_len() as usize;
        let start = RECORD_HEAD + loc.path_len as usize;
        let mut stored = Stored {
            record: take_record_scratch(len),
            start,
            end: len,
        };
        let record = &mut stored.record[..len];
        let read = Self::with_reader(store, |f| read_all_at(f, record, loc.offset).is_ok()).ok_or(Unread::NoReader)?;
        let ok = read && self.head_is_mine(&record[..start], loc) && zlib_rs::crc32::crc32(0, &record[start..]) == loc.crc;
        if ok { Ok(stored) } else { Err(Unread::Bad) }
    }

    /// Reads record `loc` decoded bytes directly into `out` and verifies header + CRC.
    fn read_into(&self, store: &Store, loc: Loc, out: &mut [u8]) -> Result<usize, Unread> {
        let n = loc.len as usize;
        let out = out.get_mut(..n).ok_or(Unread::NoReader)?;
        let mut head = vec![0u8; RECORD_HEAD + loc.path_len as usize];
        let body = loc.offset + head.len() as u64;
        let read = Self::with_reader(store, |f| {
            read_all_at(f, &mut head, loc.offset).is_ok() && read_all_at(f, out, body).is_ok()
        })
        .ok_or(Unread::NoReader)?;
        let ok = read && self.head_is_mine(&head, loc) && zlib_rs::crc32::crc32(0, out) == loc.crc;
        if ok { Ok(n) } else { Err(Unread::Bad) }
    }

    /// A copy of `bytes` for the writer, if its queue has room for them.
    pub(crate) fn keep(&self, bytes: &[u8]) -> Option<Kept> {
        if !WRITING.load(Acquire) || STATE.load(Acquire) == FAILED {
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
        let _ = enqueue_entry(store, &WRITING, entry);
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
        READY if !WRITING.load(Relaxed) => "on, not writing",
        READY => "on",
        _ => "failed",
    };
    let mb = |b: u64| b as f64 / 1e6;
    tracing::debug!(
        "dstorage store ({state}): BCPack requests served {} ({:.1} MB), not found {}, bad entries {}, \
         not looked up: memory source {}, store not read yet {}, file not known {}; stored {} ({:.1} MB), \
         already stored {}, not stored: writer's queue full {}, larger than the store {}, drive under 20 GB \
         free {}; written over {} (turns to the start {}); in the store {} entries, {:.2} GB of data; checked {}, \
         different {}",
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
        take(&NO_ROOM),
        take(&EVICTED),
        take(&TURNS),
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
        let loc = Loc {
            key: Key([0; KEY]),
            offset: 48,
            path_len: 10,
            len: 64,
            crc: 0x1234_5678,
        };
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

    fn store_in(dir: &Path, cap: u64) -> Store {
        Store {
            data: dir.join("data.bin"),
            cap,
            index: RwLock::new(IndexMap::default()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        }
    }

    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("larp-store-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_file() -> FileId {
        let path: Box<str> = "x:\\pack\\one.rpf".into();
        FileId { path_hash: fnv(path.as_bytes()), path, size: 1 << 20, time: 7 }
    }

    fn test_request(offset: u64, size: u32) -> Request {
        Request {
            options: ZLIB | (7 << 1),
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: size,
            source: std::ptr::null(),
            offset,
            source_size: 100,
            intermediate_size: 200,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn test_bytes(seed: u64, n: usize) -> Vec<u8> {
        (0..n).map(|i| (i as u64).wrapping_mul(seed | 1).wrapping_add(seed >> 3) as u8).collect()
    }

    fn put_entry(store: &Store, files: &mut Files, file: &FileId, offset: u64, data: &[u8]) {
        PENDING.fetch_add(data.len() as u64, Relaxed);
        let entry = Entry {
            key: Key::of(file, &test_request(offset, data.len() as u32)),
            path: file.path.clone(),
            bytes: Kept(data.to_vec()),
        };
        write_one(store, files, &entry).unwrap();
    }

    fn get_entry(store: &Store, file: &FileId, offset: u64, n: u32) -> Option<Vec<u8>> {
        let wanted = Wanted { key: Key::of(file, &test_request(offset, n)), file };
        let loc = store.index.read().unwrap().get(&wanted.key.hash()).copied()?;
        let copied = wanted.read(store, loc).ok().map(|s| s.bytes().to_vec());
        let mut direct = vec![0xee; loc.decoded_len() + 3];
        let into = wanted.read_into(store, loc, &mut direct).ok().map(|n| direct[..n].to_vec());
        assert_eq!(copied, into, "the direct read gives the copy's bytes");
        assert!(direct[loc.decoded_len()..].iter().all(|&b| b == 0xee), "nothing past the entry");
        copied
    }

    fn reopen(dir: &Path, cap: u64) -> (Store, Files) {
        let store = store_in(dir, cap);
        let files = load(&store, dir).unwrap();
        (store, files)
    }

    #[test]
    fn results_come_back_across_runs_and_damage_is_a_miss() {
        let dir = test_dir("round");
        let f = test_file();
        let (a, b) = (test_bytes(3, 3000), test_bytes(5, 2000));
        {
            let (store, mut files) = reopen(&dir, 1 << 20);
            put_entry(&store, &mut files, &f, 0, &a);
            put_entry(&store, &mut files, &f, 4096, &b);
            assert_eq!(get_entry(&store, &f, 0, 3000), Some(a.clone()));
            assert_eq!(get_entry(&store, &f, 4096, 2000), Some(b.clone()));
            assert_eq!(get_entry(&store, &f, 8192, 2000), None, "never stored");
        }
        let (store, files) = reopen(&dir, 1 << 20);
        assert_eq!(store.index.read().unwrap().len(), 2);
        assert_eq!(get_entry(&store, &f, 0, 3000), Some(a.clone()));
        let newer = FileId { time: 8, ..test_file() };
        assert_eq!(get_entry(&store, &newer, 0, 3000), None);
        let at = store.index.read().unwrap().values().find(|l| l.len == 2000).unwrap().offset;
        write_all_at(&files.data, &[0xff], at + RECORD_HEAD as u64 + f.path.len() as u64 + 10).unwrap();
        assert_eq!(get_entry(&store, &f, 4096, 2000), None);
        drop((store, files));
        let index = std::fs::OpenOptions::new().write(true).open(dir.join("index.bin")).unwrap();
        write_all_at(&index, &[0x55], HEADER + 3).unwrap();
        write_all_at(&index, &[1, 2, 3], HEADER + 2 * INDEX_RECORD as u64).unwrap();
        drop(index);
        let (store, files) = reopen(&dir, 1 << 20);
        assert_eq!(store.index.read().unwrap().len(), 1);
        assert_eq!(files.index_end, HEADER + 2 * INDEX_RECORD as u64);
        assert_eq!(get_entry(&store, &f, 0, 3000), None);
        drop((store, files));
        std::fs::write(dir.join("index.bin"), b"junk").unwrap();
        let (store, mut files) = reopen(&dir, 1 << 20);
        assert!(store.index.read().unwrap().is_empty());
        put_entry(&store, &mut files, &f, 0, &a);
        assert_eq!(get_entry(&store, &f, 0, 3000), Some(a));
        drop((store, files));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn writing_round_lets_go_of_what_it_overwrites() {
        let dir = test_dir("round-cap");
        let f = test_file();
        let n = 1000usize;
        let record = (RECORD_HEAD + f.path.len() + n) as u64;
        let cap = HEADER + 3 * record + 10;
        let data: Vec<Vec<u8>> = (0..6).map(|i| test_bytes(i + 11, n)).collect();
        {
            let (store, mut files) = reopen(&dir, cap);
            for (i, d) in data.iter().enumerate().take(4) {
                put_entry(&store, &mut files, &f, i as u64 * 4096, d);
            }
            assert_eq!(files.head, HEADER + record);
            assert_eq!(get_entry(&store, &f, 0, n as u32), None);
            for i in 1..4 {
                assert_eq!(get_entry(&store, &f, i * 4096, n as u32).as_ref(), Some(&data[i as usize]));
            }
            assert!(files.data_len <= cap);
            assert_eq!(files.index_end, HEADER + 3 * INDEX_RECORD as u64);
        }
        let (store, mut files) = reopen(&dir, cap);
        assert_eq!(store.index.read().unwrap().len(), 3);
        assert_eq!(files.head, HEADER + record);
        put_entry(&store, &mut files, &f, 4 * 4096, &data[4]);
        assert_eq!(get_entry(&store, &f, 4096, n as u32), None);
        assert_eq!(get_entry(&store, &f, 4 * 4096, n as u32).as_ref(), Some(&data[4]));
        drop((store, files));
        let (store, files) = reopen(&dir, HEADER + 2 * record + 10);
        assert_eq!(store.index.read().unwrap().len(), 2);
        assert!(files.data_len <= HEADER + 2 * record);
        drop((store, files));
        let (store, mut files) = reopen(&dir, HEADER + record - 1);
        put_entry(&store, &mut files, &f, 9 * 4096, &data[5]);
        assert_eq!(get_entry(&store, &f, 9 * 4096, n as u32), None);
        drop((store, files));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_cap_parsing_honors_disable_values() {
        assert_eq!(parse_cap_bytes(None), Some(DEFAULT_CAP_GB << 30));
        assert_eq!(parse_cap_bytes(Some("")), Some(DEFAULT_CAP_GB << 30));
        assert_eq!(parse_cap_bytes(Some("   ")), Some(DEFAULT_CAP_GB << 30));
        assert_eq!(parse_cap_bytes(Some("invalid")), Some(DEFAULT_CAP_GB << 30));

        for off in ["0", " 0 ", "00", "off", "OFF", " Off ", "false", "False", "no", " NO "] {
            assert_eq!(parse_cap_bytes(Some(off)), None, "{off:?}");
        }

        assert_eq!(parse_cap_bytes(Some("1")), Some(1 << 30));
        assert_eq!(parse_cap_bytes(Some(" 16 ")), Some(16 << 30));
        assert_eq!(parse_cap_bytes(Some(&u64::MAX.to_string())), Some(u64::MAX));
    }

    #[test]
    fn evicting_takes_the_overlapping_and_the_stale() {
        let loc = |offset: u64, len: u32| Loc { key: Key([offset as u8; KEY]), offset, path_len: 0, len, crc: 0 };
        let mut map = IndexMap::default();
        let mut by_off = BTreeMap::new();
        for (h, at) in [(1u64, 100u64), (2, 200), (3, 300)] {
            map.insert(h, loc(at, 40));
            by_off.insert(at, h);
        }
        by_off.insert(500, 9);
        evict(&mut map, &mut by_off, 150, 210);
        assert_eq!(map.keys().copied().collect::<Vec<_>>(), [3]);
        evict(&mut map, &mut by_off, 450, 600);
        assert!(!by_off.contains_key(&500) && map.contains_key(&3));
        evict(&mut map, &mut by_off, 0, 300);
        assert!(map.contains_key(&3));
    }

    #[test]
    fn failed_open_drains_queued_entries_and_rejects_late_puts() {
        let store = Store {
            data: PathBuf::from("data.bin"),
            cap: 64 << 20,
            index: RwLock::new(IndexMap::default()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let state = AtomicU8::new(LOADING);
        let writing = AtomicBool::new(true);
        let mk = |i: u64, n: usize| {
            PENDING.fetch_add(n as u64, Relaxed);
            Entry {
                key: Key([i as u8; KEY]),
                path: Box::from("G:\\data\\stream.rpf"),
                bytes: Kept(vec![0xAB; n]),
            }
        };

        for i in 0..3u64 {
            assert!(enqueue_entry(&store, &writing, mk(i, 4096)));
        }
        assert_eq!(store.queue.lock().unwrap().len(), 3);

        fail_open_with(&store, &state, &writing);
        assert_eq!(state.load(Acquire), FAILED);
        assert!(!writing.load(Acquire));
        assert!(store.queue.lock().unwrap().is_empty());

        assert!(!enqueue_entry(&store, &writing, mk(9, 8192)));
        assert!(store.queue.lock().unwrap().is_empty());
    }

    #[test]
    fn concurrent_enqueue_and_fail_open_never_leaves_orphaned_entries() {
        let store = Store {
            data: PathBuf::from("data.bin"),
            cap: 64 << 20,
            index: RwLock::new(IndexMap::default()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        };
        let state = AtomicU8::new(LOADING);
        let writing = AtomicBool::new(true);

        std::thread::scope(|s| {
            for t in 0..4u64 {
                let store = &store;
                let writing = &writing;
                s.spawn(move || {
                    for i in 0..64u64 {
                        PENDING.fetch_add(512, Relaxed);
                        let entry = Entry {
                            key: Key([((t << 4) ^ i) as u8; KEY]),
                            path: Box::from("G:\\data\\race.rpf"),
                            bytes: Kept(vec![t as u8; 512]),
                        };
                        let _ = enqueue_entry(store, writing, entry);
                    }
                });
            }
            s.spawn(|| {
                std::thread::yield_now();
                fail_open_with(&store, &state, &writing);
            });
        });

        assert_eq!(state.load(Acquire), FAILED);
        assert!(!writing.load(Acquire));
        assert!(store.queue.lock().unwrap().is_empty());
    }
}
