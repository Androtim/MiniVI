//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_quad`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). A run's first save scans the files
//! and works out every record's key, on the saving thread. A file's
//! reading ends at the first record that does not read (one a kill cut
//! short), and the next append writes over it.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::host::GraphicsState;

pub(super) const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
pub(super) const SHADERS_FILE: &str = "created-shaders.bin";
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
const CATALOG_BUFFER_CAPACITY: usize = 64 * 1024;
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";
/// The keys of the pipelines that at least one draw or dispatch asked for, a line each.
const USED_FILE: &str = "used-pipelines.txt";

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: Vec<u8>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: Vec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let mut data = Vec::new();
        if kind == INPUT_LAYOUT {
            // SAFETY: an input layout's description lies at +8; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                if layout.pInputElementDescs.is_null() {
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize);
                data.extend_from_slice(&layout.NumElements.to_le_bytes());
                for e in elements {
                    let name = CStr::from_ptr(e.SemanticName.0.cast()).to_bytes();
                    data.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    data.extend_from_slice(name);
                    for field in [
                        e.SemanticIndex,
                        e.Format.0 as u32,
                        e.InputSlot,
                        e.AlignedByteOffset,
                        e.InputSlotClass.0 as u32,
                        e.InstanceDataStepRate,
                    ] {
                        data.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            data.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        state.extend_from_slice(&kind.to_le_bytes());
        state.extend_from_slice(&(data.len() as u32).to_le_bytes());
        state.extend_from_slice(&data);
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.count];
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(self.state.as_deref().unwrap_or_default());
        body
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash); and the pipelines a draw asked a quad mask variant of.
#[derive(Default)]
struct Noted {
    keys: HashSet<String>,
    fresh: Vec<(String, Vec<u8>)>,
    shaders: HashSet<String>,
    fresh_shaders: Vec<Arc<Shader>>,
    quads: HashSet<String>,
    fresh_quads: Vec<String>,
    used: HashSet<String>,
    fresh_used: Vec<String>,
}

impl Noted {
    fn note(&mut self, key: &str, record: &Record, shaders: &[Arc<Shader>]) {
        if self.keys.insert(key.to_owned()) {
            self.fresh.push((key.to_owned(), record.body()));
            for shader in shaders {
                if self.shaders.insert(shader.hash.clone()) {
                    self.fresh_shaders.push(Arc::clone(shader));
                }
            }
        }
    }
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);
/// Lock-free dirty flags checked from [`super::blobs::save_soon`] on the
/// render/submit thread without taking [`NOTED`].
static CATALOG_DIRTY: AtomicBool = AtomicBool::new(false);
static USED_DIRTY: AtomicBool = AtomicBool::new(false);
static HAS_SEEDED_USED: AtomicBool = AtomicBool::new(false);
static SEEDED_USED: RwLock<Option<HashSet<String>>> = RwLock::new(None);

/// Seeds built-in early / frequently used pipeline keys so Launch #1 keeps
/// matching graphics PSOs resident during menu warmup before a local
/// `used-pipelines.txt` exists.
pub(crate) fn seed_used<I>(keys: I)
where
    I: IntoIterator,
    I::Item: Into<String>,
{
    let mut map = SEEDED_USED.write().unwrap_or_else(|e| e.into_inner());
    let set = map.get_or_insert_with(HashSet::new);
    for key in keys {
        let s = key.into();
        if !s.is_empty() {
            set.insert(s);
        }
    }
    HAS_SEEDED_USED.store(!set.is_empty(), Ordering::Release);
}

pub(crate) fn is_seeded_used(key: &str) -> bool {
    if !HAS_SEEDED_USED.load(Ordering::Acquire) {
        return false;
    }
    SEEDED_USED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|s| s.contains(key))
}

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let entry = noted.get_or_insert_with(Noted::default);
    let prev = entry.fresh.len() + entry.fresh_shaders.len();
    entry.note(key, record, shaders);
    if entry.fresh.len() + entry.fresh_shaders.len() > prev {
        CATALOG_DIRTY.store(true, Ordering::Release);
    }
}

fn note_key_into(key: &str, dirty: &AtomicBool, select: fn(&mut Noted) -> (&mut HashSet<String>, &mut Vec<String>)) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, fresh) = select(noted.get_or_insert_with(Noted::default));
    if seen.insert(key.to_owned()) {
        fresh.push(key.to_owned());
        dirty.store(true, Ordering::Release);
    }
}

/// A draw asked for the quad mask variant of the pipeline with `key`.
pub(crate) fn note_quad(key: &str) {
    note_key_into(key, &CATALOG_DIRTY, |n| (&mut n.quads, &mut n.fresh_quads));
}

/// A draw or dispatch asked for the pipeline with `key` (`p.asked != u64::MAX`).
pub(crate) fn note_used(key: &str) {
    note_key_into(key, &USED_DIRTY, |n| (&mut n.used, &mut n.fresh_used));
}

/// Whether catalog creations, shader containers, or quad variants wait for a save (lock-free).
pub(crate) fn catalog_waiting() -> bool {
    CATALOG_DIRTY.load(Ordering::Acquire)
}

/// Whether newly drawn/dispatched `used` keys wait for periodic flush (lock-free).
pub(crate) fn used_waiting() -> bool {
    USED_DIRTY.load(Ordering::Acquire)
}

/// Whether anything waits for a save (lock-free).
#[allow(dead_code)]
pub(crate) fn waiting() -> bool {
    catalog_waiting() || used_waiting()
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, and the pipelines with a quad mask variant or a use.
#[cfg_attr(test, derive(PartialEq, Debug))]
struct Disk {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
    used: HashSet<String>,
    /// True after a periodic `flush()` write that has not yet been `sync_data()`'d.
    pending_sync: bool,
    /// Seeded (`seed_disk`) and not yet checked against the files by a save
    /// (`Disk::still_seeded`): the content fingerprints as the startup read took them.
    seed: Option<SeedFingerprints>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

/// A catalog file as it was read, to tell later whether it still holds the
/// exact same bytes without re-parsing its records: missing, or its length
/// and BLAKE3 content hash ([`read_fingerprinted`]). Using a content digest
/// instead of filesystem metadata avoids timestamp-resolution and delayed-
/// write-time holes (such as FAT's 2 s granularity or same-length in-place
/// overwrites with an unchanged mtime).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FileFingerprint {
    Missing,
    Present { len: u64, hash: blake3::Hash },
}

impl FileFingerprint {
    /// Whether the file at `path` still matches `self` and ends at `whole`
    /// (no torn trailing bytes). Checks length before streaming the digest so
    /// grown, truncated, missing, or torn files reject without hashing.
    fn matches_at(self, path: &Path, whole: u64) -> bool {
        match self {
            Self::Missing => {
                whole == 0 && matches!(File::open(path), Err(error) if error.kind() == io::ErrorKind::NotFound)
            }
            Self::Present { len, hash } => {
                if len != whole {
                    return false;
                }
                let Ok(file) = File::open(path) else { return false };
                if file.metadata().ok().map(|meta| meta.len()) != Some(len) {
                    return false;
                }
                let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
                let mut hasher = blake3::Hasher::new();
                let mut read_len = 0u64;
                loop {
                    let chunk = match reader.fill_buf() {
                        Ok([]) => break,
                        Ok(chunk) => chunk,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => return false,
                    };
                    let n = chunk.len();
                    read_len = read_len.saturating_add(n as u64);
                    if read_len > len {
                        return false;
                    }
                    hasher.update(chunk);
                    reader.consume(n);
                }
                read_len == len && hasher.finalize() == hash
            }
        }
    }
}

/// Content fingerprints of the list and shader store as the listed thread
/// read them ([`load_startup_catalog_with_whole`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SeedFingerprints {
    list: FileFingerprint,
    shaders: FileFingerprint,
}

impl Default for SeedFingerprints {
    fn default() -> Self {
        Self { list: FileFingerprint::Missing, shaders: FileFingerprint::Missing }
    }
}

/// The file's bytes and its content fingerprint from one open file: empty and
/// [`FileFingerprint::Missing`] for a missing file, any other error returned.
fn read_fingerprinted(path: &Path) -> io::Result<(Vec<u8>, FileFingerprint)> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok((Vec::new(), FileFingerprint::Missing)),
        Err(error) => return Err(error),
    };
    let cap = file.metadata().ok().and_then(|meta| usize::try_from(meta.len()).ok()).unwrap_or(0);
    let mut bytes = Vec::with_capacity(cap);
    file.read_to_end(&mut bytes)?;
    let fingerprint = FileFingerprint::Present { len: bytes.len() as u64, hash: blake3::hash(&bytes) };
    Ok((bytes, fingerprint))
}

impl Disk {
    fn read(dir: &Path) -> io::Result<Self> {
        let (recipes_res, shaders_res, quads, used) = std::thread::scope(|scope| {
            let recipes = scope.spawn(|| match std::fs::read(dir.join(FILE)) {
                Ok(bytes) => {
                    let mut keys = HashSet::new();
                    let mut states = GraphicsStates::default();
                    let whole = visit_listed(&bytes, |record| {
                        keys.insert(record.key_cached(&mut states));
                    });
                    Ok((keys, whole))
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => Ok((HashSet::new(), 0)),
                Err(error) => Err(error),
            });
            let shaders = scope.spawn(|| shader_index(&dir.join(SHADERS_FILE)));
            let quads = read_key_lines(dir, QUADS_FILE);
            let used = read_key_lines(dir, USED_FILE);
            (
                recipes.join().expect("catalog recipes reader panicked"),
                shaders.join().expect("catalog shaders reader panicked"),
                quads,
                used,
            )
        });
        let (keys, whole) = recipes_res?;
        let (shaders, shaders_whole) = shaders_res?;
        Ok(Self {
            keys,
            whole,
            shaders,
            shaders_whole,
            quads,
            used,
            pending_sync: false,
            seed: None,
        })
    }

    /// Whether the list and the shader store still hold the exact bytes a seed
    /// read ([`seed_disk`]) and end at their last whole record (no torn record
    /// follows). Replaced or rewritten since (even with equal length and
    /// unchanged timestamp), appended to by another instance sharing the cache
    /// folder, or unreadable: changed. True for an index not seeded, or
    /// checked already.
    fn still_seeded(&self, dir: &Path) -> bool {
        let Some(seed) = self.seed else { return true };
        seed.list.matches_at(&dir.join(FILE), self.whole)
            && seed.shaders.matches_at(&dir.join(SHADERS_FILE), self.shaders_whole)
    }
}

#[cfg(test)]
pub(super) fn test_recipe_bytes(records: &[&Record]) -> Vec<u8> {
    let mut bytes = TAG.to_vec();
    for record in records {
        let body = record.body();
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body);
    }
    bytes
}

#[cfg(test)]
pub(super) fn test_shader_bytes(shaders: &[&Shader]) -> Vec<u8> {
    let mut bytes = SHADERS_TAG.to_vec();
    for shader in shaders {
        let container = shader.container_vec();
        bytes.extend_from_slice(&(container.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&container);
    }
    bytes
}

#[cfg(test)]
pub(super) fn test_disk_read_keys(dir: &Path) -> io::Result<HashSet<String>> {
    Ok(Disk::read(dir)?.keys)
}

/// Seeds the cached on-disk catalog index from data already parsed during
/// startup preloading so the first [`save`] never re-reads or re-hashes it.
/// Only into an empty, uncontended index (`try_lock`); without fingerprints
/// (e.g. a startup read error other than a missing file), nothing is seeded
/// and the first save reads the files itself.
pub(crate) fn seed_disk(
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
    used: HashSet<String>,
    fingerprints: Option<SeedFingerprints>,
) -> bool {
    seed_disk_into(&DISK, keys, whole, shaders, shaders_whole, quads, used, fingerprints)
}

#[allow(clippy::too_many_arguments)]
fn seed_disk_into(
    disk: &Mutex<Option<Disk>>,
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
    used: HashSet<String>,
    fingerprints: Option<SeedFingerprints>,
) -> bool {
    let Some(fingerprints) = fingerprints else { return false };
    let mut guard = match disk.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    if guard.is_some() {
        return false;
    }
    *guard = Some(Disk {
        keys,
        whole,
        shaders,
        shaders_whole,
        quads,
        used,
        pending_sync: false,
        seed: Some(fingerprints),
    });
    true
}

fn open_at(path: &Path, whole: u64) -> io::Result<File> {
    let mut file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    file.set_len(whole)?;
    file.seek(SeekFrom::Start(whole))?;
    Ok(file)
}

fn buffered_writer<W: Write>(file: W) -> BufWriter<W> {
    BufWriter::with_capacity(CATALOG_BUFFER_CAPACITY, file)
}

/// Writes `bodies`, each behind its length, at `whole` of the file at
/// `path` (behind `tag` in a new file); the file's length then. Only calls
/// `sync_data` when `sync` is true so periodic 20s saves stay non-blocking.
fn append_with_sync<'a>(
    path: &Path,
    whole: u64,
    tag: &[u8; 8],
    bodies: impl Iterator<Item = &'a [u8]>,
    sync: bool,
) -> io::Result<u64> {
    let mut out = buffered_writer(open_at(path, whole)?);
    let end = write_records(&mut out, whole, tag, bodies).and_then(|end| {
        out.flush()?;
        Ok(end)
    });
    // Discard any unwritten buffer after an error. The next append starts
    // at the last valid boundary and rewrites the batch from there.
    let (file, _) = out.into_parts();
    let end = end?;
    if sync {
        file.sync_data()?;
    }
    Ok(end)
}

fn append_key_lines(dir: &Path, filename: &str, new_keys: &[String], sync: bool) -> io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(dir.join(filename))?;
    let payload: String = new_keys.iter().map(|key| format!("{key}\n")).collect();
    file.write_all(payload.as_bytes())?;
    if sync {
        file.sync_data()?;
    }
    Ok(())
}

fn sync_existing(path: &Path) -> io::Result<()> {
    match OpenOptions::new().write(true).open(path) {
        Ok(file) => file.sync_data(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn write_records<'a>(
    out: &mut impl Write,
    mut whole: u64,
    tag: &[u8; 8],
    bodies: impl Iterator<Item = &'a [u8]>,
) -> io::Result<u64> {
    if whole == 0 {
        out.write_all(tag)?;
        whole = tag.len() as u64;
    }
    for body in bodies {
        let len = u32::try_from(body.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pipeline catalog record exceeds u32 length"))?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(body)?;
        whole += 4 + u64::from(len);
    }
    Ok(whole)
}

fn append_shaders_with_sync(path: &Path, whole: u64, shaders: &[Arc<Shader>], sync: bool) -> io::Result<u64> {
    let bytes = shaders
        .iter()
        .map(|shader| {
            shader.container_bytes().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("container bytes of {} not held nor stored", shader.hash),
                )
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    append_with_sync(path, whole, SHADERS_TAG, bytes.iter().map(|b| &b[..]), sync)
}

/// Where each container lies in [`SHADERS_FILE`] (offset of its bytes and
/// their length), by the first 8 bytes of its BLAKE3, and how far the file
/// was read: the shader table lets go of a container once it is stored
/// ([`Shader::mark_persisted`]) and reads it back from here.
static SHADER_AT: Mutex<Option<(u64, HashMap<u64, (u64, u32)>)>> = Mutex::new(None);

/// Indexes the containers of [`SHADERS_FILE`] from `start` (0: the file's
/// beginning) into `at`; returns how far whole records go.
fn index_shaders_from(path: &Path, start: u64, at: &mut HashMap<u64, (u64, u32)>) -> io::Result<u64> {
    let mut file = File::open(path)?;
    let mut whole = start;
    if whole < SHADERS_TAG.len() as u64 {
        let mut tag = [0; SHADERS_TAG.len()];
        if !read_complete(&mut file, &mut tag)? || &tag != SHADERS_TAG {
            return Ok(0);
        }
        whole = SHADERS_TAG.len() as u64;
    } else {
        file.seek(SeekFrom::Start(whole))?;
    }
    let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
    let mut length = [0; 4];
    let mut body = Vec::new();
    while read_complete(&mut reader, &mut length)? {
        let len = u32::from_le_bytes(length);
        body.resize(len as usize, 0);
        if !read_complete(&mut reader, &mut body)? {
            break;
        }
        at.insert(short_hash(blake3::hash(&body)), (whole + 4, len));
        whole += 4 + u64::from(len);
    }
    Ok(whole)
}

fn read_container_at(path: &Path, offset: u64, len: u32) -> Option<Vec<u8>> {
    let mut file = File::open(path).ok()?;
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

/// The container whose BLAKE3 begins with `short`, read back from
/// [`SHADERS_FILE`] in the cache folder (checked against its hash).
pub(super) fn load_shader_bytes(short: u64) -> Option<Arc<[u8]>> {
    let path = super::blobs::dir()?.join(SHADERS_FILE);
    load_shader_bytes_in(&path, short)
}

fn load_shader_bytes_in(path: &Path, short: u64) -> Option<Arc<[u8]>> {
    let mut index = SHADER_AT.lock().unwrap_or_else(|e| e.into_inner());
    let (end, at) = index.get_or_insert_with(|| (0, HashMap::new()));
    for _ in 0..2 {
        if let Some(&(offset, len)) = at.get(&short) {
            if let Some(bytes) = read_container_at(path, offset, len)
                && short_hash(blake3::hash(&bytes)) == short
            {
                return Some(Arc::from(bytes));
            }
            // The file is not the one indexed: read it again from its start.
            at.clear();
            *end = 0;
        }
        match index_shaders_from(path, *end, at) {
            Ok(whole) => *end = whole,
            Err(e) => {
                tracing::warn!(error = %e, "shader containers: created-shaders.bin could not be read back");
                return None;
            }
        }
    }
    at.get(&short)
        .and_then(|&(offset, len)| read_container_at(path, offset, len))
        .filter(|bytes| short_hash(blake3::hash(bytes)) == short)
        .map(Arc::from)
}

#[cfg(test)]
fn append_shaders(path: &Path, whole: u64, shaders: &[Arc<Shader>]) -> io::Result<u64> {
    append_shaders_with_sync(path, whole, shaders, true)
}

/// Periodic catalog/used-keys save: appends selected pending sets using
/// `flush()` only (`sync_data()` deferred until [`save`] at end / preload exit).
pub(crate) fn save_periodic_parts(flush_catalog: bool, flush_used: bool) -> Option<io::Result<(usize, usize)>> {
    save_with_sync(flush_catalog, flush_used, false)
}

/// Periodic catalog save: appends both catalog and used keys using `flush()` only.
#[allow(dead_code)]
pub(crate) fn save_periodic() -> Option<io::Result<(usize, usize)>> {
    save_with_sync(true, true, false)
}

/// Final durable catalog save: appends all pending sets and calls `sync_data()` on disk files.
pub(crate) fn save() -> Option<io::Result<(usize, usize)>> {
    save_with_sync(true, true, true)
}

fn save_with_sync(flush_catalog: bool, flush_used: bool, sync: bool) -> Option<io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    if !flush_catalog && !flush_used && !sync {
        return None;
    }
    // Held over the writes: one save at a time.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let res = save_to_sync(
        dir,
        &mut disk,
        &NOTED,
        |path, whole, shaders| append_shaders_with_sync(path, whole, shaders, sync),
        flush_catalog,
        flush_used,
        sync,
    );
    if sync
        && let Some(disk_state) = disk.as_mut()
        && disk_state.pending_sync
        && !matches!(res, Some(Err(_)))
    {
        for name in [SHADERS_FILE, FILE, QUADS_FILE, USED_FILE] {
            if let Err(e) = sync_existing(&dir.join(name)) {
                return Some(Err(e));
            }
        }
        disk_state.pending_sync = false;
    }
    res
}

#[cfg(test)]
fn save_to(
    dir: &Path,
    disk: &mut Option<Disk>,
    noted: &Mutex<Option<Noted>>,
    append_shaders: impl FnOnce(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
) -> Option<io::Result<(usize, usize)>> {
    save_to_sync(dir, disk, noted, append_shaders, true, true, true)
}

fn save_to_sync(
    dir: &Path,
    disk: &mut Option<Disk>,
    noted: &Mutex<Option<Noted>>,
    append_shaders: impl FnOnce(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
    flush_catalog: bool,
    flush_used: bool,
    sync: bool,
) -> Option<io::Result<(usize, usize)>> {
    let (fresh, fresh_shaders, fresh_quads, fresh_used) = {
        let mut noted = noted.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        let (f, fs, fq) = if flush_catalog {
            CATALOG_DIRTY.store(false, Ordering::Release);
            (
                std::mem::take(&mut noted.fresh),
                std::mem::take(&mut noted.fresh_shaders),
                std::mem::take(&mut noted.fresh_quads),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let fu = if flush_used {
            USED_DIRTY.store(false, Ordering::Release);
            std::mem::take(&mut noted.fresh_used)
        } else {
            Vec::new()
        };
        (f, fs, fq, fu)
    };
    if fresh.is_empty() && fresh_shaders.is_empty() && fresh_quads.is_empty() && fresh_used.is_empty() {
        return None;
    }
    let put_back = |new_shaders: Vec<Arc<Shader>>,
                    new: Vec<(String, Vec<u8>)>,
                    new_quads: Vec<String>,
                    new_used: Vec<String>| {
        let restore_cat = !new_shaders.is_empty() || !new.is_empty() || !new_quads.is_empty();
        let restore_used = !new_used.is_empty();
        if let Some(noted) = noted.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            noted.fresh_shaders.extend(new_shaders);
            noted.fresh.extend(new);
            noted.fresh_quads.extend(new_quads);
            noted.fresh_used.extend(new_used);
            if restore_cat {
                CATALOG_DIRTY.store(true, Ordering::Release);
            }
            if restore_used {
                USED_DIRTY.store(true, Ordering::Release);
            }
        }
    };
    // A seed's boundaries and hashes are the files' at the start: read the
    // files instead if they changed since, rather than cut what another
    // instance appended off at them, or leave out what a replaced file no
    // longer holds ([`Disk::still_seeded`]).
    if disk.as_ref().is_some_and(|seeded| !seeded.still_seeded(dir)) {
        *disk = None;
    }
    if let Some(seeded) = disk.as_mut() {
        seeded.seed = None;
    }
    let disk = match disk {
        Some(disk) => disk,
        slot => match Disk::read(dir) {
            Ok(index) => slot.insert(index),
            Err(error) => {
                put_back(fresh_shaders, fresh, fresh_quads, fresh_used);
                return Some(Err(error));
            }
        },
    };
    let (new_shaders, stored_shaders): (Vec<_>, Vec<_>) =
        fresh_shaders.into_iter().partition(|s| !disk.shaders.contains(&s.hash));
    for shader in &stored_shaders {
        shader.mark_persisted();
    }
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    let new_used: Vec<_> = fresh_used.into_iter().filter(|key| !disk.used.contains(key)).collect();
    if !new_shaders.is_empty() {
        match append_shaders(&dir.join(SHADERS_FILE), disk.shaders_whole, &new_shaders) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(new_shaders.iter().map(|s| s.hash.clone()));
                for shader in &new_shaders {
                    shader.mark_persisted();
                }
                if !sync {
                    disk.pending_sync = true;
                }
            }
            Err(e) => {
                put_back(new_shaders, new, new_quads, new_used);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append_with_sync(&dir.join(FILE), disk.whole, TAG, new.iter().map(|(_, body)| body.as_slice()), sync) {
            Ok(whole) => {
                disk.whole = whole;
                if !sync {
                    disk.pending_sync = true;
                }
            }
            Err(e) => {
                put_back(Vec::new(), new, new_quads, new_used);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        match append_key_lines(dir, QUADS_FILE, &new_quads, sync) {
            Ok(()) => {
                disk.quads.extend(new_quads);
                if !sync {
                    disk.pending_sync = true;
                }
            }
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads, new_used);
                return Some(Err(e));
            }
        }
    }
    if !new_used.is_empty() {
        let added_used = new_used.len();
        match append_key_lines(dir, USED_FILE, &new_used, sync) {
            Ok(()) => {
                disk.used.extend(new_used);
                if !sync {
                    disk.pending_sync = true;
                }
                tracing::debug!(
                    added_used,
                    total_used = disk.used.len(),
                    "used pipelines: flushed newly drawn/dispatched keys"
                );
            }
            Err(e) => {
                put_back(Vec::new(), Vec::new(), Vec::new(), new_used);
                return Some(Err(e));
            }
        }
    }
    Some(Ok((count, disk.keys.len())))
}

fn read_complete(input: &mut impl Read, bytes: &mut [u8]) -> io::Result<bool> {
    match input.read_exact(bytes) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    }
}

/// Hash the saved containers in place in the read buffer. Only complete
/// records advance the append boundary, even when a length was torn.
fn shader_index(path: &Path) -> io::Result<(HashSet<String>, u64)> {
    let mut shaders = HashSet::new();
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok((shaders, 0)),
        Err(error) => return Err(error),
    };
    let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
    let mut tag = [0; SHADERS_TAG.len()];
    if !read_complete(&mut reader, &mut tag)? || &tag != SHADERS_TAG {
        return Ok((shaders, 0));
    }
    let mut whole = SHADERS_TAG.len() as u64;
    let mut length = [0; 4];
    while read_complete(&mut reader, &mut length)? {
        let len = u32::from_le_bytes(length);
        let mut left = len as usize;
        let mut hash = blake3::Hasher::new();
        while left > 0 {
            let bytes = reader.fill_buf()?;
            let count = left.min(bytes.len());
            if count == 0 {
                return Ok((shaders, whole));
            }
            hash.update(&bytes[..count]);
            reader.consume(count);
            left -= count;
        }
        shaders.insert(hash.finalize().to_hex()[..16].to_owned());
        whole += 4 + u64::from(len);
    }
    Ok((shaders, whole))
}

/// Visit only complete records, hashing each container once from its actual bytes.
#[cfg_attr(not(test), allow(dead_code))]
fn visit_shaders<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, &'a [u8])) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
        whole += 4 + container.len();
        visit(blake3::hash(container), container);
    }
    whole as u64
}

#[allow(dead_code)]
pub(crate) fn container_bytes() -> Vec<u8> {
    super::blobs::dir().and_then(|dir| std::fs::read(dir.join(SHADERS_FILE)).ok()).unwrap_or_default()
}

/// Parsed startup catalog inputs read from disk on initialization.
pub(crate) struct StartupCatalog {
    pub(crate) list_bytes: Vec<u8>,
    pub(crate) shader_bytes: Vec<u8>,
    pub(crate) quads: HashSet<String>,
    pub(crate) used: HashSet<String>,
    pub(crate) fingerprints: Option<SeedFingerprints>,
}

/// Reads `created-pipelines.bin`, `created-shaders.bin`, `quad-pipelines.txt`,
/// and `used-pipelines.txt` in parallel without copying recipe subobjects,
/// computing content fingerprints for `seed_disk` alongside the reads.
pub(crate) fn load_startup_catalog_with_whole() -> StartupCatalog {
    let Some(dir) = super::blobs::dir() else {
        return StartupCatalog {
            list_bytes: Vec::new(),
            shader_bytes: Vec::new(),
            quads: HashSet::new(),
            used: HashSet::new(),
            fingerprints: None,
        };
    };
    load_startup_catalog_in(dir)
}

fn load_startup_catalog_in(dir: &Path) -> StartupCatalog {
    std::thread::scope(|scope| {
        let recipes = scope.spawn(|| read_fingerprinted(&dir.join(FILE)));
        let shaders = scope.spawn(|| read_fingerprinted(&dir.join(SHADERS_FILE)));
        let quads_res = try_read_key_lines(dir, QUADS_FILE);
        let used_res = try_read_key_lines(dir, USED_FILE);
        let recipes_res = recipes.join().expect("startup catalog recipes thread panicked");
        let shaders_res = shaders.join().expect("startup catalog shaders thread panicked");
        match (recipes_res, shaders_res, quads_res, used_res) {
            (Ok((list_bytes, list_fp)), Ok((shader_bytes, shaders_fp)), Ok(quads), Ok(used)) => StartupCatalog {
                list_bytes,
                shader_bytes,
                quads,
                used,
                fingerprints: Some(SeedFingerprints { list: list_fp, shaders: shaders_fp }),
            },
            (recipes_res, shaders_res, quads_res, used_res) => {
                for (file, err) in [
                    (FILE, recipes_res.as_ref().err()),
                    (SHADERS_FILE, shaders_res.as_ref().err()),
                    (QUADS_FILE, quads_res.as_ref().err()),
                    (USED_FILE, used_res.as_ref().err()),
                ] {
                    if let Some(e) = err {
                        tracing::warn!(error = %e, file, "pipelines: catalog file could not be read for seeding");
                    }
                }
                StartupCatalog {
                    list_bytes: recipes_res.map(|(b, _)| b).unwrap_or_default(),
                    shader_bytes: shaders_res.map(|(b, _)| b).unwrap_or_default(),
                    quads: quads_res.unwrap_or_default(),
                    used: used_res.unwrap_or_default(),
                    fingerprints: None,
                }
            }
        }
    })
}

/// First 8 bytes of a BLAKE3 digest as big-endian `u64`, matching the 16
/// lowercase hex digits of `Shader::hash` without heap allocation.
fn short_hash(full: blake3::Hash) -> u64 {
    let bytes = full.as_bytes();
    u64::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]])
}

/// Lowercase 16-digit hex representation of a `u64` hash on the stack.
fn hex_u64(v: u64) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 16];
    for (i, byte) in v.to_be_bytes().into_iter().enumerate() {
        out[i * 2] = HEX[usize::from(byte >> 4)];
        out[i * 2 + 1] = HEX[usize::from(byte & 0x0f)];
    }
    out
}

/// The listed thread owns this index. Many recipes name the same shader: a
/// repeat should neither hash its bytes again nor contend with live creations.
pub(crate) struct ListedShaders<'a>(HashMap<u64, (blake3::Hash, &'a [u8], Option<Arc<Shader>>)>, u64);

impl<'a> ListedShaders<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        if !bytes.starts_with(SHADERS_TAG) {
            return Self(HashMap::new(), 0);
        }
        let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
        let mut whole = SHADERS_TAG.len();
        let mut containers = Vec::new();
        while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
            whole += 4 + container.len();
            containers.push(container);
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
        let mut entries = HashMap::with_capacity(containers.len());
        if containers.len() < 32 || threads <= 1 {
            for container in containers {
                let full = blake3::hash(container);
                entries.insert(short_hash(full), (full, container, None));
            }
        } else {
            let chunk_size = containers.len().div_ceil(threads);
            let hashed: Vec<Vec<(u64, blake3::Hash, &'a [u8])>> = std::thread::scope(|scope| {
                let handles: Vec<_> = containers
                    .chunks(chunk_size)
                    .map(|chunk| {
                        scope.spawn(move || {
                            chunk
                                .iter()
                                .map(|&container| {
                                    let full = blake3::hash(container);
                                    (short_hash(full), full, container)
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("listed shaders hashing thread panicked"))
                    .collect()
            });
            for chunk in hashed {
                for (short, full, container) in chunk {
                    entries.insert(short, (full, container, None));
                }
            }
        }
        // Where each lies in the file these bytes are: the shader table
        // reads a container back from there once it let it go.
        let base = bytes.as_ptr() as usize;
        let mut index = SHADER_AT.lock().unwrap_or_else(|e| e.into_inner());
        if index.as_ref().is_none_or(|(end, _)| *end <= whole as u64) {
            let at = entries
                .iter()
                .map(|(&short, &(_, container, _))| {
                    (short, ((container.as_ptr() as usize - base) as u64, container.len() as u32))
                })
                .collect();
            *index = Some((whole as u64, at));
        }
        drop(index);
        Self(entries, whole as u64)
    }

    pub(crate) fn whole(&self) -> u64 {
        self.1
    }

    pub(crate) fn shader_hashes(&self) -> HashSet<String> {
        self.0
            .keys()
            .map(|&h| {
                let buf = hex_u64(h);
                std::str::from_utf8(&buf).expect("ASCII hex").to_owned()
            })
            .collect()
    }

    pub(crate) fn resolve(&mut self, stage: &'static str, short: u64) -> Option<Arc<Shader>> {
        let (full, bytes, held) = self.0.get_mut(&short)?;
        let shader = held.get_or_insert_with(|| {
            let shader = super::shader_hashed(stage, bytes, *full);
            // Read from the file: stored already.
            shader.mark_persisted();
            shader
        });
        Some(shader.clone())
    }

    #[cfg(test)]
    fn resolve_hex(&mut self, stage: &'static str, short: &str) -> Option<Arc<Shader>> {
        let key = u64::from_str_radix(short, 16).ok()?;
        self.resolve(stage, key)
    }
}

/// Deduplicates identical raw graphics-state subobject slices across the
/// pipeline catalog into shared `Arc<GraphicsState>` instances paired with
/// their startup-scoped `GraphicsState::describe()` text. Both decoding and
/// formatting run once per distinct render state (~1.6k states across ~81k
/// graphics pipelines), `Pending` objects share the immutable state in memory,
/// and the temporary description strings are freed as soon as catalog loading
/// finishes (so cold-start unshared `GraphicsState`s never retain ~4 KiB each).
#[derive(Default)]
pub(crate) struct GraphicsStates<'a>(HashMap<&'a [u8], (Arc<GraphicsState>, String)>);

impl<'a> GraphicsStates<'a> {
    pub(crate) fn get(&mut self, raw: &'a [u8]) -> (Arc<GraphicsState>, &str) {
        let (state, described) = self.0.entry(raw).or_insert_with(|| {
            let built = decode_graphics_state(raw);
            let desc = built.describe();
            (Arc::new(built), desc)
        });
        (Arc::clone(state), described.as_str())
    }
}

/// Inline storage for a listed recipe's `(stage, short_hash)` pairs: avoids
/// heap allocation for all typical 1–4 stage pipelines while remaining
/// lossless for arbitrary stage counts.
#[derive(Clone)]
pub(crate) struct ShaderList {
    inline: [(&'static str, u64); 4],
    len: usize,
    overflow: Vec<(&'static str, u64)>,
}

impl ShaderList {
    const fn new() -> Self {
        Self { inline: [("", 0); 4], len: 0, overflow: Vec::new() }
    }

    fn push(&mut self, entry: (&'static str, u64)) {
        if self.overflow.is_empty() && self.len < self.inline.len() {
            self.inline[self.len] = entry;
            self.len += 1;
        } else {
            if self.overflow.is_empty() {
                self.overflow.extend_from_slice(&self.inline[..self.len]);
            }
            self.overflow.push(entry);
        }
    }

    pub(crate) fn as_slice(&self) -> &[(&'static str, u64)] {
        if self.overflow.is_empty() {
            &self.inline[..self.len]
        } else {
            self.overflow.as_slice()
        }
    }
}

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
#[allow(dead_code)]
pub(crate) fn quads() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| read_key_lines(dir, QUADS_FILE))
}

fn read_key_lines(dir: &Path, filename: &str) -> HashSet<String> {
    try_read_key_lines(dir, filename).unwrap_or_default()
}

fn try_read_key_lines(dir: &Path, filename: &str) -> io::Result<HashSet<String>> {
    let listed = match std::fs::read_to_string(dir.join(filename)) {
        Ok(listed) => listed,
        Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error),
    };
    Ok(listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect())
}

/// One creation read back from the file, borrowing its raw subobject bytes
/// zero-copy from the catalog buffer.
pub(crate) struct Listed<'a> {
    /// Stage and container hash (first 8 bytes of BLAKE3 as big-endian `u64`).
    shaders: ShaderList,
    /// A stream's validated raw subobject bytes; `None` if it was no stream.
    state: Option<&'a [u8]>,
}

impl<'a> Listed<'a> {
    pub(crate) fn shaders(&self) -> &[(&'static str, u64)] {
        self.shaders.as_slice()
    }

    /// The graphics state the title's call made of these subobjects,
    /// deduplicated across identical raw subobject slices via `cache`, paired
    /// with its preformatted `describe()` string (empty when there is no state).
    pub(crate) fn graphics_cached<'c>(
        &self,
        cache: &'c mut GraphicsStates<'a>,
    ) -> (Option<Arc<GraphicsState>>, &'c str) {
        match self.state {
            Some(raw) => {
                let (state, described) = cache.get(raw);
                (Some(state), described)
            }
            None => (None, ""),
        }
    }

    /// The graphics state decoded directly without deduplication.
    #[cfg(test)]
    fn graphics(&self) -> Option<Arc<GraphicsState>> {
        self.state.map(|raw| Arc::new(decode_graphics_state(raw)))
    }

    /// The key the title pipeline has across runs (`make::key_of`), reusing
    /// decoded graphics states and cached descriptions from `cache`.
    pub(crate) fn key_cached(&self, cache: &mut GraphicsStates<'a>) -> String {
        let (_, described) = self.graphics_cached(cache);
        self.key_with(described)
    }

    #[cfg(test)]
    fn key(&self) -> String {
        let described = self.graphics().map(|g| g.describe());
        self.key_with(described.as_deref().unwrap_or(""))
    }

    pub(crate) fn key_with(&self, described: &str) -> String {
        let shaders = self.shaders();
        let mut stack = [[0u8; 16]; 4];
        let mut heap = Vec::new();
        let hexes: &[[u8; 16]] = if shaders.len() <= stack.len() {
            for (slot, &(_, h)) in stack.iter_mut().zip(shaders) {
                *slot = hex_u64(h);
            }
            &stack[..shaders.len()]
        } else {
            heap.extend(shaders.iter().map(|&(_, h)| hex_u64(h)));
            &heap
        };
        super::make::key_of_described(
            shaders.iter().zip(hexes).map(|(&(stage, _), buf)| {
                (stage, std::str::from_utf8(buf).expect("ASCII hex"))
            }),
            described,
        )
    }
}

fn decode_graphics_state(raw: &[u8]) -> GraphicsState {
    let mut graphics = GraphicsState::default();
    let mut at = Reader(raw);
    while !at.0.is_empty() {
        let (Some(kind), Some(len)) = (at.u32(), at.u32()) else { break };
        let Some(data) = at.bytes(len as usize) else { break };
        if kind == INPUT_LAYOUT {
            let Some((names, fields)) = input_layout(data) else { continue };
            graphics.set_input_layout(names, fields);
        } else {
            // The type, then the data as the title had it at +4; the
            // room of the largest subobject, so a short record reads
            // zeros.
            let mut subobject = [0u8; 4 + 336];
            subobject[..4].copy_from_slice(&kind.to_le_bytes());
            let copy_len = data.len().min(336);
            subobject[4..4 + copy_len].copy_from_slice(&data[..copy_len]);
            // SAFETY: a whole subobject of any type the state reads.
            unsafe { graphics.read(kind, subobject.as_ptr()) };
        }
    }
    graphics
}

/// An input layout's semantic names and raw element fields from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<[u32; 6]>)> {
    let mut at = Reader(data);
    let count = at.u32()? as usize;
    // Each element takes at least 28 bytes (4-byte name length + six u32 fields);
    // bound the preallocation so a corrupt untrusted count cannot abort on OOM.
    let cap = count.min(at.0.len() / 28);
    let mut names = Vec::with_capacity(cap);
    let mut fields = Vec::with_capacity(cap);
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    Some((names, fields))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// One record's body, validated in place without copying subobject payloads.
fn listed(body: &[u8]) -> Option<Listed<'_>> {
    let mut at = Reader(body);
    let mut shaders = ShaderList::new();
    for _ in 0..at.u8()? {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, at.u64()?));
    }
    let state = match at.u8()? {
        0 => None,
        _ => {
            let raw = at.0;
            while !at.0.is_empty() {
                let _kind = at.u32()?;
                let len = at.u32()? as usize;
                let _ = at.bytes(len)?;
            }
            Some(raw)
        }
    };
    Some(Listed { shaders, state })
}

/// Visits each valid recipe in file order, returning the append boundary.
/// Process one at a time so the decoded graphics state of every earlier
/// recipe does not accumulate while the pending pipelines are made.
pub(crate) fn visit_listed<'a>(bytes: &'a [u8], mut visit: impl FnMut(Listed<'a>)) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some((len, record)) = at
        .u32()
        .and_then(|len| Some((len, at.bytes(len as usize)?)))
        .and_then(|(len, body)| listed(body).map(|l| (len, l)))
    {
        whole += 4 + len as usize;
        visit(record);
    }
    whole as u64
}

#[cfg(test)]
fn parse(bytes: &[u8]) -> (Vec<Listed<'_>>, u64) {
    let mut records = Vec::new();
    let whole = visit_listed(bytes, |record| records.push(record));
    (records, whole)
}

#[cfg(test)]
fn created_test_turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
#[path = "created/tests.rs"]
mod registration_tests;

#[cfg(test)]
#[path = "created/retry_tests.rs"]
mod retry_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_shaders_share_live_creations_and_ignore_a_torn_last_record() {
        let data = b"synthetic listed shader";
        let mut file = SHADERS_TAG.to_vec();
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        let whole = file.len();
        file.extend_from_slice(&12u32.to_le_bytes());
        file.push(9);
        let mut count = 0;
        assert_eq!(visit_shaders(&file, |_, _| count += 1), whole as u64);
        assert_eq!(count, 1);
        let live = super::super::shader("pixel", data);
        let mut stored = ListedShaders::new(&file);
        assert!(stored.resolve("pixel", short_hash(blake3::hash(b"absent"))).is_none());
        assert!(stored.resolve_hex("pixel", "not in the file").is_none());
        for _ in 0..2 { assert!(Arc::ptr_eq(&live, &stored.resolve_hex("pixel", &live.hash).unwrap())); }
    }

    #[test]
    fn listed_shaders_parallel_hashing_matches_sequential_and_records_whole() {
        let mut file = SHADERS_TAG.to_vec();
        let mut expected = HashMap::new();
        for i in 0u32..96 {
            let payload = format!("parallel-shader-container-{i:04}");
            let bytes = payload.as_bytes();
            file.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            file.extend_from_slice(bytes);
            let full = blake3::hash(bytes);
            expected.insert(short_hash(full), (full, bytes.to_vec()));
        }
        let whole = file.len() as u64;
        // Append a torn trailing record to verify `whole()` stops at the last complete entry.
        file.extend_from_slice(&64u32.to_le_bytes());
        file.extend_from_slice(b"torn");

        let stored = ListedShaders::new(&file);
        assert_eq!(stored.whole(), whole);
        assert_eq!(stored.shader_hashes().len(), 96);
        for (short, (full, payload)) in &expected {
            let entry = stored.0.get(short).expect("missing shader hash");
            assert_eq!(entry.0, *full);
            assert_eq!(entry.1, payload.as_slice());
        }
    }

    #[test]
    fn short_hash_and_hex_u64_match_blake3_prefix() {
        for input in [b"".as_slice(), b"a", b"shader container bytes", &[0xff; 64]] {
            let full = blake3::hash(input);
            let h = short_hash(full);
            let buf = hex_u64(h);
            assert_eq!(std::str::from_utf8(&buf).unwrap(), &full.to_hex()[..16]);
        }
        assert_eq!(std::str::from_utf8(&hex_u64(0)).unwrap(), "0000000000000000");
        assert_eq!(std::str::from_utf8(&hex_u64(0x0001_0203_abcd_ef09)).unwrap(), "00010203abcdef09");
        assert_eq!(std::str::from_utf8(&hex_u64(u64::MAX)).unwrap(), "ffffffffffffffff");
    }

    #[test]
    fn shader_list_handles_inline_and_overflow_stages() {
        let mut list = ShaderList::new();
        assert!(list.as_slice().is_empty());
        let items = [
            ("vertex", 1),
            ("pixel", 2),
            ("domain", 3),
            ("hull", 4),
            ("geometry", 5),
            ("mesh", 6),
        ];
        for (idx, &item) in items.iter().enumerate() {
            list.push(item);
            assert_eq!(list.as_slice(), &items[..=idx]);
        }
    }

    #[test]
    fn corrupt_input_layout_element_count_does_not_abort() {
        // Untrusted input-layout record with count = u32::MAX and only 4 bytes of payload
        // must fail cleanly inside `input_layout` and yield a default graphics state.
        let mut body = vec![0u8, 1u8]; // 0 shaders, has graphics state
        body.extend_from_slice(&INPUT_LAYOUT.to_le_bytes());
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&u32::MAX.to_le_bytes());
        let mut file = TAG.to_vec();
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&body);

        let mut seen = 0;
        let whole = visit_listed(&file, |record| {
            seen += 1;
            let state = record.graphics().expect("has graphics state");
            assert_eq!(state.describe(), GraphicsState::default().describe());
        });
        assert_eq!(seen, 1);
        assert_eq!(whole, file.len() as u64);
    }

    #[test]
    fn graphics_state_cache_shares_identical_states_and_matches_read_describe() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::PCSTR;

        let sem = CString::new("POSITION").unwrap();
        // Use console-only DXGI_FORMAT(118), which `pc_format` remaps to 45,
        // so removing `pc_format` from `set_input_layout` would fail this test.
        let elem = D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(sem.as_ptr().cast()),
            SemanticIndex: 0,
            Format: DXGI_FORMAT(118),
            InputSlot: 1,
            AlignedByteOffset: 12,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        };
        let layout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: &elem, NumElements: 1 };
        let mut layout_sub = [0u64; 3];
        layout_sub[0] = u64::from(INPUT_LAYOUT);
        let mut mask_sub = [0u8; 8];
        mask_sub[..4].copy_from_slice(&9u32.to_le_bytes());
        mask_sub[4..8].copy_from_slice(&0x55aa_u32.to_le_bytes());

        // Reference GraphicsState populated via GraphicsState::read (and mutating after describe).
        let mut expected = GraphicsState::default();
        let default_desc = expected.describe().to_owned();
        unsafe {
            layout_sub.as_mut_ptr().cast::<u8>().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(layout);
            assert!(expected.read(INPUT_LAYOUT, layout_sub.as_ptr().cast()));
            assert!(expected.read(9, mask_sub.as_ptr()));
        }
        assert_ne!(expected.describe(), default_desc, "describe output must reflect mutation");

        // Record two recipes with the same graphics state bytes and one with a different mask.
        let mut rec_a = Record::new(true);
        let mut rec_b = Record::new(true);
        let mut rec_c = Record::new(true);
        let s1 = super::super::shader("vertex", b"vs-a");
        let s2 = super::super::shader("pixel", b"ps-a");
        let s3 = super::super::shader("pixel", b"ps-b");
        rec_a.shader(&s1);
        rec_a.shader(&s2);
        rec_b.shader(&s1);
        rec_b.shader(&s3);
        rec_c.shader(&s1);
        rec_c.shader(&s2);
        let mut mask_sub_c = mask_sub;
        mask_sub_c[4..8].copy_from_slice(&0x1234_u32.to_le_bytes());
        unsafe {
            for rec in [&mut rec_a, &mut rec_b] {
                rec.subobject(INPUT_LAYOUT, layout_sub.as_ptr().cast(), 24);
                rec.subobject(9, mask_sub.as_ptr(), 8);
            }
            rec_c.subobject(INPUT_LAYOUT, layout_sub.as_ptr().cast(), 24);
            rec_c.subobject(9, mask_sub_c.as_ptr(), 8);
        }

        let mut file = TAG.to_vec();
        for body in [rec_a.body(), rec_b.body(), rec_c.body()] {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(&body);
        }
        let (recipes, whole) = parse(&file);
        assert_eq!(whole, file.len() as u64);
        assert_eq!(recipes.len(), 3);

        let mut cache = GraphicsStates::default();
        let g_a = recipes[0].graphics_cached(&mut cache).0.unwrap();
        let g_b = recipes[1].graphics_cached(&mut cache).0.unwrap();
        let g_c = recipes[2].graphics_cached(&mut cache).0.unwrap();
        assert!(Arc::ptr_eq(&g_a, &g_b), "identical state slices should share one Arc<GraphicsState>");
        assert!(!Arc::ptr_eq(&g_a, &g_c));
        assert_eq!(g_a.describe(), expected.describe());
        // Golden values captured for recipe `rec_a`
        // (vertex "vs-a", pixel "ps-a", POSITION DXGI_FORMAT(118)->45, mask 0x55aa):
        // any drift in key hashing or GraphicsState::describe() fails immediately.
        const GOLDEN_KEY: &str = "4c62d289523e020bb8d6062ef4017d4b";
        const GOLDEN_DESC: &str = concat!(
            "D3D12_BLEND_DESC { AlphaToCoverageEnable: BOOL(0), IndependentBlendEnable: BOOL(0), RenderTarget: [",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }, ",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }, ",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }, ",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }, ",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }, ",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }, ",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }, ",
            "D3D12_RENDER_TARGET_BLEND_DESC { BlendEnable: BOOL(0), LogicOpEnable: BOOL(0), SrcBlend: D3D12_BLEND(2), DestBlend: D3D12_BLEND(1), BlendOp: D3D12_BLEND_OP(1), SrcBlendAlpha: D3D12_BLEND(2), DestBlendAlpha: D3D12_BLEND(1), BlendOpAlpha: D3D12_BLEND_OP(1), LogicOp: D3D12_LOGIC_OP(4), RenderTargetWriteMask: 15 }] } ",
            "21930 ",
            "D3D12_RASTERIZER_DESC { FillMode: D3D12_FILL_MODE(3), CullMode: D3D12_CULL_MODE(3), FrontCounterClockwise: BOOL(0), DepthBias: 0, DepthBiasClamp: 0.0, SlopeScaledDepthBias: 0.0, DepthClipEnable: BOOL(1), MultisampleEnable: BOOL(0), AntialiasedLineEnable: BOOL(0), ForcedSampleCount: 0, ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE(0) } ",
            "D3D12_DEPTH_STENCIL_DESC { DepthEnable: BOOL(1), DepthWriteMask: D3D12_DEPTH_WRITE_MASK(1), DepthFunc: D3D12_COMPARISON_FUNC(2), StencilEnable: BOOL(0), StencilReadMask: 255, StencilWriteMask: 255, FrontFace: D3D12_DEPTH_STENCILOP_DESC { StencilFailOp: D3D12_STENCIL_OP(1), StencilDepthFailOp: D3D12_STENCIL_OP(1), StencilPassOp: D3D12_STENCIL_OP(1), StencilFunc: D3D12_COMPARISON_FUNC(8) }, BackFace: D3D12_DEPTH_STENCILOP_DESC { StencilFailOp: D3D12_STENCIL_OP(1), StencilDepthFailOp: D3D12_STENCIL_OP(1), StencilPassOp: D3D12_STENCIL_OP(1), StencilFunc: D3D12_COMPARISON_FUNC(8) } } ",
            "[\"\\\"POSITION\\\" 0 45 1 12 0 0\"] 0 0 ",
            "D3D12_RT_FORMAT_ARRAY { RTFormats: [DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0), DXGI_FORMAT(0)], NumRenderTargets: 0 } ",
            "0 DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }"
        );
        assert_eq!(g_a.describe(), GOLDEN_DESC);
        assert_eq!(recipes[0].key_cached(&mut cache), GOLDEN_KEY);
        assert_eq!(
            super::super::make::key_of_hashed(
                [("vertex", s1.hash.as_str()), ("pixel", s2.hash.as_str())].into_iter(),
                Some(&g_a),
            ),
            GOLDEN_KEY
        );
        for r in &recipes {
            assert_eq!(r.key_cached(&mut cache), r.key());
        }
    }

    #[test]
    #[ignore = "offline timing: LARP_LIST_BENCH_DIR is a private, populated pipeline cache"]
    fn compare_listed_shader_resolution() {
        use std::time::Instant;
        let Some(dir) = std::env::var_os("LARP_LIST_BENCH_DIR").map(std::path::PathBuf::from) else { return };
        let list_bytes = std::fs::read(dir.join(FILE)).unwrap();
        let recipes = parse(&list_bytes).0;
        let bytes = std::fs::read(dir.join(SHADERS_FILE)).unwrap();
        let mut expected = None;
        for fast in [false, true, true, false] {
            let began = Instant::now();
            let mut stored = ListedShaders::new(&bytes);
            let mut used = 0;
            let mut fingerprint = blake3::Hasher::new();
            for r in &recipes {
                for &(stage, short) in r.shaders() {
                    let s = if fast { stored.resolve(stage, short).unwrap() }
                        else { super::super::shader(stage, stored.0.get(&short).unwrap().1) };
                    fingerprint.update(s.stage.as_bytes());
                    fingerprint.update(s.hash.as_bytes());
                    used += 1;
                }
            }
            let digest = fingerprint.finalize();
            assert_eq!(expected.get_or_insert(digest), &digest);
            println!("listed resolver cached={fast} records={} references={used} containers={} ms={:.2}", recipes.len(), stored.0.len(), began.elapsed().as_secs_f64() * 1000.0);
        }
    }

    #[test]
    fn selective_used_flush_persists_without_forcing_catalog_and_keeps_seeded_separate() {
        let _turn = created_test_turn();
        let dir = registration_tests::TestDir::new();
        seed_used(["aaaa1111aaaa1111aaaa1111aaaa1111"]);
        assert!(is_seeded_used("aaaa1111aaaa1111aaaa1111aaaa1111"));
        assert!(!is_seeded_used("bbbb2222bbbb2222bbbb2222bbbb2222"));

        let noted: Mutex<Option<Noted>> = Mutex::new(Some(Noted::default()));
        {
            let mut n = noted.lock().unwrap();
            let entry = n.as_mut().unwrap();
            entry.fresh_quads.push("quad_key_pending".into());
            entry.fresh_used.push("aaaa1111aaaa1111aaaa1111aaaa1111".into());
            entry.fresh_used.push("cccc3333cccc3333cccc3333cccc3333".into());
            CATALOG_DIRTY.store(true, Ordering::Release);
            USED_DIRTY.store(true, Ordering::Release);
        }
        let mut disk: Option<Disk> = None;
        // Flushing only used-pipelines.txt leaves quad-pipelines.txt pending.
        let res = save_to_sync(&dir.0, &mut disk, &noted, |_, _, _| Ok(0), false, true, false);
        assert!(matches!(res, Some(Ok((0, 0)))));
        assert!(!used_waiting());
        assert!(catalog_waiting());
        let saved_used = read_key_lines(&dir.0, USED_FILE);
        assert!(saved_used.contains("aaaa1111aaaa1111aaaa1111aaaa1111"));
        assert!(saved_used.contains("cccc3333cccc3333cccc3333cccc3333"));
        assert!(read_key_lines(&dir.0, QUADS_FILE).is_empty());

        // Final full flush persists the pending quad key too.
        let res2 = save_to_sync(&dir.0, &mut disk, &noted, |_, _, _| Ok(0), true, true, true);
        assert!(matches!(res2, Some(Ok((0, 0)))));
        assert!(!catalog_waiting());
        assert!(read_key_lines(&dir.0, QUADS_FILE).contains("quad_key_pending"));

        *SEEDED_USED.write().unwrap() = None;
        HAS_SEEDED_USED.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod seed_tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-seed-{tag}-{}-{}-{seq}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn stored_short(container: &[u8]) -> u64 {
        u64::from_str_radix(&blake3::hash(container).to_hex()[..16], 16).unwrap()
    }

    /// A record body: its shaders by stage number and hash, then a stream
    /// with no subobjects (`stream`) or no stream.
    fn body(shaders: &[(u8, u64)], stream: bool) -> Vec<u8> {
        let mut body = vec![shaders.len() as u8];
        for (stage, hash) in shaders {
            body.push(*stage);
            body.extend_from_slice(&hash.to_le_bytes());
        }
        body.push(u8::from(stream));
        body
    }

    fn file_of(tag: &[u8; 8], bodies: &[&[u8]], torn: Option<(u32, &[u8])>) -> Vec<u8> {
        let mut file = tag.to_vec();
        for body in bodies {
            file.extend_from_slice(&(body.len() as u32).to_le_bytes());
            file.extend_from_slice(body);
        }
        if let Some((len, part)) = torn {
            file.extend_from_slice(&len.to_le_bytes());
            file.extend_from_slice(part);
        }
        file
    }

    /// What `load_startup_catalog_in` + `make::listed` reads and hands to
    /// [`seed_disk_into`], including the multi-stage container `same` check.
    fn seed_like_listed(dir: &Path, disk: &Mutex<Option<Disk>>) -> bool {
        let catalog = load_startup_catalog_in(dir);
        let Some(fingerprints) = catalog.fingerprints else {
            return false;
        };
        let mut stored = ListedShaders::new(&catalog.shader_bytes);
        let mut states = GraphicsStates::default();
        let mut keys = HashSet::new();
        let whole = visit_listed(&catalog.list_bytes, |listed| {
            let (graphics, described) = listed.graphics_cached(&mut states);
            let shaders: Option<Vec<Arc<Shader>>> =
                listed.shaders().iter().map(|&(stage, hash)| stored.resolve(stage, hash)).collect();
            let Some(shaders) = shaders else {
                keys.insert(listed.key_with(described));
                return;
            };
            // A container first resolved under another stage keeps that stage.
            let same = shaders.iter().zip(listed.shaders()).all(|(s, &(stage, _))| s.stage == stage);
            let p = super::super::make::Pending::new_described(shaders, graphics, described);
            keys.insert(if same { p.key().to_owned() } else { listed.key_with(described) });
        });
        seed_disk_into(
            disk,
            keys,
            whole,
            stored.shader_hashes(),
            stored.whole(),
            catalog.quads,
            catalog.used,
            Some(fingerprints),
        )
    }

    fn write_catalog(dir: &Path, key_files: bool) {
        let (c1, c2) = (b"first stored container".as_slice(), b"second stored container".as_slice());
        let (h1, h2) = (stored_short(c1), stored_short(c2));
        let unstored = stored_short(b"never stored");
        let a = body(&[(1, h1)], false);
        let b = body(&[(0, h2), (1, h1)], true);
        // A record naming a shader the store lacks: still listed (its key
        // counts), though the listed thread cannot queue it.
        let c = body(&[(0, unstored)], false);
        // `h1` again, now under stage 0 after `a` resolved it under stage 1:
        // the resolved shader keeps stage 1, so the record keeps its own key.
        let d = body(&[(0, h1)], false);
        let list = file_of(TAG, &[&a, &b, &c, &d], Some((64, &[1, 2, 3])));
        std::fs::write(dir.join(FILE), list).unwrap();
        let shaders = file_of(SHADERS_TAG, &[c1, c2], Some((100, &[9, 9, 9])));
        std::fs::write(dir.join(SHADERS_FILE), shaders).unwrap();
        if key_files {
            std::fs::write(dir.join(QUADS_FILE), "q1\n\nq2\n").unwrap();
            std::fs::write(dir.join(USED_FILE), "u1\n").unwrap();
        }
    }

    #[test]
    fn a_seeded_index_equals_the_one_a_save_reads() {
        let cases: [(&str, fn(&Path)); 4] = [
            ("full", |dir| write_catalog(dir, true)),
            ("no-key-files", |dir| write_catalog(dir, false)),
            ("wrong-tags", |dir| {
                std::fs::write(dir.join(FILE), b"NOTATAG1\x02\x00\x00\x00\x00\x00").unwrap();
                std::fs::write(dir.join(SHADERS_FILE), b"NOTATAG1\x01\x00\x00\x00\x07").unwrap();
                std::fs::write(dir.join(QUADS_FILE), "q\n").unwrap();
            }),
            ("empty", |_| {}),
        ];
        for (name, setup) in cases {
            let dir = temp_dir(name);
            setup(&dir);
            let disk = Mutex::new(None);
            assert!(seed_like_listed(&dir, &disk), "{name}: seeded");
            let seeded = disk.into_inner().unwrap().unwrap();
            let fingerprints = seeded.seed.unwrap_or_else(|| panic!("{name}: not left to check"));
            let expect_missing = name == "empty";
            assert_eq!(fingerprints.list == FileFingerprint::Missing, expect_missing, "{name}: {fingerprints:?}");
            assert_eq!(
                fingerprints.shaders == FileFingerprint::Missing,
                expect_missing,
                "{name}: {fingerprints:?}"
            );
            // Trusted only where no torn record or unknown tag follows the
            // last whole record: elsewhere the first save reads and repairs.
            assert_eq!(seeded.still_seeded(&dir), name == "empty", "{name}");
            let seeded = Disk { seed: None, ..seeded };
            let read = Disk::read(&dir).unwrap();
            assert_eq!(seeded, read, "{name}");
            if name == "full" {
                assert_eq!(seeded.keys.len(), 4);
                assert_eq!(seeded.shaders.len(), 2);
                assert!(seeded.whole > TAG.len() as u64);
                assert_eq!(seeded.quads.len(), 2);
                assert_eq!(seeded.used.len(), 1);
            }
            if name == "wrong-tags" || name == "empty" {
                assert_eq!((seeded.whole, seeded.shaders_whole), (0, 0));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_first_save_keeps_records_appended_since_the_seed() {
        let (ours, theirs, mine) = (body(&[(1, 1)], false), body(&[(1, 2)], false), body(&[(1, 3)], false));
        let noted_mine = || Mutex::new(Some(Noted { fresh: vec![("mine".to_owned(), mine.clone())], ..Noted::default() }));
        for grown in [false, true] {
            let dir = temp_dir(if grown { "grown" } else { "unchanged" });
            std::fs::write(dir.join(FILE), file_of(TAG, &[&ours], None)).unwrap();
            let seed = Mutex::new(None);
            assert!(seed_like_listed(&dir, &seed));
            let mut disk = seed.into_inner().unwrap();
            let before: &[&[u8]] = if grown {
                std::fs::write(dir.join(FILE), file_of(TAG, &[&ours, &theirs], None)).unwrap();
                &[&ours, &theirs]
            } else {
                &[&ours]
            };
            assert!(matches!(save_to(&dir, &mut disk, &noted_mine(), append_shaders), Some(Ok((1, _)))), "{grown}");
            let after: Vec<&[u8]> = before.iter().copied().chain([mine.as_slice()]).collect();
            assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), file_of(TAG, &after, None), "{grown}");
            let disk = disk.unwrap();
            assert!(disk.seed.is_none(), "{grown}: checked once");
            assert_eq!(disk.keys.len(), after.len(), "{grown}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_first_save_rereads_when_a_file_is_replaced_with_same_length_contents() {
        let a = super::super::shader("pixel", b"stored shader container A");
        let b = super::super::shader("pixel", b"stored shader container B");
        assert_eq!(a.container_vec().len(), b.container_vec().len());
        assert_ne!(a.hash, b.hash);
        for mode in ["renamed", "in-place", "in-place-same-mtime"] {
            let dir = temp_dir(&format!("replaced-{mode}"));
            let path = dir.join(SHADERS_FILE);
            let seeded = file_of(SHADERS_TAG, &[&a.container_vec()], None);
            std::fs::write(&path, &seeded).unwrap();
            let seed = Mutex::new(None);
            assert!(seed_like_listed(&dir, &seed));
            let mut disk = seed.into_inner().unwrap();
            assert!(disk.as_ref().unwrap().shaders.contains(&a.hash));
            assert!(disk.as_ref().unwrap().still_seeded(&dir), "mode={mode}");

            let replaced = file_of(SHADERS_TAG, &[&b.container_vec()], None);
            assert_eq!(replaced.len(), seeded.len());
            match mode {
                "renamed" => {
                    let staged = dir.join("staged.bin");
                    std::fs::write(&staged, &replaced).unwrap();
                    std::fs::rename(&staged, &path).unwrap();
                }
                "in-place" => {
                    let then = std::fs::metadata(&path).unwrap().modified().unwrap();
                    let mut file = OpenOptions::new().write(true).truncate(true).open(&path).unwrap();
                    file.write_all(&replaced).unwrap();
                    file.set_modified(then + std::time::Duration::from_secs(2)).unwrap();
                }
                "in-place-same-mtime" => {
                    let then = std::fs::metadata(&path).unwrap().modified().unwrap();
                    let mut file = OpenOptions::new().write(true).truncate(true).open(&path).unwrap();
                    file.write_all(&replaced).unwrap();
                    file.set_modified(then).unwrap();
                    assert_eq!(std::fs::metadata(&path).unwrap().modified().unwrap(), then);
                }
                _ => unreachable!(),
            }
            assert_eq!(std::fs::metadata(&path).unwrap().len(), seeded.len() as u64);
            assert!(!disk.as_ref().unwrap().still_seeded(&dir), "mode={mode}: replacement seen");

            let noted = Mutex::new(Some(Noted::default()));
            let mut record = Record::new(false);
            record.shader(&a);
            let key = super::super::make::key_of(std::iter::once((a.stage, a.hash.as_str())), None);
            noted.lock().unwrap().as_mut().unwrap().note(&key, &record, std::slice::from_ref(&a));
            assert!(matches!(save_to(&dir, &mut disk, &noted, append_shaders), Some(Ok((1, 1)))), "mode={mode}");

            let mut stored = Vec::new();
            visit_shaders(&std::fs::read(&path).unwrap(), |_, body| stored.push(body.to_vec()));
            assert_eq!(stored, [b.container_vec(), a.container_vec()], "mode={mode}: A written again");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn an_unreadable_file_is_an_error_and_seeds_nothing() {
        let dir = temp_dir("unreadable-list");
        std::fs::create_dir_all(dir.join(FILE)).unwrap();
        assert!(Disk::read(&dir).is_err());
        let disk = Mutex::new(None);
        assert!(!seed_like_listed(&dir, &disk));
        assert!(disk.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);

        let dir = temp_dir("unreadable-shaders");
        std::fs::create_dir_all(dir.join(SHADERS_FILE)).unwrap();
        assert!(Disk::read(&dir).is_err());
        assert!(!seed_like_listed(&dir, &disk));
        assert!(disk.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);

        let dir = temp_dir("unreadable-quads");
        write_catalog(&dir, false);
        std::fs::create_dir_all(dir.join(QUADS_FILE)).unwrap();
        assert!(!seed_like_listed(&dir, &disk));
        assert!(disk.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);

        let dir = temp_dir("unreadable-used");
        write_catalog(&dir, false);
        std::fs::create_dir_all(dir.join(USED_FILE)).unwrap();
        assert!(!seed_like_listed(&dir, &disk));
        assert!(disk.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_seed_never_replaces_an_index_or_waits_for_one() {
        let dir = temp_dir("present");
        write_catalog(&dir, true);
        let existing = Disk::read(&dir).unwrap();
        let disk = Mutex::new(Some(Disk::read(&dir).unwrap()));
        let other = HashSet::from(["other".to_owned()]);
        assert!(!seed_disk_into(
            &disk,
            other.clone(),
            1,
            other.clone(),
            1,
            other.clone(),
            other.clone(),
            Some(SeedFingerprints::default()),
        ));
        assert_eq!(disk.lock().unwrap().as_ref(), Some(&existing));

        // Held by a save reading the files: left to it (`try_lock` returns false).
        let empty = Mutex::new(None);
        let held = empty.lock().unwrap();
        assert!(!seed_disk_into(
            &empty,
            other.clone(),
            1,
            other.clone(),
            1,
            other.clone(),
            other,
            Some(SeedFingerprints::default()),
        ));
        drop(held);
        assert!(empty.lock().unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
