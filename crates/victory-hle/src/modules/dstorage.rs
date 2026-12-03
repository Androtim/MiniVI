//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! A request starts once it is submitted, not before: the title maps the
//! pages a batch is read into, and fills in their page lists, in its own
//! submit (`submit`).
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::HANDLE;
use windows_sys::Win32::Storage::FileSystem::{BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle};
use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, SetEvent};

use victory_formats::bcpack::{self, Tables};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

extern "system" fn release_file(this: *mut Instance<File>) -> u32 {
    // SAFETY: an instance we created and the caller/queue still holds.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        if walls_trace() > 0 {
            let mut files = WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(map) = files.as_mut() {
                map.remove(&(this as usize));
            }
        }
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

/// Retains a `File` COM reference for a queued or in-flight read request.
struct RetainedFile(*mut Instance<File>);

impl RetainedFile {
    fn retain(request: &Request) -> Option<Self> {
        if request.options & (MEMORY_SOURCE | PAGE_SOURCE) != 0 || request.source.is_null() {
            return None;
        }
        let file = request.source.cast::<Instance<File>>().cast_mut();
        add_ref_instance(file);
        Some(Self(file))
    }
}

impl Drop for RetainedFile {
    fn drop(&mut self) {
        release_file(self.0);
    }
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if out.is_null() {
        return E_POINTER;
    }
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    let kept = name.clone();
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let id = decoded::file_id_for_handle(&kept, &file);
    let files = Files::new(file, Io::chosen());
    let path = kept.encode_utf16().collect();
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File { files, id, path });
    if stream_log::on() {
        stream_log::line(format_args!("F\t{:x}\t{kept}", file as usize));
    }
    if walls_trace() > 0 {
        WALLS_FILES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(file as usize, kept);
    }
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let written = (0..capacity).map(|_| AtomicU64::new(0)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries, written },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    // An unnamed manual-reset event, reset when the record is retrieved.
    // SAFETY: plain event creation.
    let error_event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) } as usize;
    let mut lane = Lane::new(desc.priority, desc.capacity);
    lane.error_event = error_event;
    lanes.lanes.insert(id, lane);
    drop(lanes);
    let queue = Queue {
        id,
        error_event,
        source_type: desc.source_type,
        priority: desc.priority,
    };
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), queue),
    )
}

/// The title asks for 32 MiB and stops if this fails. Give PC worker threads
/// enough staging headroom (default 256 MiB) so multi-MB RPF chunks don't
/// starve the remaining cores.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    static FLOOR_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let floor = *FLOOR_MB.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_STAGING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
    }) << 20;
    tracing::info!(size, floor, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size).max(floor);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    files: Files,
    /// Stable 128-bit cache key derived from file identity, modification time,
    /// size, and normalized path; `None` if `GetFileInformationByHandle` failed
    /// (caching is skipped for that handle).
    id: Option<u128>,
    /// The path as the title named it, for error records.
    path: Vec<u16>,
}

/// How files are read (`VICTORY_DSTORAGE_IO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Io {
    /// `one`: all workers through the one handle, as before. The host does
    /// the reads of a handle one after the other.
    One,
    /// `handles`: a handle for each worker.
    Handles,
    /// `overlapped`: one handle, whose reads the host does side by side.
    Overlapped,
    /// `direct`: a handle for each worker, past the host's file cache.
    Direct,
}

impl Io {
    fn chosen() -> Io {
        static CHOSEN: OnceLock<Io> = OnceLock::new();
        *CHOSEN.get_or_init(|| {
            let io = match std::env::var("VICTORY_DSTORAGE_IO").as_deref().map(str::trim) {
                Ok("one") => Io::One,
                Ok("handles") => Io::Handles,
                Ok("overlapped") => Io::Overlapped,
                Ok("direct") => Io::Direct,
                _ => Io::DEFAULT,
            };
            tracing::info!(?io, "dstorage: how files are read (VICTORY_DSTORAGE_IO)");
            io
        })
    }

    const DEFAULT: Io = Io::Handles;
}

/// A file as the workers read it: the handle the title opened, and those
/// made from it when a worker first reads.
struct Files {
    first: std::fs::File,
    others: Box<[OnceLock<Option<std::fs::File>>]>,
    io: Io,
}

impl Files {
    fn new(first: std::fs::File, io: Io) -> Files {
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let others = match io {
            Io::One => 0,
            Io::Overlapped => 1,
            Io::Handles | Io::Direct => workers,
        };
        Files { first, others: (0..others).map(|_| OnceLock::new()).collect(), io }
    }

    #[cfg(test)]
    fn open_for_test(path: &str, io: Io) -> Files {
        Files::new(std::fs::File::open(path).unwrap(), io)
    }

    /// Reads at `offset`; as [`FileExt::seek_read`].
    fn read_at(&self, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
        use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED};
        let flags = match self.io {
            Io::One | Io::Handles => 0,
            Io::Overlapped => FILE_FLAG_OVERLAPPED,
            Io::Direct => FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
        };
        let other = match self.others.len() {
            0 => None,
            n => self.others[this_thread() % n].get_or_init(|| reopen(&self.first, flags)).as_ref(),
        };
        match (other, self.io) {
            (Some(file), Io::Overlapped) => read_overlapped(file, out, offset),
            (Some(file), Io::Direct) => read_direct(file, out, offset),
            (file, _) => file.unwrap_or(&self.first).seek_read(out, offset),
        }
    }
}

/// A number for this thread: 0 for the first that asks, and so on.
fn this_thread() -> usize {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    thread_local! {
        static NUMBER: usize = NEXT.fetch_add(1, Ordering::Relaxed) as usize;
    }
    NUMBER.with(|n| *n)
}

/// Another handle to `file`, for reading; `None` if the host gives none
/// (then the first one is used).
fn reopen(file: &std::fs::File, flags: u32) -> Option<std::fs::File> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
    // SAFETY: a file we hold open.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, flags) };
    if handle == INVALID_HANDLE_VALUE {
        tracing::warn!(error = %std::io::Error::last_os_error(), flags, "dstorage: a file could not be opened again");
        return None;
    }
    // SAFETY: a handle just opened, ours alone.
    Some(unsafe { std::fs::File::from_raw_handle(handle) })
}

/// A read through a handle opened for overlapped reads, waited for.
fn read_overlapped(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, ERROR_IO_PENDING, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;
    /// Set when this thread's read is done.
    struct Event(HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: our own event.
            unsafe { CloseHandle(self.0) };
        }
    }
    thread_local! {
        static DONE: Event =
            // SAFETY: a plain manual-reset event.
            Event(unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) });
    }
    DONE.with(|done| {
        if done.0.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let mut overlapped = OVERLAPPED { hEvent: done.0, ..Default::default() };
        overlapped.Anonymous.Anonymous.Offset = offset as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let len = out.len().min(1 << 30) as u32;
        let mut n = 0;
        // SAFETY: `out` and `overlapped` stay until the read is done, which
        // is waited for.
        let mut read = unsafe {
            ReadFile(file.as_raw_handle(), out.as_mut_ptr(), len, std::ptr::null_mut(), &mut overlapped)
        } != 0;
        let mut error = std::io::Error::last_os_error();
        if read || error.raw_os_error() == Some(ERROR_IO_PENDING as i32) {
            // SAFETY: as above.
            read = unsafe { GetOverlappedResult(file.as_raw_handle(), &overlapped, &mut n, 1) } != 0;
            error = std::io::Error::last_os_error();
        }
        match error.raw_os_error() {
            _ if read => Ok(n as usize),
            Some(code) if code == ERROR_HANDLE_EOF as i32 => Ok(0),
            _ => Err(error),
        }
    })
}

/// A read past the file cache: of the whole sectors around the bytes, into
/// a buffer of this thread's, unless `out` takes them as they are.
fn read_direct(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    /// Every disk's sectors are at most this; offsets, sizes and addresses
    /// are multiples of it.
    const SECTOR: usize = 4096;
    /// Read at a time.
    const MOST: usize = 1 << 20;
    let sector = SECTOR as u64;
    if offset % sector == 0 && out.len() % SECTOR == 0 && out.as_ptr() as usize % SECTOR == 0 {
        return read_overlapped(file, out, offset);
    }
    thread_local! {
        static BUFFER: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0; MOST + SECTOR]);
    }
    BUFFER.with_borrow_mut(|buffer| {
        let skip = buffer.as_ptr().align_offset(SECTOR);
        let before = (offset % sector) as usize;
        let len = (before + out.len()).next_multiple_of(SECTOR).min(MOST);
        let aligned = &mut buffer[skip..skip + len];
        let read = read_overlapped(file, aligned, offset - before as u64)?;
        let n = read.saturating_sub(before).min(out.len());
        out[..n].copy_from_slice(&aligned[before..before + n]);
        Ok(n)
    })
}

type FileRef = *const Instance<File>;

/// `IDStorageFile::Close` leaves the COM reference count intact so callers
/// (such as `ComPtr`) still call `IUnknown::Release` safely and in-flight
/// worker reads remain valid until the final release.
extern "system" fn file_close(_this: FileRef) {}

/// `IDStorageFile::GetFileInformation` (`FILE_VTABLE` slot `0x20`).
extern "system" fn file_get_file_information(
    this: FileRef,
    info: *mut BY_HANDLE_FILE_INFORMATION,
) -> HRESULT {
    use std::os::windows::io::AsRawHandle;
    if this.is_null() || info.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller holds a live COM reference to `Instance<File>`.
    let handle = unsafe { &*this }.state.files.first.as_raw_handle() as HANDLE;
    // SAFETY: `handle` is open for `File` and `info` points to writable `BY_HANDLE_FILE_INFORMATION`.
    if unsafe { GetFileInformationByHandle(handle, info) } != 0 {
        return S_OK;
    }
    match std::io::Error::last_os_error().raw_os_error() {
        Some(code) => (0x8007_0000_u32 | (code as u32 & 0xffff)) as i32,
        None => E_FAIL,
    }
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release_file as *const (),
    file_close as *const (),                  // 0x18
    file_get_file_information as *const (),   // 0x20
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
    /// For the log: when each entry was written ([`stream_log::now`]); 0
    /// once the title has seen it.
    written: Box<[AtomicU64]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    let done = status_result(this, index) != E_PENDING;
    if done && stream_log::on() {
        // SAFETY: as above.
        let written = &unsafe { &*this }.state.written;
        if let Some(at) = written.get(index as usize).map(|w| w.swap(0, Ordering::Relaxed)).filter(|&at| at != 0) {
            stream_log::line(format_args!("P\t{:x}\t{at}\t{}", this as usize, stream_log::now()));
        }
    }
    done
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler and its error event (0 if none
/// could be made).
struct Queue {
    id: u64,
    error_event: usize,
    source_type: u64,
    priority: i8,
}

impl Drop for Queue {
    fn drop(&mut self) {
        // Once closed no request finishes, so nothing sets the event after.
        close_lane(self.id);
        if self.error_event != 0 {
            // SAFETY: our own event.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.error_event as HANDLE) };
        }
    }
}

/// `DSTORAGE_ERROR_RECORD`, its `FirstFailure` flattened:
/// the HRESULT, the command type, then the arm of its union for a request
/// (`EnqueueRequest`'s parameters), the only command that fails here.
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorRecord {
    /// Failed requests since the last `RetrieveErrorRecord`.
    failure_count: u32,
    _pad: u32,
    hresult: HRESULT,
    /// `DSTORAGE_COMMAND_TYPE`.
    command_type: i32,
    options: u64,
    destination: *mut c_void,
    destination_size: u32,
    /// For a file source, the file's path (`MAX_PATH`).
    filename: [u16; 260],
    file_offset: u64,
    /// For a memory source.
    source: *const c_void,
    source_size: u32,
    tag: u64,
    /// `DSTORAGE_REQUEST_MAX_NAME`.
    name: [u8; 64],
}

/// `DSTORAGE_COMMAND_TYPE_NONE` and `_REQUEST`.
const COMMAND_NONE: i32 = -1;
const COMMAND_REQUEST: i32 = 0;

impl ErrorRecord {
    /// No failure: a zero count and no command.
    fn none() -> ErrorRecord {
        // SAFETY: plain data; zero (null pointers) is a valid value.
        let mut record: ErrorRecord = unsafe { std::mem::zeroed() };
        record.command_type = COMMAND_NONE;
        record
    }

    /// The record of a failed request, read while it has not completed:
    /// its name and file are still the title's to read.
    fn of(request: &Request, hresult: HRESULT) -> ErrorRecord {
        let mut record = ErrorRecord {
            hresult,
            command_type: COMMAND_REQUEST,
            options: request.options,
            destination: request.destination,
            destination_size: request.destination_size,
            source_size: request.source_size,
            tag: request.tag,
            ..ErrorRecord::none()
        };
        if request.options & (MEMORY_SOURCE | PAGE_SOURCE) != 0 {
            record.source = request.source;
        } else if !request.source.is_null() {
            // SAFETY: a file object we created; the title keeps it open.
            let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
            let path = &file.path;
            let n = path.len().min(record.filename.len() - 1);
            record.filename[..n].copy_from_slice(&path[..n]);
            record.file_offset = request.offset;
        }
        if !request.name.is_null() {
            // SAFETY: the title's NUL-terminated name, valid until completion.
            let name = unsafe { CStr::from_ptr(request.name) }.to_bytes();
            let n = name.len().min(record.name.len() - 1);
            record.name[..n].copy_from_slice(&name[..n]);
        }
        record
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// Concurrent CPU-heavy BCPack decodes in flight and cap so the remaining
    /// workers stay free for fast non-BCPack geometry/interior/phone reads and
    /// render/submit threads (`VICTORY_DSTORAGE_BCPACK_CAP=0` disables cap).
    bcpack_in_flight: usize,
    bcpack_limit: usize,
    /// A start waited for staging space or BCPack concurrency cap since the last finish.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    since: Option<std::time::Instant>,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, Read)>,
    statuses: VecDeque<(u64, Status)>,
    running: BTreeSet<u64>,
    failures: BTreeMap<u64, HRESULT>,
    /// The queue's error event, and the failures since the title last
    /// retrieved them: how many, and the first in enqueue order with its
    /// sequence number.
    error_event: usize,
    errors: (u32, Option<(u64, Box<ErrorRecord>)>),
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    request: Request,
    note: Note,
    staging: u64,
    _file: Option<RetainedFile>,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

fn parse_bcpack_limit(value: Option<&str>, workers: usize) -> usize {
    match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => (workers / 2).max(2),
    }
}

fn configured_workers() -> usize {
    match std::env::var("VICTORY_DSTORAGE_WORKERS")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    {
        Some(n) if n > 0 => n as usize,
        _ => std::thread::available_parallelism().map_or(4, |n| n.get()),
    }
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Scheduler> = OnceLock::new();
    static STARTED: OnceLock<bool> = OnceLock::new();
    let workers = configured_workers();
    let scheduler = SCHEDULER.get_or_init(|| Scheduler {
        lanes: Mutex::new(Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging: STAGING,
            bcpack_in_flight: 0,
            bcpack_limit: parse_bcpack_limit(
                std::env::var("VICTORY_DSTORAGE_BCPACK_CAP").ok().as_deref(),
                workers,
            ),
            starved: false,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            since: None,
        }),
        work: Condvar::new(),
        finished: Condvar::new(),
    });
    let started = STARTED.get_or_init(|| {
        // As many workers as processors (`VICTORY_DSTORAGE_WORKERS=<n>`: that many), below
        // normal priority (`VICTORY_DSTORAGE_PRIORITY=<-2..2>`, 0: normal, as before
        // 2026-11-27). While a scene streams in, all of them unpack at once: in a crowded
        // cutscene (timeline tl5, 176 s into a new game, 62 ms a frame) 16 workers ran 10 ms
        // a frame each beside 8 listing threads of 20 ms, and the threads a frame waits for
        // stood "woken, not running yet" for 9.5 ms of each frame's chain. Below them in
        // priority the workers take the processors nobody of the frame wants. The process
        // runs above normal (`runtime::ahead_of_other_programs`), so they still come before
        // other programs' threads.
        let priority = std::env::var("VICTORY_DSTORAGE_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map_or(-1, |p| p.clamp(-2, 2));
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(move || {
                        #[cfg(windows)]
                        if priority != 0 {
                            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
                            // SAFETY: this thread's own priority.
                            unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                        }
                        work(scheduler)
                    })
                    .is_ok()
            })
            .count();
        if started == 0 {
            tracing::warn!("dstorage: no worker thread could start");
            return false;
        }
        tracing::info!(workers = started, priority, "dstorage: workers (VICTORY_DSTORAGE_WORKERS, VICTORY_DSTORAGE_PRIORITY)");
        true
    });
    started.then_some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The walls trace (`VICTORY_WALLS_TRACE`): 0 or unset: off; 1: a line for
/// every read request that fails, with its file; 2: for every request (the
/// list of a launch's reads, by file and offset, is what a launch with the
/// first room's walls and one without are compared by).
fn walls_trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_WALLS_TRACE").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0)
    })
}

/// The files opened, by the address of our file object, with their paths
/// (for the walls trace: a request names its file by that address).
static WALLS_FILES: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);

/// The walls trace's line for a request that is done.
fn walls_request(request: &Request, result: &Result<(), HRESULT>, started: std::time::Instant) {
    let level = walls_trace();
    if level == 0 || (level == 1 && result.is_ok()) {
        return;
    }
    let file = if request.options & MEMORY_SOURCE != 0 {
        "memory".to_string()
    } else if request.options & PAGE_SOURCE != 0 {
        "pages".to_string()
    } else {
        let files = WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner());
        let source = request.source as usize;
        files
            .as_ref()
            .and_then(|map| map.get(&source))
            .cloned()
            .unwrap_or_else(|| "?".to_string())
    };
    let hr = match result {
        Ok(()) => 0,
        Err(hr) => *hr as u32,
    };
    tracing::info!(
        file,
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        to_pages = request.options & PAGE_DESTINATION != 0,
        options = format_args!("{:#x}", request.options),
        ms = started.elapsed().as_millis() as u64,
        ok = result.is_ok(),
        hr = format_args!("{hr:#010x}"),
        "walls trace: a read request is done"
    );
}

/// The streaming log (`VICTORY_DSTORAGE_LOG=<file>`): a line for every
/// request (`R`: queue, number, file, offset, source bytes, destination
/// bytes, options, when enqueued, submitted, started, done, result), every
/// status entry written (`S`: array, number, when enqueued, when written),
/// the title's first look at it after (`P`: array, when written, when
/// seen), every file opened (`F`), and each second what the title's mapping
/// calls cost (`M`, `xmem::map_costs`). Times are milliseconds since the
/// Unix epoch.
pub(crate) mod stream_log {
    use super::*;
    use std::io::Write;

    type Log = Mutex<std::io::BufWriter<std::fs::File>>;

    fn log() -> Option<&'static Log> {
        static LOG: OnceLock<Option<Log>> = OnceLock::new();
        LOG.get_or_init(|| {
            let path = std::env::var_os("VICTORY_DSTORAGE_LOG")?;
            let file = std::fs::File::create(&path).ok()?;
            std::thread::spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    if let Some(costs) = super::super::xmem::map_costs() {
                        line(format_args!("M\t{}\t{costs}", now()));
                    }
                    if let Some(log) = log() {
                        let _ = log.lock().unwrap_or_else(|e| e.into_inner()).flush();
                    }
                }
            });
            Some(Mutex::new(std::io::BufWriter::with_capacity(1 << 20, file)))
        })
        .as_ref()
    }

    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_DSTORAGE_LOG").is_some())
    }

    /// Milliseconds since the Unix epoch.
    pub(super) fn now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |t| t.as_millis() as u64)
    }

    pub(super) fn line(text: std::fmt::Arguments) {
        if let Some(log) = log() {
            let _ = writeln!(log.lock().unwrap_or_else(|e| e.into_inner()), "{text}");
        }
    }

    pub(super) fn request(job: &Job, started: std::time::Instant, result: &Result<(), HRESULT>) {
        if !on() {
            return;
        }
        let now = now();
        let ago = |t: Option<std::time::Instant>| now - t.map_or(0, |t| t.elapsed().as_millis() as u64);
        let r = &job.request;
        line(format_args!(
            "R\t{}\t{}\t{:x}\t{}\t{}\t{}\t{:x}\t{}\t{}\t{}\t{now}\t{:x}",
            job.lane,
            job.seq,
            r.source as usize,
            r.offset,
            r.source_size,
            r.destination_size,
            r.options,
            ago(job.note.enqueued),
            ago(job.note.submitted),
            ago(Some(started)),
            result.err().unwrap_or(0)
        ));
    }
}

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut lanes = scheduler.lock();
    loop {
        let Some(job) = lanes.start() else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        let started = std::time::Instant::now();
        let traced = Traced::start(&job);
        let reading = victory_gpu::timeline::span("streaming: a request");
        let result = execute(&job.request);
        reading.end();
        walls_request(&job.request, &result, started);
        stream_log::request(&job, started, &result);
        if let Some(traced) = traced {
            traced.end(&job, &result);
        }
        lanes = scheduler.lock();
        lanes.finish(&job, result);
        lanes.count(&job, started);
        if std::mem::take(&mut lanes.starved) {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
    }
}

impl Lanes {
    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            let cache = decoded::stats();
            tracing::debug!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers = format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                cache_hits = cache.hits,
                cache_misses = cache.misses,
                cache_mb = cache.mb,
                cache_evictions = cache.evictions,
                waiting,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// Starts the next eligible read of the class with the least virtual time,
    /// from its lane that has started the fewest bytes, skipping lanes whose
    /// head request is blocked on staging room or the BCPack concurrency cap so
    /// smaller/plain reads are not stalled at head-of-line.
    fn start(&mut self) -> Option<Job> {
        let bcpack_full = self.bcpack_in_flight >= self.bcpack_limit;
        let can_run = |l: &Lane| -> bool {
            let Some((_, Read { request, .. })) = l.reads.front() else {
                return false;
            };
            if bcpack_full && request.options & BCPACK != 0 {
                return false;
            }
            let staging = staging_bytes(request);
            self.staged == 0 || self.staged + staging <= self.staging
        };
        let (_, class) = self
            .lanes
            .values()
            .filter(|l| can_run(l))
            .map(|l| (self.clock[l.class], l.class))
            .min()
            .or_else(|| {
                if self.lanes.values().any(|l| !l.reads.is_empty()) {
                    self.starved = true;
                    if !bcpack_full {
                        self.refused += 1;
                    }
                }
                None
            })?;
        let (_, _, id) = self
            .lanes
            .iter()
            .filter(|(_, l)| l.class == class && can_run(l))
            .filter_map(|(&id, l)| Some((l.clock, l.reads.front()?.0, id)))
            .min()?;
        let lane = self.lanes.get_mut(&id)?;
        let (seq, Read { request, note, _file }) = lane.reads.pop_front()?;
        let staging = staging_bytes(&request);
        lane.running.insert(seq);
        self.staged += staging;
        if request.options & BCPACK != 0 {
            self.bcpack_in_flight += 1;
        }
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            request,
            note,
            staging,
            _file,
        })
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        self.staged -= job.staging;
        if job.request.options & BCPACK != 0 {
            self.bcpack_in_flight = self.bcpack_in_flight.saturating_sub(1);
        }
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
                lane.failed(job, hr);
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers; `early` when the
    /// title has not asked for it ([`queue`]).
    fn submit(&mut self, id: u64, early: bool) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        trace_batch(id, &lane.unsubmitted, early);
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(mut read) => {
                    read.note.submitted(&read.request, early);
                    lane.reads.push_back((seq, read));
                }
                Command::Status(status) => lane.statuses.push_back((seq, status)),
            }
        }
        lane.flush();
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeSet::new(),
            failures: BTreeMap::new(),
            error_event: 0,
            errors: (0, None),
            closed: false,
        }
    }

    /// Counts a failed request for the error record, keeps it if it was
    /// enqueued before the first one kept, and sets the error event.
    /// Nothing is cancelled here (`cancel_with_tag`), so no cancelled
    /// request is counted.
    fn failed(&mut self, job: &Job, hresult: HRESULT) {
        let (count, first) = &mut self.errors;
        *count = count.saturating_add(1);
        if first.as_ref().is_none_or(|(seq, _)| job.seq < *seq) {
            *first = Some((job.seq, Box::new(ErrorRecord::of(&job.request, hresult))));
        }
        if self.error_event != 0 {
            // SAFETY: the queue's event, open while its lane is.
            unsafe { SetEvent(self.error_event as HANDLE) };
        }
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first().copied()).any(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            if stream_log::on() {
                let at = stream_log::now();
                stream_log::line(format_args!("S\t{:x}\t{seq}\t{}\t{at}", status.array as usize, status.enqueued));
                status.written().store(at, Ordering::Relaxed);
            }
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    lane.unsubmitted.clear();
    lane.reads.clear();
    lane.statuses.clear(); // releases their arrays
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
const PAGE_SOURCE: u64 = 1 << 23;
// Bits 5-20 select a further transform, bit 23 (`PAGE_SOURCE`) a source in
// physical pages; the title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Read),
    Status(Status),
}

/// An enqueued request, and what the trace knows of it.
struct Read {
    request: Request,
    note: Note,
    _file: Option<RetainedFile>,
}

/// The streaming trace (`VICTORY_DSTORAGE_TRACE`): 0 or unset: off; 1: a
/// line for every batch, and for every request whose page list, or whose
/// pages' mapping, changed when it should not have, or whose bytes another
/// running request writes too; 2: a line for every request.
fn trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_TRACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    })
}

/// When a request was enqueued and submitted, and what its page list held
/// then (a hash; 0 without a list). Only filled in for the trace, but for
/// `early`.
#[derive(Clone, Copy, Default)]
struct Note {
    enqueued: Option<std::time::Instant>,
    at_enqueue: u64,
    submitted: Option<std::time::Instant>,
    at_submit: u64,
    /// Started before the title's submit.
    early: bool,
}

impl Note {
    fn enqueued(request: &Request) -> Note {
        match trace() {
            0 if stream_log::on() => Note { enqueued: Some(std::time::Instant::now()), ..Note::default() },
            0 => Note::default(),
            _ => Note {
                enqueued: Some(std::time::Instant::now()),
                at_enqueue: list_hash(request),
                ..Note::default()
            },
        }
    }

    fn submitted(&mut self, request: &Request, early: bool) {
        self.early = early;
        if trace() > 0 || stream_log::on() {
            self.submitted = Some(std::time::Instant::now());
        }
        if trace() > 0 {
            self.at_submit = list_hash(request);
        }
    }
}

/// A hash of the page numbers a request's list holds now; 0 without one.
fn list_hash(request: &Request) -> u64 {
    list_of(request).map_or(0, |pages| {
        // FNV-1a; never 0.
        pages.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &p| (h ^ p as u64).wrapping_mul(0x100_0000_01b3)) | 1
    })
}

/// The page numbers a request's list holds now.
fn list_of(request: &Request) -> Option<Vec<usize>> {
    (request.options & PAGE_DESTINATION != 0 && !request.destination.is_null()).then(|| {
        let (offset, len) = Traced::bytes(request);
        read_list(request.destination.cast(), offset, len)
    })
}

/// The trace's line for a batch: how much of it goes to pages, and how many
/// of those lists the title filled in since it enqueued them (its protocol:
/// most of them; a batch started `early` runs on what they held before).
fn trace_batch(queue: u64, commands: &[Command], early: bool) {
    if trace() == 0 {
        return;
    }
    let reads = || {
        commands.iter().filter_map(|c| match c {
            Command::Read(read) => Some(read),
            Command::Status(_) => None,
        })
    };
    let (mut to_pages, mut filled, mut empty) = (0, 0, 0);
    for read in reads().filter(|r| r.request.options & PAGE_DESTINATION != 0) {
        to_pages += 1;
        filled += usize::from(list_hash(&read.request) != read.note.at_enqueue);
        empty += usize::from(list_of(&read.request).is_some_and(|l| l.contains(&0)));
    }
    tracing::info!(
        queue,
        early,
        commands = commands.len(),
        to_pages,
        lists_filled_since_enqueued = filled,
        lists_not_filled = empty,
        oldest_ms = reads().next().and_then(|r| r.note.enqueued).map_or(0, |t| t.elapsed().as_millis() as u64),
        "dstorage trace: a batch"
    );
}

/// The bytes of pages that running requests write, for the trace: by page
/// number, the request and its bytes in the page.
type Writers = HashMap<usize, Vec<(u64, usize, usize)>>;
static WRITERS: Mutex<Option<Writers>> = Mutex::new(None);

/// A running request in the trace.
struct Traced {
    pages: Vec<usize>,
    at_start: u64,
    shown: Vec<(usize, usize)>,
}

impl Traced {
    fn start(job: &Job) -> Option<Traced> {
        if trace() == 0 {
            return None;
        }
        let at_start = list_hash(&job.request);
        let pages = list_of(&job.request).unwrap_or_default();
        let (offset, len) = Traced::bytes(&job.request);
        {
            let mut writers = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
            let writers = writers.get_or_insert_with(Writers::new);
            for (i, &page) in pages.iter().enumerate().filter(|(_, p)| **p != 0) {
                let from = offset.max(i * PAGE) - i * PAGE;
                let to = (offset + len).min((i + 1) * PAGE) - i * PAGE;
                let others = writers.entry(page).or_default();
                for &(other, a, b) in others.iter().filter(|&&(_, a, b)| a < to && from < b) {
                    tracing::warn!(
                        page,
                        from,
                        to,
                        seq = job.seq,
                        other,
                        other_from = a,
                        other_to = b,
                        "dstorage trace: two running requests write the same bytes of a page"
                    );
                }
                others.push((job.seq, from, to));
            }
        }
        let shown = super::xmem::pages_shown(&pages, offset, len);
        Some(Traced { pages, at_start, shown })
    }

    /// Where in its first page a request's destination starts, and its size.
    fn bytes(request: &Request) -> (usize, usize) {
        ((request.page_offset & 0xffff) as usize, request.destination_size as usize)
    }

    fn end(self, job: &Job, result: &Result<(), HRESULT>) {
        let (offset, len) = Traced::bytes(&job.request);
        let at_end = list_hash(&job.request);
        let moved = super::xmem::pages_shown(&self.pages, offset, len) != self.shown;
        {
            let mut writers = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
            let writers = writers.get_or_insert_with(Writers::new);
            for page in &self.pages {
                if let Some(others) = writers.get_mut(page) {
                    others.retain(|w| w.0 != job.seq);
                    if others.is_empty() {
                        writers.remove(page);
                    }
                }
            }
        }
        let note = &job.note;
        // A request of the title's submit: its list is filled in by then,
        // and stays.
        let late = note.at_submit != self.at_start || self.at_start != at_end;
        if trace() < 2 && !late && !moved && !note.early && result.is_ok() {
            return;
        }
        let since = |t: Option<std::time::Instant>| t.map_or(0, |t| t.elapsed().as_millis() as u64);
        tracing::info!(
            seq = job.seq,
            queue = job.lane,
            early = note.early,
            list = format_args!("{:p}", job.request.destination),
            page_offset = job.request.page_offset,
            size = len,
            enqueued_ms_ago = since(note.enqueued),
            submitted_ms_ago = since(note.submitted),
            at_enqueue = format_args!("{:016x}", note.at_enqueue),
            at_submit = format_args!("{:016x}", note.at_submit),
            at_start = format_args!("{:016x}", self.at_start),
            at_end = format_args!("{at_end:016x}"),
            list_changed_late = late,
            mapping_changed = moved,
            first_page = self.pages.first().copied().unwrap_or(0),
            ok = result.is_ok(),
            "dstorage trace: a request"
        );
    }
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// For the log.
    enqueued: u64,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }

    fn written(&self) -> &AtomicU64 {
        // SAFETY: as above.
        &unsafe { &*self.array }.state.written[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let _file = RetainedFile::retain(&request);
    let note = Note::enqueued(&request);
    queue(this, Command::Read(Read { request, note, _file }));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    let enqueued = stream_log::now();
    queue(this, Command::Status(Status { array, index, enqueued }));
}

/// Whether a queue submits itself once half of it is enqueued
/// (`VICTORY_DSTORAGE_HALF=1`), as DirectStorage for the PC does and as ours
/// did. The title's batches (up to 4,095 requests, in queues of 4,159) hold
/// more than half now and then, and it maps the pages they go to and fills
/// in their page lists in its own submit, after it has enqueued them all
/// (image +0xe88f0: the batch's mapping list first, at +0xf2c470, which
/// writes the page lists at +0x55aa6a0; then the status entry; then our
/// submit). So 2,079 requests, three or four times a load, ran on lists of
/// page 0, or, worse, of the pages the addresses had shown before: their
/// data went into whatever those pages belonged to by then, and the pages it
/// was for stayed as they were.
fn half_submits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSTORAGE_HALF").is_some_and(|v| v == "1"))
}

/// Adds a command to the queue; blocks while the queue is full. A queue
/// that is full of commands nobody submitted submits itself, since nothing
/// else could make room.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return; // closed: dropped (a status releases its array)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        if !lane.unsubmitted.is_empty() && lane.reads.is_empty() && lane.running.is_empty() {
            tracing::warn!(
                queue = id,
                commands = lane.unsubmitted.len(),
                "dstorage: a queue full of commands that are not submitted submits itself"
            );
            lanes.submit(id, true);
            scheduler.work.notify_all();
            continue;
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
    if half_submits() && lane.unsubmitted.len() >= (lane.capacity / 2).max(1) {
        lanes.submit(id, true);
        scheduler.work.notify_all();
    }
}

/// The title's submit, where its page lists become valid ([`half_submits`]):
/// the pages are mapped just before, also those under addresses without a
/// list (memory only the CPU sees).
extern "system" fn submit(this: QueueRef) {
    let _called = victory_gpu::timeline::span("the title's DirectStorage Submit");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    lanes.submit(id, false);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// `GetErrorEvent`: the queue's event, set when one of its requests fails
/// ([`Lane::failed`]). Stays set until [`error_record`] retrieves it, so a
/// title that waits on it and retrieves sees each batch of failures once.
extern "system" fn error_event(this: QueueRef) -> HANDLE {
    // SAFETY: a queue we created and the title still holds.
    unsafe { &*this }.state.error_event as HANDLE
}

/// `RetrieveErrorRecord`: the failures since the last call, how many and
/// the first in enqueue order, then none again (the event reset).
extern "system" fn error_record(this: QueueRef, out: *mut ErrorRecord) {
    if out.is_null() {
        return;
    }
    // SAFETY: as above.
    let queue = &unsafe { &*this }.state;
    let (count, first) = scheduler()
        .and_then(|s| {
            let mut lanes = s.lock();
            let lane = lanes.lanes.get_mut(&queue.id)?;
            if lane.error_event != 0 {
                // SAFETY: the queue's own event; under the lock, so a failure
                // now sets it again.
                unsafe { ResetEvent(lane.error_event as HANDLE) };
            }
            Some(std::mem::take(&mut lane.errors))
        })
        .unwrap_or_default();
    let mut record = first.map_or_else(ErrorRecord::none, |(_, r)| *r);
    record.failure_count = count;
    if count > 0 {
        tracing::warn!(
            count,
            hr = format_args!("{:#010x}", record.hresult as u32),
            "dstorage: the title retrieves its queue's failures"
        );
    }
    // SAFETY: checked non-null; the title passes room for the record.
    unsafe { out.write_unaligned(record) };
}

/// Title address ranges `(address, bytes)` written by `request`.
fn pending_ranges(request: &Request, size: usize) -> Vec<(usize, usize)> {
    if request.options & PAGE_DESTINATION == 0 {
        return vec![(request.destination as usize, size)];
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let pages = read_list(request.destination.cast(), offset, size);
    super::xmem::shown_at(&pages, offset, size)
}

/// Sharded LRU cache of decoded (`ZLIB` / `BCPACK`) DirectStorage chunks
/// (`VICTORY_DSTORAGE_CACHE=0` disables; `VICTORY_DSTORAGE_CACHE_MB` sets the
/// byte ceiling, defaulting to 512 MiB when host RAM <= 18 GiB and 1536 MiB
/// otherwise).
///
/// Chunks are admitted on their second identical decode request so one-shot
/// streaming reads never churn RAM, while revisited geometry/texture assets hit
/// memory without re-reading or re-decoding. Commit-floor checks and host
/// pressure-trim callbacks protect 16 GB / 32 GB hosts from pagefile exhaustion.
///
/// Adapted from `ReZOnGithub/VIctory-lap@133b952` (GPL-3.0).
mod decoded {
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    use super::{BCPACK, ZLIB};

    const SHARDS: usize = 16;
    /// Maximum decoded size of a single cached chunk (32 MiB).
    const LARGEST: usize = 32 << 20;
    /// Bounded first-sight history per shard (65,536 keys max across all shards).
    const SEEN_CAP_PER_SHARD: usize = 4096;
    /// Free Windows commit reserved for the OS and title (3 GiB).
    pub(super) const FREE_COMMIT_FLOOR: u64 = 3 << 30;
    /// Trim cached entries proactively if free commit dips below 2.5 GiB.
    pub(super) const TRIM_COMMIT_FLOOR: u64 = FREE_COMMIT_FLOOR - (512 << 20);
    /// Drain the cache if free commit dips below 1.5 GiB.
    pub(super) const CRITICAL_COMMIT_FLOOR: u64 = FREE_COMMIT_FLOOR / 2;
    const SAMPLE_INTERVAL_MS: u64 = 32;
    const SAMPLE_BYTES_STEP: u64 = 4 << 20;
    const HARD_TRIM_SLACK: u64 = 64 << 20;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(super) struct Key {
        file: u128,
        offset: u64,
        source_size: u32,
        destination_size: u32,
        options: u8,
    }

    pub(super) fn key(
        file: u128,
        offset: u64,
        source_size: u32,
        destination_size: u32,
        options: u64,
    ) -> Key {
        Key {
            file,
            offset,
            source_size,
            destination_size,
            options: (options & (ZLIB | BCPACK)) as u8,
        }
    }

    /// File identity, modification timestamp, and size queried from an open
    /// handle via `GetFileInformationByHandle`. Folded into [`file_id`] so a
    /// file that is modified, truncated, replaced, or redirected between opens
    /// never collides with stale decoded cache entries.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct FileStamp {
        pub(super) volume_serial: u32,
        pub(super) file_index_high: u32,
        pub(super) file_index_low: u32,
        pub(super) last_write_high: u32,
        pub(super) last_write_low: u32,
        pub(super) size_high: u32,
        pub(super) size_low: u32,
    }

    impl FileStamp {
        pub(super) fn from_file(file: &std::fs::File) -> Option<Self> {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::Storage::FileSystem::{
                BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
            };
            // SAFETY: zero-initialized Win32 struct filled by GetFileInformationByHandle.
            let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
            let handle = file.as_raw_handle() as HANDLE;
            // SAFETY: `handle` is an open file handle owned by `file`.
            if unsafe { GetFileInformationByHandle(handle, &mut info) } == 0 {
                return None;
            }
            Some(Self {
                volume_serial: info.dwVolumeSerialNumber,
                file_index_high: info.nFileIndexHigh,
                file_index_low: info.nFileIndexLow,
                last_write_high: info.ftLastWriteTime.dwHighDateTime,
                last_write_low: info.ftLastWriteTime.dwLowDateTime,
                size_high: info.nFileSizeHigh,
                size_low: info.nFileSizeLow,
            })
        }
    }

    /// 128-bit FNV-1a file cache identifier folding the normalized lowercase
    /// path (`/` -> `\`) together with its [`FileStamp`] (volume serial, file
    /// index, last-write timestamp, and file size).
    pub(super) fn file_id(path: &str, stamp: FileStamp) -> u128 {
        const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
        let mut h = OFFSET;
        let mut fold = |b: u8| {
            h ^= u128::from(b);
            h = h.wrapping_mul(PRIME);
        };
        for &raw in path.as_bytes() {
            let b = if raw == b'/' {
                b'\\'
            } else {
                raw.to_ascii_lowercase()
            };
            fold(b);
        }
        fold(0xff);
        for word in [
            stamp.volume_serial,
            stamp.file_index_high,
            stamp.file_index_low,
            stamp.last_write_high,
            stamp.last_write_low,
            stamp.size_high,
            stamp.size_low,
        ] {
            for b in word.to_le_bytes() {
                fold(b);
            }
        }
        h
    }

    /// Computes a cache key for an opened file handle; returns `None` if
    /// `GetFileInformationByHandle` fails so caching is skipped for that handle.
    pub(super) fn file_id_for_handle(path: &str, file: &std::fs::File) -> Option<u128> {
        FileStamp::from_file(file).map(|stamp| file_id(path, stamp))
    }

    pub(super) fn configured_limit(
        tiny_ram: bool,
        cache_switch: Option<&str>,
        mb_override: Option<&str>,
    ) -> u64 {
        if cache_switch.is_some_and(|v| v.trim() == "0") {
            return 0;
        }
        let default_mb = if tiny_ram { 512 } else { 1536 };
        let mb = mb_override
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(default_mb);
        mb << 20
    }

    fn shard_index(key: &Key) -> usize {
        let mixed = (key.file as u64)
            ^ ((key.file >> 64) as u64)
            ^ key.offset
            ^ u64::from(key.source_size)
            ^ (u64::from(key.destination_size) << 32)
            ^ u64::from(key.options);
        (mixed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize & (SHARDS - 1)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CommitAction {
        Allow,
        Refuse,
        TrimAndRefuse,
        Drain,
    }

    struct CommitSampler {
        created: Instant,
        last_check_ms: AtomicU64,
        checked_commit: AtomicU64,
        added_since: AtomicU64,
        resample: Mutex<()>,
    }

    impl CommitSampler {
        fn new() -> Self {
            Self {
                created: Instant::now(),
                last_check_ms: AtomicU64::new(u64::MAX),
                checked_commit: AtomicU64::new(u64::MAX),
                added_since: AtomicU64::new(0),
                resample: Mutex::new(()),
            }
        }

        fn evaluate(avail: Option<u64>, needed: u64) -> CommitAction {
            let Some(avail) = avail else {
                return CommitAction::Allow;
            };
            if avail < CRITICAL_COMMIT_FLOOR {
                CommitAction::Drain
            } else if avail < TRIM_COMMIT_FLOOR {
                CommitAction::TrimAndRefuse
            } else if avail < FREE_COMMIT_FLOOR.saturating_add(needed) {
                CommitAction::Refuse
            } else {
                CommitAction::Allow
            }
        }

        fn is_stale(&self) -> bool {
            let last = self.last_check_ms.load(Ordering::Acquire);
            if last == u64::MAX {
                return true;
            }
            let now_ms = self.created.elapsed().as_millis() as u64;
            now_ms.saturating_sub(last) >= SAMPLE_INTERVAL_MS
                || self.added_since.load(Ordering::Relaxed) >= SAMPLE_BYTES_STEP
        }

        fn check(&self, needed: u64, commit_probe: &dyn Fn() -> Option<u64>) -> CommitAction {
            let now_ms = self.created.elapsed().as_millis() as u64;
            let last = self.last_check_ms.load(Ordering::Acquire);
            let added = self.added_since.load(Ordering::Relaxed);
            if last != u64::MAX
                && now_ms.saturating_sub(last) < SAMPLE_INTERVAL_MS
                && added < SAMPLE_BYTES_STEP
            {
                let sampled = self.checked_commit.load(Ordering::Acquire);
                let est = (sampled != u64::MAX).then(|| sampled.saturating_sub(added));
                return Self::evaluate(est, needed);
            }
            let _guard = self.resample.lock().unwrap_or_else(|e| e.into_inner());
            let now_ms = self.created.elapsed().as_millis() as u64;
            let last = self.last_check_ms.load(Ordering::Acquire);
            let added = self.added_since.load(Ordering::Relaxed);
            if last != u64::MAX
                && now_ms.saturating_sub(last) < SAMPLE_INTERVAL_MS
                && added < SAMPLE_BYTES_STEP
            {
                let sampled = self.checked_commit.load(Ordering::Acquire);
                let est = (sampled != u64::MAX).then(|| sampled.saturating_sub(added));
                return Self::evaluate(est, needed);
            }
            let sampled = commit_probe();
            self.added_since.store(0, Ordering::Relaxed);
            self.checked_commit
                .store(sampled.unwrap_or(u64::MAX), Ordering::Release);
            self.last_check_ms.store(now_ms, Ordering::Release);
            Self::evaluate(sampled, needed)
        }
    }

    struct Entry {
        data: Arc<[u8]>,
        tick: u64,
    }

    #[derive(Default)]
    struct Shard {
        entries: HashMap<Key, Entry>,
        seen: HashSet<Key>,
        seen_order: VecDeque<Key>,
    }

    impl Shard {
        fn mark_or_check_seen(&mut self, key: Key) -> bool {
            if self.seen.contains(&key) {
                return true;
            }
            if self.seen_order.len() >= SEEN_CAP_PER_SHARD
                && let Some(evicted) = self.seen_order.pop_front()
            {
                self.seen.remove(&evicted);
            }
            if self.seen.insert(key) {
                self.seen_order.push_back(key);
            }
            false
        }
    }

    pub(super) struct DecodedCache {
        shards: [Mutex<Shard>; SHARDS],
        limit: u64,
        bytes: AtomicU64,
        clock: AtomicU64,
        trimming: Mutex<()>,
        sampler: CommitSampler,
        hits: AtomicU64,
        misses: AtomicU64,
        evictions: AtomicU64,
    }

    impl DecodedCache {
        pub(super) fn with_limit(limit: u64) -> Self {
            Self {
                shards: std::array::from_fn(|_| Mutex::default()),
                limit,
                bytes: AtomicU64::new(0),
                clock: AtomicU64::new(1),
                trimming: Mutex::default(),
                sampler: CommitSampler::new(),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                evictions: AtomicU64::new(0),
            }
        }

        pub(super) fn bytes(&self) -> u64 {
            self.bytes.load(Ordering::Acquire)
        }

        #[cfg(test)]
        pub(super) fn len(&self) -> u64 {
            self.shards
                .iter()
                .map(|shard| shard.lock().unwrap_or_else(|e| e.into_inner()).entries.len() as u64)
                .sum()
        }

        #[cfg(test)]
        pub(super) fn exact_sum_for_test(&self) -> u64 {
            self.shards
                .iter()
                .map(|shard| {
                    shard
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .entries
                        .values()
                        .map(|e| e.data.len() as u64)
                        .sum::<u64>()
                })
                .sum()
        }

        #[cfg(test)]
        pub(super) fn expire_commit_sample_for_test(&self) {
            self.sampler
                .last_check_ms
                .store(u64::MAX, Ordering::Release);
            self.sampler.added_since.store(0, Ordering::Relaxed);
        }

        pub(super) fn get_with(
            &self,
            key: Key,
            commit_probe: &dyn Fn() -> Option<u64>,
        ) -> Option<Arc<[u8]>> {
            if self.limit == 0 {
                return None;
            }
            if self.bytes.load(Ordering::Acquire) > 0 && self.sampler.is_stale() {
                let _ = self.check_commit(0, commit_probe);
            }
            let tick = self.clock.fetch_add(1, Ordering::Relaxed);
            let mut shard = self.shards[shard_index(&key)]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = shard.entries.get_mut(&key) {
                entry.tick = tick;
                let data = Arc::clone(&entry.data);
                drop(shard);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(data);
            }
            drop(shard);
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }

        #[cfg(test)]
        pub(super) fn get(&self, key: Key) -> Option<Arc<[u8]>> {
            self.get_with(key, &|| None)
        }

        pub(super) fn trim_on_pressure(&self, critical: bool) {
            if self.limit == 0 || self.bytes.load(Ordering::Acquire) == 0 {
                return;
            }
            if critical {
                self.trim(0);
            } else {
                let target = self.bytes().saturating_mul(3) / 4;
                self.trim(target);
            }
        }

        fn check_commit(&self, needed: u64, commit_probe: &dyn Fn() -> Option<u64>) -> bool {
            match self.sampler.check(needed, commit_probe) {
                CommitAction::Allow => true,
                CommitAction::Refuse => false,
                CommitAction::TrimAndRefuse => {
                    let target = self.bytes().saturating_mul(3) / 4;
                    self.trim(target);
                    false
                }
                CommitAction::Drain => {
                    self.trim(0);
                    false
                }
            }
        }

        pub(super) fn should_capture_with(
            &self,
            key: Key,
            len: usize,
            commit_probe: &dyn Fn() -> Option<u64>,
        ) -> bool {
            if self.limit == 0 || len == 0 || len > LARGEST || (len as u64) > self.limit {
                return false;
            }
            if self.bytes.load(Ordering::Acquire) > 0 && !self.check_commit(0, commit_probe) {
                return false;
            }
            let seen = {
                let mut shard = self.shards[shard_index(&key)]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                shard.mark_or_check_seen(key)
            };
            if !seen {
                return false;
            }
            let needed = len as u64;
            if !self.check_commit(needed, commit_probe) {
                return false;
            }
            self.sampler.added_since.fetch_add(needed, Ordering::Relaxed);
            true
        }

        pub(super) fn put(&self, key: Key, data: Arc<[u8]>) {
            let len = data.len() as u64;
            if self.limit == 0 || data.is_empty() || data.len() > LARGEST || len > self.limit {
                return;
            }
            let tick = self.clock.fetch_add(1, Ordering::Relaxed);
            {
                let mut shard = self.shards[shard_index(&key)]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                // Maintain `self.bytes` strictly under the shard lock so concurrent
                // `trim()` passes can never race past an insert and underflow it.
                if let Some(old) = shard.entries.insert(key, Entry { data, tick }) {
                    let old_len = old.data.len() as u64;
                    if len >= old_len {
                        self.bytes.fetch_add(len - old_len, Ordering::SeqCst);
                    } else {
                        self.bytes.fetch_sub(old_len - len, Ordering::SeqCst);
                    }
                } else {
                    self.bytes.fetch_add(len, Ordering::SeqCst);
                }
            }
            if self.bytes.load(Ordering::Acquire) > self.limit {
                self.trim(self.limit);
            }
        }

        pub(super) fn trim(&self, target: u64) {
            let _trim_guard = if self.bytes.load(Ordering::Acquire) > target.saturating_add(HARD_TRIM_SLACK)
                || target == 0
            {
                self.trimming.lock().unwrap_or_else(|e| e.into_inner())
            } else if let Ok(guard) = self.trimming.try_lock() {
                guard
            } else {
                return;
            };
            if self.bytes.load(Ordering::Acquire) <= target {
                return;
            }
            if target == 0 {
                let mut removed_entries = 0u64;
                for shard_lock in &self.shards {
                    let mut shard = shard_lock.lock().unwrap_or_else(|e| e.into_inner());
                    if shard.entries.is_empty() {
                        continue;
                    }
                    let shard_bytes: u64 = shard.entries.values().map(|e| e.data.len() as u64).sum();
                    let shard_count = shard.entries.len() as u64;
                    shard.entries.clear();
                    self.bytes.fetch_sub(shard_bytes, Ordering::SeqCst);
                    removed_entries += shard_count;
                }
                if removed_entries > 0 {
                    self.evictions.fetch_add(removed_entries, Ordering::Relaxed);
                }
                return;
            }
            for _ in 0..2 {
                let current = self.bytes.load(Ordering::Acquire);
                if current <= target {
                    break;
                }
                let mut candidates: Vec<(usize, Key, u64, u64)> = Vec::new();
                for (shard_idx, shard_lock) in self.shards.iter().enumerate() {
                    let shard = shard_lock.lock().unwrap_or_else(|e| e.into_inner());
                    candidates.reserve(shard.entries.len());
                    for (&key, entry) in &shard.entries {
                        candidates.push((shard_idx, key, entry.tick, entry.data.len() as u64));
                    }
                }
                candidates.sort_unstable_by_key(|item| item.2);
                let mut by_shard: [Vec<(Key, u64)>; SHARDS] = std::array::from_fn(|_| Vec::new());
                let mut planned = 0u64;
                let need_to_free = current - target;
                for (shard_idx, key, tick, len) in candidates {
                    by_shard[shard_idx].push((key, tick));
                    planned += len;
                    if planned >= need_to_free {
                        break;
                    }
                }
                let mut evicted = 0u64;
                for (shard_idx, victims) in by_shard.into_iter().enumerate() {
                    if victims.is_empty() || self.bytes.load(Ordering::Acquire) <= target {
                        continue;
                    }
                    let mut shard = self.shards[shard_idx]
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    for (key, victim_tick) in victims {
                        if self.bytes.load(Ordering::Acquire) <= target {
                            break;
                        }
                        if shard
                            .entries
                            .get(&key)
                            .is_some_and(|entry| entry.tick <= victim_tick)
                            && let Some(removed) = shard.entries.remove(&key)
                        {
                            self.bytes
                                .fetch_sub(removed.data.len() as u64, Ordering::SeqCst);
                            evicted += 1;
                        }
                    }
                }
                if evicted > 0 {
                    self.evictions.fetch_add(evicted, Ordering::Relaxed);
                } else {
                    break;
                }
            }
        }
    }

    pub(super) struct Stats {
        pub(super) hits: u64,
        pub(super) misses: u64,
        pub(super) mb: u64,
        pub(super) evictions: u64,
    }

    static CACHE: OnceLock<DecodedCache> = OnceLock::new();

    pub(super) fn trim_on_pressure(critical: bool) {
        if let Some(cache) = CACHE.get() {
            cache.trim_on_pressure(critical);
        }
    }

    fn global() -> &'static DecodedCache {
        CACHE.get_or_init(|| {
            let switch = std::env::var("VICTORY_DSTORAGE_CACHE").ok();
            let mb = std::env::var("VICTORY_DSTORAGE_CACHE_MB").ok();
            let limit = configured_limit(
                victory_gpu::tiny_host_ram(),
                switch.as_deref(),
                mb.as_deref(),
            );
            tracing::info!(
                limit_mb = limit >> 20,
                tiny_host_ram = victory_gpu::tiny_host_ram(),
                "dstorage: decoded chunk LRU cache (VICTORY_DSTORAGE_CACHE / VICTORY_DSTORAGE_CACHE_MB)"
            );
            if limit > 0 {
                victory_gpu::register_pressure_trim(trim_on_pressure);
            }
            DecodedCache::with_limit(limit)
        })
    }

    pub(super) fn get(key: Key) -> Option<Arc<[u8]>> {
        global().get_with(key, &victory_gpu::commit_left)
    }

    pub(super) fn should_capture(key: Key, len: usize) -> bool {
        global().should_capture_with(key, len, &victory_gpu::commit_left)
    }

    pub(super) fn put(key: Key, data: Arc<[u8]>) {
        global().put(key, data);
    }

    pub(super) fn stats() -> Stats {
        let cache = global();
        Stats {
            hits: cache.hits.swap(0, Ordering::Relaxed),
            misses: cache.misses.swap(0, Ordering::Relaxed),
            mb: cache.bytes() >> 20,
            evictions: cache.evictions.swap(0, Ordering::Relaxed),
        }
    }
}

/// Reads, inflates and/or unpacks, and writes one request.
fn execute(request: &Request) -> Result<(), HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        hr
    };
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    // Track destination title memory while reading/unpacking/writing so concurrent
    // GPU texture uploads wait until this request lands its bytes.
    let _pending = victory_gpu::ds_hold_enabled()
        .then(|| pending_ranges(request, size))
        .and_then(|ranges| victory_gpu::title_memory_write_pending(&ranges));
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        return into_destination(request, size, |out| read_into(request, out).map(|()| size))
            .map_err(|hr| fail(hr, "copying"));
    }
    let key = (options & MEMORY_SOURCE == 0)
        .then(|| {
            // SAFETY: a file object we created (`MEMORY_SOURCE` excluded above).
            unsafe { &*request.source.cast::<Instance<File>>() }.state.id
        })
        .flatten()
        .map(|id| {
            decoded::key(
                id,
                request.offset,
                request.source_size,
                request.destination_size,
                options,
            )
        });
    if let Some(key) = key
        && let Some(hit) = decoded::get(key)
    {
        into_destination(request, size, |out| {
            let n = hit.len().min(out.len());
            out[..n].copy_from_slice(&hit[..n]);
            Ok(n)
        })?;
        tracing::trace!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            size,
            cached = true,
            "dstorage: request done"
        );
        return Ok(());
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    let source = read_source(request).map_err(|hr| fail(hr, "reading the source"))?;
    // The console's order: zlib first, then BCPack.
    let source = if bc != 0 && options & ZLIB != 0 {
        let mut packed = Scratch::for_overwrite(request.intermediate_size as usize);
        let n = inflate(&source, &mut packed).map_err(|hr| fail(hr, "zlib"))?;
        packed.truncate(n);
        Held::Scratch(packed)
    } else {
        source
    };
    let mut capture = None;
    into_destination(request, size, |out| {
        let written = match tables {
            Some(tables) => bcpack::decode(bc, &source, out, tables)
                .map(|()| out.len())
                .map_err(|e| fail(INVALID_DATA, &e.to_string()))?,
            None => inflate(&source, out).map_err(|hr| fail(hr, "zlib"))?,
        };
        if let Some(key) = key
            && capture.is_none()
            && decoded::should_capture(key, written)
        {
            capture = Some(std::sync::Arc::<[u8]>::from(&out[..written]));
        }
        Ok(written)
    })?;
    if let (Some(key), Some(bytes)) = (key, capture) {
        decoded::put(key, bytes);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables VIctory ships with.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR.get().ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<Held, HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(Held::Borrowed(bytes));
    }
    let mut bytes = Scratch::for_overwrite(size);
    read_into(request, &mut bytes)?;
    Ok(Held::Scratch(bytes))
}

/// A request's source bytes: the title's own memory, or a buffer.
enum Held {
    Borrowed(&'static [u8]),
    Scratch(Scratch),
}

impl std::ops::Deref for Held {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Held::Borrowed(bytes) => bytes,
            Held::Scratch(bytes) => bytes,
        }
    }
}

/// Buffers a worker keeps between requests (`VICTORY_DSTORAGE_BUFFERS`, on
/// unless `0`). A request's source, its zlib intermediate and the buffer of a
/// write to scattered pages were each `vec![0; size]`: a new allocation of
/// the size of the read, which for megabytes Windows takes as fresh pages and
/// gives back at the end, so that every request faulted in all its pages
/// again. A buffer kept is already in the working set. It is zeroed again
/// before it is used, as `vec![0; size]` was, so what a request sees is the
/// same, unless every byte of it is written before it is read
/// ([`Scratch::for_overwrite`]). Per thread, at most `SPARE_COUNT` buffers of at most `SPARE_MAX`
/// bytes; larger reads allocate as before and keep nothing (the budget is below).
struct Scratch {
    bytes: Vec<u8>,
    keep: bool,
}

const SPARE_COUNT: usize = 3;
const SPARE_MAX: usize = 32 << 20;

/// The bytes all workers together keep in spare buffers
/// (`VICTORY_DSTORAGE_BUFFER_BUDGET`: megabytes, 256 unless set; `0`: no
/// bound). A worker per core (16 on a PC of 31 GB) keeping three buffers of
/// up to 32 MB is 1.5 GB held for the run, in a process the PC has little
/// memory left for; reuse past a few hundred megabytes between them saves
/// little (a request's buffer is faulted in again, as every buffer was before
/// the spare ones). A buffer that does not fit is freed at the end of its
/// request, as a larger read's is. What a request sees is the same: a buffer
/// is zeroed before it is used either way.
fn spare_budget() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        let mb = std::env::var("VICTORY_DSTORAGE_BUFFER_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256);
        tracing::info!(
            mb,
            "dstorage: spare buffers kept by the workers, all together, at most (VICTORY_DSTORAGE_BUFFER_BUDGET; 0: no bound)"
        );
        mb
    }) << 20
}

/// The bytes of spare buffers the workers keep now, and the buffers a
/// request made that were let go for the budget (for the log).
static KEPT: AtomicU64 = AtomicU64::new(0);
static LET_GO: AtomicU64 = AtomicU64::new(0);

/// Whether `more` bytes fit under `budget` beside `kept` (0: no bound).
fn within(kept: u64, more: u64, budget: u64) -> bool {
    budget == 0 || kept.saturating_add(more) <= budget
}

/// A spare buffer of `capacity` bytes may be kept if that leaves at most
/// `budget` bytes kept in all (0: no bound). True: it is counted as kept and
/// the caller keeps it; [`scratch_left`] is called when it leaves the spare
/// ones.
fn scratch_keep(kept: &AtomicU64, capacity: u64, budget: u64) -> bool {
    let mut now = kept.load(Ordering::Relaxed);
    loop {
        if !within(now, capacity, budget) {
            return false;
        }
        match kept.compare_exchange_weak(now, now + capacity, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(seen) => now = seen,
        }
    }
}

/// A spare buffer of `capacity` bytes that [`scratch_keep`] counted is not
/// kept any more (taken for a request, or dropped with its thread).
fn scratch_left(kept: &AtomicU64, capacity: u64) {
    kept.fetch_sub(capacity, Ordering::Relaxed);
}

/// A worker's spare buffers; those it still holds when its thread ends are
/// let go of in the count of the bytes kept.
struct Spares(Vec<Vec<u8>>);

impl Drop for Spares {
    fn drop(&mut self) {
        for b in &self.0 {
            scratch_left(&KEPT, b.capacity() as u64);
        }
    }
}

thread_local! {
    static SPARE: std::cell::RefCell<Spares> = const { std::cell::RefCell::new(Spares(Vec::new())) };
}

fn buffers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DSTORAGE_BUFFERS").is_none_or(|v| v != "0"))
}

impl Scratch {
    /// `len` zero bytes.
    fn zeroed(len: usize) -> Scratch {
        Scratch::taken(len, true)
    }

    /// `len` bytes for a caller that writes every one of them before it
    /// reads any, or truncates the buffer to what it wrote: a spare buffer is
    /// not zeroed first, only the portion past what it held before.
    fn for_overwrite(len: usize) -> Scratch {
        Scratch::taken(len, false)
    }

    fn taken(len: usize, zero: bool) -> Scratch {
        if !buffers_on() || len > SPARE_MAX {
            return Scratch {
                bytes: vec![0; len],
                keep: false,
            };
        }
        let spare = SPARE.with_borrow_mut(|spare| {
            let spare = &mut spare.0;
            let best = (0..spare.len())
                .filter(|&i| spare[i].capacity() >= len)
                .min_by_key(|&i| spare[i].capacity());
            best.map(|i| spare.swap_remove(i))
        });
        if let Some(bytes) = &spare {
            scratch_left(&KEPT, bytes.capacity() as u64);
        }
        let mut bytes = if let Some(mut bytes) = spare {
            if zero {
                bytes.clear();
            } else {
                // Keep prior contents until overwritten; only new tail bytes are zeroed below.
                bytes.truncate(len);
            }
            bytes
        } else {
            // Room for the next larger request too.
            Vec::with_capacity(len.next_power_of_two().clamp(64 << 10, SPARE_MAX))
        };
        bytes.resize(len, 0);
        Scratch { bytes, keep: true }
    }

    fn truncate(&mut self, len: usize) {
        self.bytes.truncate(len);
    }
}

impl std::ops::Deref for Scratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes
    }
}

impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if self.keep {
            let bytes = std::mem::take(&mut self.bytes);
            // A thread that is ending has nowhere to keep it: dropped.
            let _ = SPARE.try_with(|spare| {
                let mut spare = spare.borrow_mut();
                if spare.0.len() < SPARE_COUNT && scratch_keep(&KEPT, bytes.capacity() as u64, spare_budget()) {
                    spare.0.push(bytes);
                } else if spare.0.len() < SPARE_COUNT {
                    let n = LET_GO.fetch_add(1, Ordering::Relaxed) + 1;
                    if n == 1 || n.is_power_of_two() {
                        tracing::info!(
                            let_go = n,
                            kept_mb = KEPT.load(Ordering::Relaxed) >> 20,
                            "dstorage: a spare buffer was let go: the workers' spare buffers are at their budget (VICTORY_DSTORAGE_BUFFER_BUDGET)"
                        );
                    }
                }
            });
        }
    }
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// How often a read the host refuses is tried again (about 0.25 s in all).
const READ_RETRIES: u32 = 8;

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let files = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .files;
    let started = std::time::Instant::now();
    let (mut done, mut tries) = (0, 0);
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        let error = match files.read_at(&mut out[done..], request.offset + done as u64) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => {
                done += n;
                continue;
            }
            Err(error) => error,
        };
        // Title memory the GPU side guards again in the moment between our
        // opening it and the kernel's write fails the read (and a busy host
        // can refuse one): opened again and tried again, since the title
        // never learns of a failed read.
        tracing::warn!(
            %error,
            offset = request.offset,
            size = out.len(),
            done,
            tries,
            "dstorage: a read of the file failed"
        );
        if tries == READ_RETRIES {
            break Err(from_win32(&error));
        }
        std::thread::sleep(std::time::Duration::from_millis(1 << tries));
        tries += 1;
        victory_gpu::kernel_will_write(out.as_ptr() as usize + done, out.len() - done);
    };
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    result
}

/// Parses `VICTORY_DSTORAGE_STAGE` (defaults to enabled unless set to `"0"`).
fn parse_stage_enabled(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.is_none_or(|v| v != "0")
}

/// Whether DirectStorage stages decodes into scratch before copying into live
/// title memory (`VICTORY_DSTORAGE_STAGE=0` restores direct writes).
fn stage_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_stage_enabled(std::env::var_os("VICTORY_DSTORAGE_STAGE").as_deref()))
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let stage = stage_enabled() && request.options & (ZLIB | BCPACK) != 0;
    if request.options & PAGE_DESTINATION == 0 {
        let filled = if stage {
            let mut scratch = Scratch::for_overwrite(len);
            let written = fill(&mut scratch)?.min(len);
            let writing = victory_gpu::kernel_writing(request.destination as usize, len);
            // SAFETY: the title's destination holds `destination_size` bytes, at
            // least `len`, and nothing else writes it until completion.
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), written) };
            out.copy_from_slice(&scratch[..written]);
            drop(writing);
            Ok(())
        } else {
            // Raw reads land through the kernel, which does not fault into the
            // GPU side's guard on title buffers; open them first, and until the
            // bytes are there.
            let writing = victory_gpu::kernel_writing(request.destination as usize, len);
            // SAFETY: the title's destination holds `destination_size` bytes, at
            // least `len`, and nothing else writes it until completion.
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
            let filled = fill(out).map(drop);
            drop(writing);
            filled
        };
        // Again now that the bytes are there: a texture looked at in between
        // was uploaded without them (`xmem::pages_written`).
        if super::xmem::stream_notice() {
            victory_gpu::kernel_will_write(request.destination as usize, len);
        } else {
            victory_gpu::title_memory_written(request.destination as usize, len, false);
        }
        return filled;
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let list = request.destination.cast();
    let mut pages = page_list(list, offset, len);
    // The title sees its destination through the pages its list names: if
    // it names others by the time the data is written, they get it as well.
    // (Said aloud: by the title's protocol a submitted request's list stays
    // as it is.)
    for _ in 0..3 {
        into_pages(&pages, offset, len, stage, &mut fill)?;
        let now = read_list(list, offset, len);
        if now == pages || !super::xmem::pages_known(&now, offset, len) {
            break;
        }
        tracing::warn!(
            list = format_args!("{list:p}"),
            offset,
            len,
            first = pages.first(),
            first_now = now.first(),
            "dstorage: a destination's page list changed during the write; written to its new pages too"
        );
        pages = now;
    }
    Ok(())
}

/// Runs `fill` on `len` bytes of `pages`, from `offset` into the first.
fn into_pages(
    pages: &[usize],
    offset: usize,
    len: usize,
    stage: bool,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = super::xmem::page_window(pages, offset, len) {
        if stage {
            let mut scratch = Scratch::for_overwrite(len);
            let written = fill(&mut scratch)?.min(len);
            window.bytes()[..written].copy_from_slice(&scratch[..written]);
            super::xmem::pages_written(pages, offset, len);
            return Ok(());
        }
        let filled = fill(window.bytes()).map(drop);
        super::xmem::pages_written(pages, offset, len);
        return filled;
    }
    let mut data = Scratch::zeroed(len);
    let n = fill(&mut data)?;
    // A page the title has just made, or a view the host refuses for a moment (commit
    // or address space short while a load maps many at once), can come right a little
    // later: tried again before the request fails (`VICTORY_DSTORAGE_RETRIES`, default 12,
    // about 1.5 s in all).
    static RETRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let retries = *RETRIES.get_or_init(|| {
        std::env::var("VICTORY_DSTORAGE_RETRIES").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
    });
    let mut written = super::xmem::write_physical(pages, offset, &data[..n]);
    let mut tries = 0;
    while !written && tries < retries {
        std::thread::sleep(std::time::Duration::from_millis((2u64 << tries.min(6)).min(128)));
        tries += 1;
        written = super::xmem::write_physical(pages, offset, &data[..n]);
    }
    if written {
        super::xmem::pages_written(pages, offset, n);
        if tries > 0 {
            tracing::info!(offset, len, tries, "dstorage: a destination's physical pages written after a retry");
        }
        Ok(())
    } else {
        let known = super::xmem::pages_known(pages, offset, len);
        tracing::warn!(known, last_error = std::io::Error::last_os_error().raw_os_error(), "dstorage: retries used up");
        // Said aloud: the title never reads a request's result
        // (it only polls for completion), so a destination left unwritten
        // is a model or texture that silently holds whatever its pages
        // held before.
        tracing::warn!(
            offset,
            len,
            pages = pages.len(),
            "dstorage: a destination's physical pages could not be written (unknown page or a host failure); its request fails"
        );
        Err(E_INVALIDARG)
    }
}

/// The page numbers `list` holds now, one per 64 KiB of destination.
fn read_list(list: *const usize, offset: usize, len: usize) -> Vec<usize> {
    (0..(offset + len).div_ceil(PAGE))
        // SAFETY: the title passes a page number per 64 KiB of
        // destination, which holds at least `len` bytes from `offset`;
        // it may be writing them.
        .map(|i| unsafe { list.add(i).read_volatile() })
        .collect()
}

/// The request's page numbers. A list is the part of the title's own page
/// table (one number per 64 KiB of its address range) that describes the
/// destination, filled in when the title submits the batch, so it is valid
/// here. It is only ever overwritten: an address the title unmapped keeps
/// the number of the page it had, which the title maps elsewhere soon after,
/// so a number the title owns says nothing about whether it is the right
/// one ([`half_submits`]). Page 0 does (an address never mapped yet): a list
/// with a page the title does not own is read again for a while, up to
/// 1.5 s; what it holds then is used as it is.
fn page_list(list: *const usize, offset: usize, len: usize) -> Vec<usize> {
    let mut pages = read_list(list, offset, len);
    if super::xmem::pages_known(&pages, offset, len) {
        return pages;
    }
    // Timed from here: what took long before was the lock on the page table
    // (which the title's mapping calls hold), not the list.
    let started = std::time::Instant::now();
    let mut known = false;
    while !known && started.elapsed().as_millis() < 1500 {
        std::thread::sleep(std::time::Duration::from_millis(1));
        pages = read_list(list, offset, len);
        known = super::xmem::pages_known(&pages, offset, len);
    }
    tracing::warn!(
        ms = started.elapsed().as_millis() as u64,
        known,
        "dstorage: a destination's page list was not filled in yet"
    );
    pages
}

#[repr(C)]
struct QueueInfo {
    source_type: u64,
    capacity: u16,
    priority: i8,
    _pad: [u8; 5],
    name: *const c_char,
    empty_slots: u16,
    auto_submit: u16,
}

extern "system" fn query(this: QueueRef, info: *mut QueueInfo) {
    if this.is_null() || info.is_null() {
        return;
    }
    // SAFETY: the title holds a reference to this instance.
    let q = unsafe { &(*this).state };
    let (capacity, entries) = scheduler()
        .map(|s| {
            let lanes = s.lock();
            lanes
                .lanes
                .get(&q.id)
                .map_or((0, 0), |l| (l.capacity, l.entries()))
        })
        .unwrap_or((0, 0));
    let empty = capacity.saturating_sub(entries).saturating_sub(1);
    let half = capacity / 2;
    let until = half.saturating_sub(entries.min(half));
    // SAFETY: caller provided a non-null output pointer.
    unsafe {
        info.write(QueueInfo {
            source_type: q.source_type,
            capacity: capacity as u16,
            priority: q.priority,
            _pad: [0; 5],
            name: std::ptr::null(),
            empty_slots: empty as u16,
            auto_submit: until as u16,
        });
    }
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    error_event as *const (),     // 0x48 (2020: error event)
    error_record as *const (),    // 0x50 (2020: error record)
    query as *const (),           // 0x58
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    #[test]
    fn file_handle_and_queue_query_slots_respond_safely() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.bin");
        std::fs::write(&path, b"hello").unwrap();
        let file = open(&path);

        let get_info: extern "system" fn(*mut c_void, *mut BY_HANDLE_FILE_INFORMATION) -> HRESULT =
            call(file, 0x20);
        assert_eq!(get_info(file, std::ptr::null_mut()), E_POINTER);
        // SAFETY: zero-initialized Win32 struct filled by GetFileInformationByHandle.
        let mut file_info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        assert_eq!(get_info(file, &mut file_info), S_OK);
        assert_eq!(file_info.nFileSizeHigh, 0);
        assert_eq!(file_info.nFileSizeLow, 5);

        let file_close_fn: extern "system" fn(*mut c_void) = call(file, 0x18);
        file_close_fn(file);
        let release_fn: extern "system" fn(*mut c_void) -> u32 = call(file, 0x10);
        assert_eq!(release_fn(file), 0);

        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 1,
            capacity: 0x80,
            priority: 2,
            name: c"test-mem".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let query_fn: extern "system" fn(*mut c_void, *mut QueueInfo) = call(queue, 0x58);
        query_fn(queue, std::ptr::null_mut());
        let mut info = QueueInfo {
            source_type: u64::MAX,
            capacity: 0,
            priority: -1,
            _pad: [0xff; 5],
            name: std::ptr::dangling(),
            empty_slots: 0,
            auto_submit: 0,
        };
        query_fn(queue, &mut info);
        assert_eq!(info.source_type, 1);
        assert_eq!(info.priority, 2);
        assert!(info.capacity > 0);
        assert_eq!(info.empty_slots, info.capacity - 1);
        assert_eq!(info.auto_submit, info.capacity / 2);
        let close_fn: extern "system" fn(*mut c_void) = call(queue, 0x40);
        close_fn(queue);
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
    }

    #[test]
    fn error_record_layout_is_the_consoles() {
        assert_eq!(size_of::<ErrorRecord>(), 656);
        assert_eq!(std::mem::offset_of!(ErrorRecord, failure_count), 0);
        assert_eq!(std::mem::offset_of!(ErrorRecord, hresult), 8);
        assert_eq!(std::mem::offset_of!(ErrorRecord, command_type), 12);
        assert_eq!(std::mem::offset_of!(ErrorRecord, options), 16);
        assert_eq!(std::mem::offset_of!(ErrorRecord, destination), 24);
        assert_eq!(std::mem::offset_of!(ErrorRecord, destination_size), 32);
        assert_eq!(std::mem::offset_of!(ErrorRecord, filename), 36);
        assert_eq!(std::mem::offset_of!(ErrorRecord, file_offset), 560);
        assert_eq!(std::mem::offset_of!(ErrorRecord, source), 568);
        assert_eq!(std::mem::offset_of!(ErrorRecord, source_size), 576);
        assert_eq!(std::mem::offset_of!(ErrorRecord, tag), 584);
        assert_eq!(std::mem::offset_of!(ErrorRecord, name), 592);
    }

    fn compress_zlib(plain: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) =
            zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = compress_zlib(&plain);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = compress_zlib(&plain);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    fn get_error_event(queue: *mut c_void) -> HANDLE {
        let f: extern "system" fn(*mut c_void) -> HANDLE = call(queue, 0x48);
        let event = f(queue);
        assert!(!event.is_null());
        event
    }

    fn signaled(event: HANDLE) -> bool {
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        // SAFETY: the queue's event, open while the queue is.
        unsafe { WaitForSingleObject(event, 0) == 0 }
    }

    /// `RetrieveErrorRecord` into a record filled with garbage first.
    fn retrieve(queue: *mut c_void) -> (u32, ErrorRecord) {
        let f: extern "system" fn(*mut c_void, *mut ErrorRecord) = call(queue, 0x50);
        let mut bytes = [0xa5u8; size_of::<ErrorRecord>()];
        let record = bytes.as_mut_ptr().cast::<ErrorRecord>();
        f(queue, record);
        // SAFETY: written whole above.
        let record = unsafe { record.read_unaligned() };
        (record.failure_count, record)
    }

    /// A failed request sets the queue's error event; the record counts
    /// the failures since the last retrieval and names the first enqueued,
    /// then is empty again.
    #[test]
    fn a_failed_request_is_in_the_error_record() {
        let contents = pattern(4096);
        let (dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(2));
        let event = get_error_event(queue);
        let mut buffers = [[0u8; 16]; 3];
        let [past_end, bad_stream, fine] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());
        let mut past = request(0, past_end, 16, file, 4090, 16);
        past.tag = 0x1234;
        past.name = c"past the end".as_ptr();
        enqueue(queue, &request(0, fine, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert!(!signaled(event), "nothing failed yet");

        enqueue(queue, &past);
        enqueue(queue, &request(ZLIB, bad_stream, 16, file, 0, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        assert_eq!(wait(array, 1), END_OF_FILE);
        assert!(signaled(event));
        let (count, record) = retrieve(queue);
        assert_eq!(count, 2);
        let failure = (record.hresult, record.command_type);
        assert_eq!(failure, (END_OF_FILE, COMMAND_REQUEST));
        assert_eq!(record.options, 0);
        assert_eq!(record.destination, past_end);
        assert_eq!((record.destination_size, record.source_size), (16, 16));
        assert_eq!((record.file_offset, record.tag), (4090, 0x1234));
        assert!(record.source.is_null());
        let len = record.filename.iter().position(|&c| c == 0).unwrap();
        let path = String::from_utf16(&record.filename[..len]).unwrap();
        assert_eq!(std::path::Path::new(&path), dir.path().join("data.bin"));
        let name = CStr::from_bytes_until_nul(&record.name).unwrap();
        assert_eq!(name, c"past the end");

        // Retrieved: no failures, the event reset.
        assert!(!signaled(event));
        let (count, record) = retrieve(queue);
        let none = (count, record.command_type, record.hresult);
        assert_eq!(none, (0, COMMAND_NONE, 0));
        void(queue, 0x40);
    }

    #[test]
    fn half_a_queue_waits_for_the_submit() {
        use crate::modules::xmem;
        // Two pages the title owns: the one its list still names from
        // earlier, and the one it maps for this batch when it submits.
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let [stale, right] = pages;
        let plain = pattern(64);
        let mut list = [stale];
        let (queue, array) = (new_queue(1), status_array(1));
        // More than half of the queue's 128.
        for i in 0..100 {
            let mut r = request(
                PAGE_DESTINATION | MEMORY_SOURCE,
                list.as_mut_ptr().cast(),
                plain.len(),
                plain.as_ptr().cast(),
                0,
                plain.len(),
            );
            r.page_offset = i * 64;
            enqueue(queue, &r);
        }
        std::thread::sleep(Duration::from_millis(50));
        // SAFETY: our own list, which a worker may be reading.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), right) };
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        let bytes = |page: usize| -> Vec<u8> {
            xmem::page_window(&[page], 0, 6400).unwrap().bytes().to_vec()
        };
        assert!(bytes(stale) == [0; 6400], "written to the page the list named before");
        assert!(bytes(right) == plain.repeat(100), "not written to the page the list names");
    }

    #[test]
    fn a_full_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut outs = [[0u8; 16]; 4];
        for out in &mut outs[..2] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        enqueue_status(queue, array, 0);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(result(array, 0), E_PENDING, "three of four: not submitted");
        // One more than fits: would wait for good.
        for out in &mut outs[2..] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        assert_eq!(wait(array, 0), S_OK);
        void(queue, 0x40);
        assert!(outs[..2].iter().all(|out| out[..] == pattern(64)[8..24]));
    }

    #[test]
    fn a_list_that_changes_during_the_write_has_its_new_pages_written() {
        use crate::modules::xmem;
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        // In place (consecutive pages) and through a buffer.
        for old in [[pages[0], pages[1]], [pages[1], pages[0]]] {
            let new = [pages[3], pages[2]];
            let mut list = old;
            let at = list.as_mut_ptr();
            let len = PAGE + 100;
            let r = request(PAGE_DESTINATION, at.cast(), len, std::ptr::null(), 0, len);
            let mut runs = 0;
            let written = into_destination(&r, len, |out| {
                runs += 1;
                out.fill(0xa5);
                // SAFETY: our own list.
                unsafe { at.cast::<[usize; 2]>().write_volatile(new) };
                Ok(out.len())
            });
            assert_eq!((written, runs), (Ok(()), 2));
            assert!(xmem::page_window(&new[..1], 0, PAGE).unwrap().bytes().iter().all(|&b| b == 0xa5));
            assert!(xmem::page_window(&new[1..], 0, 100).unwrap().bytes().iter().all(|&b| b == 0xa5));
            for page in new {
                xmem::page_window(&[page], 0, PAGE).unwrap().bytes().fill(0);
            }
        }
    }

    #[test]
    fn a_read_into_memory_guarded_for_a_moment_is_tried_again() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, PAGE_READONLY, VirtualAlloc, VirtualProtect,
        };
        let plain = pattern(3 * 4096);
        let (_dir, file) = file_with(&plain);
        // SAFETY: a fresh allocation; its middle page is read-only until the
        // thread opens it, as a guard of the GPU side's would be.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), plain.len(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(at, 0);
        let protect = move |to| {
            let mut old = 0;
            // SAFETY: as above.
            unsafe { VirtualProtect((at + 4096) as *const _, 4096, to, &mut old) }
        };
        assert_ne!(protect(PAGE_READONLY), 0);
        let opener = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            protect(PAGE_READWRITE)
        });
        let r = request(0, at as *mut c_void, plain.len(), file, 0, plain.len());
        assert_eq!(execute(&r), Ok(()));
        assert_ne!(opener.join().unwrap(), 0);
        // SAFETY: as above, all of it readable.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, plain.len()) }, plain);
    }

    /// What ways of reading a file give, at `VICTORY_BENCH_FILE` (a file of
    /// the title's, only read): 24 threads, requests of 48 KiB at random,
    /// first from places nobody read lately, then the same once more.
    /// `VICTORY_BENCH_FILE=... cargo test --release -p victory-hle --lib
    /// read_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn read_bench() {
        const THREADS: usize = 24;
        const SIZE: usize = 48 << 10;
        const READS: usize = 12_000;
        let path = std::env::var("VICTORY_BENCH_FILE").expect("VICTORY_BENCH_FILE");
        let len = std::fs::metadata(&path).unwrap().len();
        let mut seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 | 1;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..2 {
            for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
                let file = Files::open_for_test(&path, mode);
                let at: Vec<u64> = (0..READS).map(|_| random() % (len - SIZE as u64) & !15).collect();
                for pass in ["cold", "again"] {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let busy = AtomicU64::new(0);
                    let start = Instant::now();
                    std::thread::scope(|s| {
                        for _ in 0..THREADS {
                            s.spawn(|| {
                                let mut out = vec![0u8; SIZE];
                                while let Some(&at) = at.get(next.fetch_add(1, Ordering::Relaxed)) {
                                    let began = Instant::now();
                                    let mut done = 0;
                                    while done < SIZE {
                                        done += file.read_at(&mut out[done..], at + done as u64).unwrap();
                                    }
                                    busy.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                                }
                            });
                        }
                    });
                    let took = start.elapsed().as_secs_f64();
                    println!(
                        "{round} {mode:?} {pass}: {:.0} MB/s, {:.2} ms a read",
                        (READS * SIZE) as f64 / took / 1e6,
                        busy.load(Ordering::Relaxed) as f64 / READS as f64 / 1e3
                    );
                }
            }
        }
    }

    /// Every way of reading a file gives its bytes, also past its end.
    #[test]
    fn every_way_of_reading_gives_the_same_bytes() {
        let plain = pattern(300_001);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, &plain).unwrap();
        for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
            let file = Files::open_for_test(path.to_str().unwrap(), mode);
            for (at, len) in [(0, 4096), (1, 100), (4095, 2), (8192, 200_000), (12_345, 250_000), (299_990, 11), (300_000, 1)] {
                let mut out = vec![0u8; len];
                let mut done = 0;
                while done < len {
                    let n = file.read_at(&mut out[done..], (at + done) as u64).unwrap();
                    assert_ne!(n, 0, "{mode:?} {at} {len}");
                    done += n;
                }
                assert!(out == plain[at..at + len], "{mode:?} {at} {len}");
            }
            let mut out = [0u8; 16];
            assert_eq!(file.read_at(&mut out, 299_999).unwrap(), 2, "{mode:?}");
            assert_eq!(file.read_at(&mut out, 300_001).unwrap(), 0, "{mode:?}");
            assert_eq!(file.read_at(&mut out, 400_000).unwrap(), 0, "{mode:?}");
        }
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            bcpack_in_flight: 0,
            bcpack_limit: usize::MAX,
            starved: false,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            since: None,
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        let note = Note::default();
        lane.unsubmitted.push(Command::Read(Read {
            request: r,
            note,
            _file: None,
        }));
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096));
        l.lanes.insert(1, Lane::new(1, 4096));
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        (0..3).for_each(|id| l.submit(id, false));
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(&job, Ok(()));
        }
        // Normal gets about a tenth of what high and real-time get together.
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0, false);
        let first = l.start().unwrap();
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        let raw = l.start().unwrap();
        assert_eq!((second.staging, raw.staging), (60, 0));
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0, false);
        assert!(l.start().is_none());
        l.finish(&second, Ok(()));
        assert!(l.start().is_some());
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status { array, index, enqueued: 0 })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0, false);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The last read and the first finish; the second then fails.
        l.finish(&jobs[2], Ok(()));
        l.finish(&jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(&jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = compress_zlib(&BC4_STREAM);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = compress_zlib(&plain);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn zlib_inflate_handles_short_exact_empty_and_bad_streams() {
        let plain = pattern(65_537);
        let packed = compress_zlib(&plain);

        // Exact fit.
        let mut exact = vec![0u8; plain.len()];
        assert_eq!(inflate(&packed, &mut exact), Ok(plain.len()));
        assert_eq!(exact, plain);

        // Short stream into a larger buffer passes and returns bytes written;
        // guard bytes outside the slice passed to `inflate` stay untouched.
        let mut larger = vec![0xAA; plain.len() + 64];
        assert_eq!(
            inflate(&packed, &mut larger[..plain.len() + 32]),
            Ok(plain.len())
        );
        assert_eq!(&larger[..plain.len()], &plain[..]);
        assert!(larger[plain.len() + 32..].iter().all(|&b| b == 0xAA));

        // Empty valid stream passes for empty or non-empty destinations.
        let empty = compress_zlib(&[]);
        assert_eq!(inflate(&empty, &mut []), Ok(0));
        let mut scratch = [0x55u8; 4];
        assert_eq!(inflate(&empty, &mut scratch), Ok(0));

        // Oversized stream (destination too small, including empty) fails.
        let mut small = vec![0u8; plain.len() - 1];
        assert_eq!(inflate(&packed, &mut small), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut []), Err(INVALID_DATA));

        // Truncated stream (missing trailer or payload bytes) fails.
        let mut out = vec![0u8; plain.len()];
        assert_eq!(
            inflate(&packed[..packed.len() - 1], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(
            inflate(&packed[..packed.len() / 2], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(inflate(&[], &mut out), Err(INVALID_DATA));

        // Corrupt Adler-32 trailer fails.
        let mut bad_adler = packed.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert_eq!(inflate(&bad_adler, &mut out), Err(INVALID_DATA));

        // Corrupt header/payload fails, and subsequent valid inflate on the
        // same thread still succeeds (verifies thread-local state reset).
        let mut bad_body = packed.clone();
        bad_body[2] ^= 0xFF;
        assert_eq!(inflate(&bad_body, &mut out), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out, plain);
    }

    /// Spare buffers are kept while the bytes kept stay within the budget,
    /// counted again when one leaves, and not bounded at all with none.
    #[test]
    fn spare_buffers_are_kept_within_the_budget() {
        assert!(within(0, 100, 0), "no budget: no bound");
        assert!(within(900, 100, 1000));
        assert!(!within(901, 100, 1000));
        assert!(!within(u64::MAX, 100, 1000), "no wraparound");
        let kept = AtomicU64::new(10);
        let budget = 260;
        assert!(scratch_keep(&kept, 100, budget));
        assert!(scratch_keep(&kept, 100, budget));
        assert!(!scratch_keep(&kept, 100, budget), "a third does not fit");
        assert_eq!(kept.load(Ordering::Relaxed), 210, "and is not counted");
        scratch_left(&kept, 100);
        assert!(scratch_keep(&kept, 100, budget), "room again");
        assert!(scratch_keep(&kept, 1 << 40, 0), "no budget, no bound");
        scratch_left(&kept, 1 << 40);
        scratch_left(&kept, 200);
        assert_eq!(kept.load(Ordering::Relaxed), 10);
    }

    /// A buffer a request is done with is the next request's (the pages are
    /// already in the working set), zeroed again as `vec![0; len]` was; one
    /// larger than the spare ones is made, and one past the most a worker
    /// keeps is not kept.
    #[test]
    fn a_spare_buffer_is_reused_zeroed_and_counted_while_kept() {
        let spare = || SPARE.with_borrow(|s| s.0.len());
        // On a thread of its own: the spare buffers are the thread's. (The
        // total kept is shared with the other tests' workers, so it is only
        // bounded from below here.)
        std::thread::spawn(move || {
            let mut first = Scratch::zeroed(100_000);
            first.fill(0xAB);
            let at = first.as_ptr();
            let capacity = first.bytes.capacity();
            drop(first);
            assert_eq!(spare(), 1, "kept");
            assert!(KEPT.load(Ordering::Relaxed) >= capacity as u64, "and counted");
            let second = Scratch::zeroed(90_000);
            assert_eq!(second.as_ptr(), at, "the same memory");
            assert_eq!(second.len(), 90_000);
            assert!(second.iter().all(|&b| b == 0), "zeroed again");
            assert_eq!(spare(), 0, "in use, not spare");
            drop(second);
            // Larger than any spare one: another buffer, and both are kept.
            let big = Scratch::zeroed(capacity + 1);
            assert!(big.iter().all(|&b| b == 0));
            drop(big);
            assert_eq!(spare(), 2);
            // Past the most a worker keeps: made and let go, never kept.
            let huge = Scratch::zeroed(SPARE_MAX + 1);
            assert!(!huge.keep);
            drop(huge);
            assert_eq!(spare(), 2);
        })
        .join()
        .expect("the worker");
    }

    /// A worker keeps three spare buffers at most; the rest are let go at the
    /// end of their requests (the budget's own rules are tested above).
    #[test]
    fn a_worker_keeps_three_spare_buffers_at_most() {
        std::thread::spawn(|| {
            let held: Vec<Scratch> = (0..SPARE_COUNT + 2).map(|_| Scratch::zeroed(70_000)).collect();
            drop(held);
            assert_eq!(SPARE.with_borrow(|s| s.0.len()), SPARE_COUNT);
        })
        .join()
        .expect("the worker");
    }

    #[test]
    fn a_buffer_to_write_over_is_reused_without_zeroing() {
        std::thread::spawn(|| {
            let mut first = Scratch::zeroed(100_000);
            first.fill(0xAB);
            let at = first.as_ptr();
            drop(first);
            let shorter = Scratch::for_overwrite(90_000);
            assert_eq!(shorter.as_ptr(), at, "reuses the same spare memory");
            assert_eq!(shorter.len(), 90_000);
            assert!(shorter.iter().all(|&b| b == 0xAB), "does not re-zero");
            drop(shorter);
            let longer = Scratch::for_overwrite(95_000);
            assert_eq!(longer.as_ptr(), at);
            assert!(longer[..90_000].iter().all(|&b| b == 0xAB), "prior prefix remains intact");
            assert!(longer[90_000..].iter().all(|&b| b == 0), "extension tail is zeroed");
            drop(longer);
            let zeroed = Scratch::zeroed(95_000);
            assert!(zeroed.iter().all(|&b| b == 0), "zeroed() still clears everything");
            drop(zeroed);
            let huge = Scratch::for_overwrite(SPARE_MAX + 1);
            assert!(!huge.keep);
            assert!(huge.iter().all(|&b| b == 0));
        })
        .join()
        .expect("the worker");
    }

    #[test]
    fn a_source_read_into_a_reused_buffer_is_the_file() {
        let dir = std::env::temp_dir().join(format!("victory-dstorage-overwrite-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("source.bin");
        let data: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let path_text = path.to_str().unwrap().to_owned();
        std::thread::spawn(move || {
            let mut old = Scratch::zeroed(150_000);
            old.fill(0x5A);
            drop(old);
            let files = Files::open_for_test(&path_text, Io::chosen());
            let mut out = Scratch::for_overwrite(120_000);
            let mut done = 0;
            while done < out.len() {
                let n = files.read_at(&mut out[done..], 7 + done as u64).unwrap();
                assert!(n > 0);
                done += n;
            }
            assert_eq!(&out[..], &data[7..7 + 120_000]);
        })
        .join()
        .expect("the worker");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_enabled_defaults_on_and_honors_zero_override() {
        use std::ffi::OsStr;
        assert!(parse_stage_enabled(None));
        assert!(parse_stage_enabled(Some(OsStr::new("1"))));
        assert!(parse_stage_enabled(Some(OsStr::new(""))));
        assert!(!parse_stage_enabled(Some(OsStr::new("0"))));
    }

    #[test]
    fn staged_into_destination_leaves_target_untouched_on_error_and_copies_on_ok() {
        let mut dst = vec![0xCCu8; 4096];
        let r = request(ZLIB, dst.as_mut_ptr().cast(), dst.len(), std::ptr::null(), 0, dst.len());
        let failed = into_destination(&r, dst.len(), |out| {
            out[..64].fill(0x11);
            Err(E_INVALIDARG)
        });
        assert_eq!(failed, Err(E_INVALIDARG));
        assert!(dst.iter().all(|&b| b == 0xCC));

        let ok = into_destination(&r, dst.len(), |out| {
            out.fill(0x5A);
            Ok(out.len())
        });
        assert_eq!(ok, Ok(()));
        assert!(dst.iter().all(|&b| b == 0x5A));
    }

    #[test]
    fn bcpack_limit_defaults_to_half_workers_and_zero_disables_cap() {
        assert_eq!(parse_bcpack_limit(None, 24), 12);
        assert_eq!(parse_bcpack_limit(None, 2), 2);
        assert_eq!(parse_bcpack_limit(Some("0"), 24), usize::MAX);
        assert_eq!(parse_bcpack_limit(Some("4"), 24), 4);
        assert_eq!(parse_bcpack_limit(Some("bad"), 16), 8);
    }

    #[test]
    fn bcpack_cap_lets_non_bcpack_lanes_run_when_saturated() {
        let mut l = lanes(STAGING);
        l.bcpack_limit = 1;
        l.lanes.insert(0, Lane::new(0, 64));
        l.lanes.insert(1, Lane::new(0, 64));
        read(&mut l, 0, BCPACK, 100);
        read(&mut l, 0, BCPACK, 100);
        read(&mut l, 1, 0, 100);
        l.submit(0, false);
        l.submit(1, false);

        let bc1 = l.start().unwrap();
        assert_eq!(bc1.lane, 0);
        // Second BCPack on lane 0 waits on cap; non-BCPack lane 1 must still start.
        let plain = l.start().unwrap();
        assert_eq!(plain.lane, 1);
        assert!(l.start().is_none());
        l.finish(&plain, Ok(()));
        assert!(l.start().is_none());
        l.finish(&bc1, Ok(()));
        let bc2 = l.start().unwrap();
        assert_eq!(bc2.lane, 0);
        l.finish(&bc2, Ok(()));
    }

    #[test]
    fn staging_head_of_line_bypass_runs_smaller_lane() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        l.lanes.insert(1, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 80);
        read(&mut l, 0, ZLIB, 50);
        read(&mut l, 1, ZLIB, 15);
        l.submit(0, false);
        l.submit(1, false);

        let j0 = l.start().unwrap();
        assert_eq!((j0.lane, j0.staging), (0, 80));
        // Remaining headroom is 20 bytes: lane 0's 50-byte read waits, lane 1's 15-byte read runs.
        let j1 = l.start().unwrap();
        assert_eq!((j1.lane, j1.staging), (1, 15));
        assert!(l.start().is_none());
        l.finish(&j1, Ok(()));
        l.finish(&j0, Ok(()));
        let j2 = l.start().unwrap();
        assert_eq!((j2.lane, j2.staging), (0, 50));
        l.finish(&j2, Ok(()));
    }

    #[test]
    fn factory_rejects_null_out_with_e_pointer() {
        let path: Vec<u16> = "nonexistent\0".encode_utf16().collect();
        assert_eq!(
            open_file(std::ptr::null(), path.as_ptr(), std::ptr::null(), std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            create_status_array(
                std::ptr::null(),
                4,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
            E_POINTER
        );
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 0,
            name: std::ptr::null(),
            unknown: 0,
        };
        assert_eq!(
            create_queue(std::ptr::null(), &desc, std::ptr::null(), std::ptr::null_mut()),
            E_POINTER
        );
    }

    #[test]
    fn queued_read_retains_file_refcount_until_dropped() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("sample.bin");
        std::fs::write(&path, b"hello").expect("write temp file");
        let wide: Vec<u16> = path
            .to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut raw_file: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            open_file(std::ptr::null(), wide.as_ptr(), std::ptr::null(), &mut raw_file),
            S_OK
        );
        assert!(!raw_file.is_null());
        let file = raw_file.cast::<Instance<File>>();
        // SAFETY: `file` was just created with refcount 1.
        assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);

        let mut req = request(0, std::ptr::null_mut(), 5, raw_file, 0, 5);
        req.destination_size = 5;
        let retained = RetainedFile::retain(&req);
        assert!(retained.is_some());
        // SAFETY: `RetainedFile::retain` incremented refcount to 2.
        assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 2);

        // Caller releases its reference while the read is still queued.
        assert_eq!(release_file(file), 1);
        // SAFETY: `retained` still keeps the Instance<File> alive.
        assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);

        // Move Read into Job via Lanes::submit + Lanes::start, then drop Job.
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 16));
        l.lanes
            .get_mut(&0)
            .unwrap()
            .unsubmitted
            .push(Command::Read(Read {
                request: req,
                note: Note::default(),
                _file: retained,
            }));
        l.submit(0, false);
        let job = l.start().expect("job started");
        // SAFETY: Job still owns the RetainedFile, keeping refcount at 1.
        assert_eq!(unsafe { &*file }.refs.load(Ordering::Acquire), 1);
        l.finish(&job, Ok(()));
        drop(job);
    }

    #[test]
    fn retain_ignores_memory_page_and_null_sources() {
        let sentinel = std::ptr::dangling::<c_void>();
        let null_source = request(0, std::ptr::null_mut(), 4, std::ptr::null(), 0, 4);
        assert!(RetainedFile::retain(&null_source).is_none());

        let memory_source = request(MEMORY_SOURCE, std::ptr::null_mut(), 4, sentinel, 0, 4);
        assert!(RetainedFile::retain(&memory_source).is_none());

        let page_source = request(PAGE_SOURCE, std::ptr::null_mut(), 4, sentinel, 0, 4);
        assert!(RetainedFile::retain(&page_source).is_none());
    }

    fn test_stamp() -> decoded::FileStamp {
        decoded::FileStamp {
            volume_serial: 0x1122_3344,
            file_index_high: 0x0000_0001,
            file_index_low: 0x0000_0042,
            last_write_high: 0x01db_0000,
            last_write_low: 0x1234_5678,
            size_high: 0,
            size_low: 0x0010_0000,
        }
    }

    #[test]
    fn decoded_cache_file_id_is_case_and_slash_insensitive() {
        let stamp = test_stamp();
        let a = decoded::file_id(r"C:\assets\archive.pak", stamp);
        let b = decoded::file_id("c:/ASSETS/ARCHIVE.PAK", stamp);
        let c = decoded::file_id(r"C:\assets\other.pak", stamp);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn decoded_cache_file_id_changes_with_stamp_fields() {
        let base = test_stamp();
        let base_id = decoded::file_id(r"C:\assets\archive.pak", base);
        let variants = [
            decoded::FileStamp { volume_serial: base.volume_serial ^ 1, ..base },
            decoded::FileStamp { file_index_high: base.file_index_high ^ 1, ..base },
            decoded::FileStamp { file_index_low: base.file_index_low ^ 1, ..base },
            decoded::FileStamp { last_write_high: base.last_write_high ^ 1, ..base },
            decoded::FileStamp { last_write_low: base.last_write_low ^ 1, ..base },
            decoded::FileStamp { size_high: base.size_high ^ 1, ..base },
            decoded::FileStamp { size_low: base.size_low ^ 1, ..base },
        ];
        for variant in variants {
            assert_ne!(
                decoded::file_id(r"C:\assets\archive.pak", variant),
                base_id
            );
        }
    }

    #[test]
    fn decoded_cache_never_serves_stale_bytes_after_file_modify_or_truncate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chunk.pak");

        // Two distinct payloads padded to the same compressed size so even an
        // in-place overwrite with identical file size is tested via mtime change.
        let plain_a = vec![0x41u8; 4096];
        let plain_b = vec![0x42u8; 4096];
        let comp_a = compress_zlib(&plain_a);
        let comp_b = compress_zlib(&plain_b);
        let max_comp = comp_a.len().max(comp_b.len());
        let mut buf_a = comp_a.clone();
        buf_a.resize(max_comp, 0);
        let mut buf_b = comp_b.clone();
        buf_b.resize(max_comp, 0);

        std::fs::write(&path, &buf_a).unwrap();
        let file1 = open(&path);
        // SAFETY: `open` returns a valid `Instance<File>`.
        let id1 = unsafe { &*file1.cast::<Instance<File>>() }.state.id;
        assert!(id1.is_some());

        // Read twice so the decoded cache admits the chunk.
        let mut out = vec![0u8; plain_a.len()];
        let req1 = request(
            ZLIB,
            out.as_mut_ptr().cast(),
            out.len(),
            file1,
            0,
            comp_a.len(),
        );
        assert_eq!(execute(&req1), Ok(()));
        assert_eq!(out, plain_a);
        out.fill(0);
        assert_eq!(execute(&req1), Ok(()));
        assert_eq!(out, plain_a);
        let release_fn: extern "system" fn(*mut c_void) -> u32 = call(file1, 0x10);
        assert_eq!(release_fn(file1), 0);

        // Overwrite with new content and advance mtime explicitly so identity changes
        // even when file size and NTFS file index are unchanged.
        std::fs::write(&path, &buf_b).unwrap();
        {
            let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            let future = std::time::SystemTime::now() + Duration::from_secs(120);
            f.set_modified(future).unwrap();
        }

        let file2 = open(&path);
        // SAFETY: `open` returns a valid `Instance<File>`.
        let id2 = unsafe { &*file2.cast::<Instance<File>>() }.state.id;
        assert!(id2.is_some());
        assert_ne!(id1, id2);

        out.fill(0);
        let req2 = request(
            ZLIB,
            out.as_mut_ptr().cast(),
            out.len(),
            file2,
            0,
            comp_b.len(),
        );
        assert_eq!(execute(&req2), Ok(()));
        assert_eq!(out, plain_b);
        assert_eq!(release_fn(file2), 0);

        // Truncate the file on disk and reopen: must fail with EOF instead of
        // returning stale cached bytes.
        std::fs::write(&path, &buf_b[..4]).unwrap();
        let file3 = open(&path);
        // SAFETY: `open` returns a valid `Instance<File>`.
        let id3 = unsafe { &*file3.cast::<Instance<File>>() }.state.id;
        assert!(id3.is_some());
        assert_ne!(id2, id3);

        out.fill(0);
        let req3 = request(
            ZLIB,
            out.as_mut_ptr().cast(),
            out.len(),
            file3,
            0,
            comp_b.len(),
        );
        assert_eq!(execute(&req3), Err(END_OF_FILE));
        assert_eq!(release_fn(file3), 0);
    }

    #[test]
    fn decoded_cache_limit_respects_ram_tier_and_overrides() {
        assert_eq!(decoded::configured_limit(true, None, None), 512 << 20);
        assert_eq!(decoded::configured_limit(false, None, None), 1536 << 20);
        assert_eq!(decoded::configured_limit(false, Some("0"), Some("1024")), 0);
        assert_eq!(
            decoded::configured_limit(true, Some("1"), Some("768")),
            768 << 20
        );
        assert_eq!(decoded::configured_limit(true, None, Some("0")), 0);
    }

    #[test]
    fn decoded_cache_admits_on_second_request_and_evicts_lru() {
        let cache = decoded::DecodedCache::with_limit(2048);
        let ample_commit = || Some(8 << 30);
        let file = decoded::file_id(r"C:\assets\world.pak", test_stamp());
        let k1 = decoded::key(file, 0x1000, 256, 1024, ZLIB);
        let k2 = decoded::key(file, 0x2000, 256, 1024, BCPACK);
        let k3 = decoded::key(file, 0x3000, 256, 1024, ZLIB | BCPACK);

        // First sighting never captures (one-shot streaming reads do not churn RAM).
        assert!(!cache.should_capture_with(k1, 1024, &ample_commit));
        assert!(cache.get(k1).is_none());
        // Second request captures and hits thereafter.
        assert!(cache.should_capture_with(k1, 1024, &ample_commit));
        cache.put(k1, std::sync::Arc::from(vec![0xAAu8; 1024]));
        assert_eq!(cache.bytes(), 1024);

        assert!(!cache.should_capture_with(k2, 1024, &ample_commit));
        assert!(cache.should_capture_with(k2, 1024, &ample_commit));
        cache.put(k2, std::sync::Arc::from(vec![0xBBu8; 1024]));
        assert_eq!(cache.bytes(), 2048);

        // Touch k1 so k2 becomes the oldest LRU entry.
        let got = cache.get(k1).expect("k1 hit");
        assert_eq!(got.len(), 1024);
        assert_eq!(got[0], 0xAA);

        assert!(!cache.should_capture_with(k3, 1024, &ample_commit));
        assert!(cache.should_capture_with(k3, 1024, &ample_commit));
        cache.put(k3, std::sync::Arc::from(vec![0xCCu8; 1024]));

        assert_eq!(cache.bytes(), 2048);
        assert_eq!(cache.len(), 2);
        assert!(cache.get(k1).is_some());
        assert!(cache.get(k3).is_some());
        assert!(cache.get(k2).is_none());
    }

    #[test]
    fn decoded_cache_respects_commit_floors_and_drains_under_pressure() {
        let cache = decoded::DecodedCache::with_limit(64 << 20);
        let commit_left = AtomicU64::new(decoded::FREE_COMMIT_FLOOR + (16 << 20));
        let probe = || Some(commit_left.load(Ordering::Relaxed));
        let file = decoded::file_id(r"C:\assets\textures.pak", test_stamp());

        let k1 = decoded::key(file, 0x1000, 1024, 4 << 20, BCPACK);
        let k2 = decoded::key(file, 0x2000, 1024, 4 << 20, BCPACK);
        let k3 = decoded::key(file, 0x3000, 1024, 4 << 20, BCPACK);
        let k4 = decoded::key(file, 0x4000, 1024, 2 << 20, BCPACK);
        for (k, sz) in [(k1, 4 << 20), (k2, 4 << 20), (k3, 4 << 20), (k4, 2 << 20)] {
            assert!(!cache.should_capture_with(k, sz, &probe));
        }

        // Seed k1 + k2 + k3 (total 12 MiB); still above the 3 GiB floor.
        for (i, k) in [k1, k2, k3].into_iter().enumerate() {
            assert!(cache.should_capture_with(k, 4 << 20, &probe));
            cache.put(k, std::sync::Arc::from(vec![i as u8 + 1; 4 << 20]));
        }
        assert_eq!(cache.bytes(), 12 << 20);

        // Inter-sample `added_since` deduction blocks admitting k4 when remaining headroom < 3 GiB + 2 MiB
        // even before another OS poll occurs (here k3 put brought sampled commit to 3 GiB + 4 MiB -> remaining 0 after resample if dropped).
        commit_left.store(decoded::FREE_COMMIT_FLOOR + (1 << 20), Ordering::Relaxed);
        cache.expire_commit_sample_for_test();
        assert!(!cache.should_capture_with(k4, 2 << 20, &probe));
        // Just below 3 GiB (but >= 2.5 GiB) refuses new growth without discarding existing 12 MiB.
        assert_eq!(cache.bytes(), 12 << 20);

        // Below TRIM_COMMIT_FLOOR (2.5 GiB): actively trims by at least 25% and refuses.
        commit_left.store(decoded::TRIM_COMMIT_FLOOR - (1 << 20), Ordering::Relaxed);
        cache.expire_commit_sample_for_test();
        assert!(!cache.should_capture_with(k4, 2 << 20, &probe));
        assert!(cache.bytes() <= (9 << 20));
        assert_eq!(cache.bytes(), cache.exact_sum_for_test());

        // Below CRITICAL_COMMIT_FLOOR (1.5 GiB): drains completely to 0.
        commit_left.store(decoded::CRITICAL_COMMIT_FLOOR - 1, Ordering::Relaxed);
        cache.expire_commit_sample_for_test();
        assert!(!cache.should_capture_with(k4, 2 << 20, &probe));
        assert_eq!(cache.bytes(), 0);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn decoded_cache_trims_on_pressure_callback_and_on_stale_get() {
        let cache = decoded::DecodedCache::with_limit(64 << 20);
        let commit_left = AtomicU64::new(decoded::FREE_COMMIT_FLOOR + (64 << 20));
        let probe = || Some(commit_left.load(Ordering::Relaxed));
        let file = decoded::file_id(r"C:\assets\pressure.pak", test_stamp());

        let keys: Vec<_> = (0..4u64)
            .map(|i| decoded::key(file, i * 0x1000, 1024, 4 << 20, BCPACK))
            .collect();
        for (i, &k) in keys.iter().enumerate() {
            assert!(!cache.should_capture_with(k, 4 << 20, &probe));
            assert!(cache.should_capture_with(k, 4 << 20, &probe));
            cache.put(k, std::sync::Arc::from(vec![i as u8 + 1; 4 << 20]));
        }
        assert_eq!(cache.bytes(), 16 << 20);

        // External sweep callback trims by 25% on non-critical pressure,
        // even when DStorage itself is completely idle.
        cache.trim_on_pressure(false);
        assert_eq!(cache.bytes(), 12 << 20);
        assert_eq!(cache.bytes(), cache.exact_sum_for_test());

        // When serving cache hits through `get_with`, a stale commit sample below
        // TRIM_COMMIT_FLOOR trims without needing a `should_capture_with` call.
        commit_left.store(decoded::TRIM_COMMIT_FLOOR - (1 << 20), Ordering::Relaxed);
        cache.expire_commit_sample_for_test();
        let _ = cache.get_with(keys[3], &probe);
        assert!(cache.bytes() <= (9 << 20));
        assert_eq!(cache.bytes(), cache.exact_sum_for_test());

        // External sweep callback drains completely on critical commit pressure.
        cache.trim_on_pressure(true);
        assert_eq!(cache.bytes(), 0);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn decoded_cache_concurrent_operations_keep_exact_byte_invariant() {
        let limit = 64 * 1024u64;
        let cache = std::sync::Arc::new(decoded::DecodedCache::with_limit(limit));
        let ample = std::sync::Arc::new(|| Some(16u64 << 30));
        let file = decoded::file_id(r"C:\assets\shared.pak", test_stamp());
        std::thread::scope(|scope| {
            for t in 0..8u64 {
                let cache = cache.clone();
                let ample = ample.clone();
                scope.spawn(move || {
                    for iter in 0..120u64 {
                        let slot = (iter * 7 + t) % 24;
                        let key = decoded::key(file, slot * 4096, 512, 8192, ZLIB);
                        let _ = cache.get(key);
                        let sz = 4096 + (((slot + iter) % 3) as usize) * 2048;
                        if cache.should_capture_with(key, sz, &*ample) {
                            cache.put(key, std::sync::Arc::from(vec![(slot & 0xff) as u8; sz]));
                        }
                        if iter % 15 == 0 {
                            cache.trim(limit / 2);
                        }
                    }
                });
            }
        });
        assert!(cache.bytes() <= limit);
        assert_eq!(cache.bytes(), cache.exact_sum_for_test());
    }
}
