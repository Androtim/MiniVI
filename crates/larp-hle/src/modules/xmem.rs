//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, ERROR_INVALID_PARAMETER, HANDLE, INVALID_HANDLE_VALUE,
    SetLastError,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_FREE,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_RESERVE,
    UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQuery, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// The title's own memory, for `XMemGetWorkingSetStatistics`: what it got
// from this module, counted apart from the rest of the process (the
// layer's own memory and the card's copies of title memory).
// shortcut: memory the title gets from the host directly (its imports of
// `VirtualAlloc` and the heap functions) is not in it.

/// A reservation of the title's: its size, and a number of its own
/// ([`NEXT_RESERVATION`]), so the one at a base can be told from one made
/// there later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TitleReservation {
    size: usize,
    id: u64,
}

/// Reservations made by `XMemVirtualAlloc` (not placeholders), by base.
/// Their committed private pages are the title's. Recorded only while the
/// title is told its own memory ([`tracking`]).
static RESERVATIONS: Mutex<BTreeMap<usize, TitleReservation>> = Mutex::new(BTreeMap::new());
static NEXT_RESERVATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn reservations() -> MutexGuard<'static, BTreeMap<usize, TitleReservation>> {
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records a reservation of the title's at `base`.
fn record_reservation(base: usize, size: usize) {
    let id = NEXT_RESERVATION.fetch_add(1, Ordering::Relaxed);
    reservations().insert(base, TitleReservation { size, id });
}

/// Whether reservations are recorded and their releases watched: only when
/// the title is told its own memory (`LARP_TITLE_MEMORY=title`), so the
/// default path takes no lock and no hook. Always in this crate's tests.
fn tracking() -> bool {
    cfg!(test) || report_title_memory()
}

/// Whether an `XMemVirtualAlloc` of `kind` (as made on the host) makes a
/// reservation to record: a new one, not a placeholder (a commit inside a
/// reservation is in it).
fn records(kind: u32) -> bool {
    kind & MEM_RESERVE != 0 && kind & MEM_RESERVE_PLACEHOLDER == 0
}

/// Bytes of `XMemAllocDefault` blocks not freed yet (outside 32-bit
/// memory, which is a reservation above).
static HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Bytes of physical pages allocated and not freed yet.
static PHYSICAL_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The committed private bytes of `reservations`; a reservation found
/// released is forgotten and counts nothing.
///
/// A live reservation is one allocation: every region in its span is
/// reserved or committed and has its base as `AllocationBase`. So a region
/// anywhere in the span that is free or belongs to another allocation means
/// it was released (and the span perhaps reused, in part, by memory that
/// is not the title's), checked on every region, not only the first.
///
/// `None` when a query failed partway (the host answered nothing, or a region
/// of no size): a partial total would under-count, so none is given; the
/// reservation is kept, to be walked again.
fn committed_private(reservations: &mut BTreeMap<usize, usize>) -> Option<usize> {
    committed_private_with(reservations, |at| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries our own address space into `info`.
        let known = unsafe {
            VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
        } != 0;
        known.then_some(info)
    })
}

/// [`committed_private`] with the region at an address told by `query`.
fn committed_private_with(
    reservations: &mut BTreeMap<usize, usize>,
    mut query: impl FnMut(usize) -> Option<MEMORY_BASIC_INFORMATION>,
) -> Option<usize> {
    use windows_sys::Win32::System::Memory::MEM_PRIVATE;
    let mut total = 0;
    let mut complete = true;
    reservations.retain(|&base, &mut size| {
        let end = base.saturating_add(size);
        let mut at = base;
        let mut committed = 0;
        while at < end {
            let Some(info) = query(at).filter(|info| info.RegionSize != 0) else {
                complete = false;
                break;
            };
            if info.State == MEM_FREE || info.AllocationBase as usize != base {
                return false;
            }
            let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
            if next <= at {
                break;
            }
            if info.State == MEM_COMMIT && info.Type == MEM_PRIVATE {
                committed += next - at;
            }
            at = next;
        }
        total += committed;
        true
    });
    complete.then_some(total)
}

/// Releases the reservation at `base` with `free`, and if it succeeded
/// forgets it: from then on its addresses are not the title's, even if a
/// later allocation of the same base and size takes them, which the walk
/// could not tell apart. Only the entry read before the release is
/// forgotten: another thread can be given the same base between the
/// release and the forgetting, and its new reservation stays.
fn release_reservation(base: usize, free: impl FnOnce() -> bool) -> bool {
    let before = reservations().get(&base).copied();
    let freed = free();
    if freed && let Some(entry) = before {
        let mut map = reservations();
        if map.get(&base) == Some(&entry) {
            map.remove(&base);
        }
    }
    freed
}

/// The title's `VirtualFree` (kernel32 and the memory API set, listed only
/// while [`tracking`]): the host's, and a released reservation of the
/// title's is forgotten ([`release_reservation`]).
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    // SAFETY: the title's own arguments, to the host function of the same name.
    let free = || unsafe { VirtualFree(address, size, kind) };
    if kind & MEM_RELEASE == 0 {
        return free();
    }
    let mut freed = 0;
    release_reservation(address as usize, || {
        freed = free();
        freed != 0
    });
    freed
}

/// Forgets the reservations of `recorded` (a copy) that the walk dropped
/// from `walked`, each only if it is still the one copied: one recorded
/// since at the same base has another number and stays.
fn forget_walked_out(recorded: &[(usize, TitleReservation)], walked: &BTreeMap<usize, usize>) {
    let mut live = reservations();
    for (base, entry) in recorded {
        if !walked.contains_key(base) && live.get(base) == Some(entry) {
            live.remove(base);
        }
    }
}

/// The title's own memory in use: what it committed of its `XMemVirtualAlloc`
/// reservations, its `XMemAllocDefault` blocks and its physical pages. Walked
/// again at most every 250 ms (the title asks often). When a walk is not
/// complete ([`committed_private`]) the last complete figure stands, and is
/// walked for again at the next asking; `None` before there is one.
fn title_used() -> Option<usize> {
    use std::time::{Duration, Instant};
    static LAST: Mutex<Option<(Instant, usize)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, used)) = *last
        && at.elapsed() < Duration::from_millis(250)
    {
        return Some(used);
    }
    // A copy is walked, so recording a reservation (`XMemVirtualAlloc`)
    // never waits for the walk; the lock is taken again only to forget the
    // reservations found released.
    let recorded: Vec<(usize, TitleReservation)> =
        reservations().iter().map(|(&base, &entry)| (base, entry)).collect();
    let mut walked: BTreeMap<usize, usize> =
        recorded.iter().map(|&(base, entry)| (base, entry.size)).collect();
    let private = committed_private(&mut walked);
    // Those found released are released, complete walk or not.
    if walked.len() < recorded.len() {
        forget_walked_out(&recorded, &walked);
    }
    let private = private?;
    // `PHYSICAL_BYTES` counts every physical page the title holds, those of
    // its alias pool too, which commit no memory of the process: so this
    // can exceed the process' own committed figure.
    let used =
        private + HEAP_BYTES.load(Ordering::Relaxed) + PHYSICAL_BYTES.load(Ordering::Relaxed);
    *last = Some((Instant::now(), used));
    Some(used)
}

/// `LARP_TITLE_MEMORY=title`: tell the title its own memory as what it uses
/// ([`title_used`]). Otherwise (`process`, the default) all the process has
/// committed, as before.
pub(crate) fn report_title_memory() -> bool {
    static TITLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TITLE.get_or_init(|| {
        let value = std::env::var("LARP_TITLE_MEMORY").ok();
        let title = title_mode(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(
                value = ?value,
                "LARP_TITLE_MEMORY is neither `title` nor `process`: taken as `process`"
            );
            false
        });
        tracing::info!(
            title,
            "title memory: what the title is told it uses (LARP_TITLE_MEMORY=title|process)"
        );
        title
    })
}

/// What a value of `LARP_TITLE_MEMORY` asks: `Some(true)` for `title`,
/// `Some(false)` for `process` or none, `None` for anything else.
fn title_mode(value: Option<&str>) -> Option<bool> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "process") => Some(false),
        Some("title") => Some(true),
        Some(_) => None,
    }
}

/// What the title is told it uses: its own memory (`own`) when it is told
/// that and there is a figure, otherwise what the process has committed.
fn told(own: Option<usize>, process: usize, title: bool) -> usize {
    own.filter(|_| title).unwrap_or(process)
}

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
const MAPPABLE: u64 = 0x20;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// With `MEM_RELEASE`: joins placeholders that lie side by side (not in
/// windows-sys' memory module).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (asked_kind, asked_protect) = (kind, protect);
    let explicit_mapping = flags & MAPPABLE != 0;
    let clustered = explicit_mapping && kind & PAGES_64K == PAGES_2M && kind & MEM_COMMIT == 0;
    let (base, size) = if clustered {
        let aligned = (base as usize) & !(CLUSTER_SIZE - 1);
        let Some(size) = size
            .checked_add(base as usize - aligned)
            .and_then(|len| len.checked_next_multiple_of(CLUSTER_SIZE))
            .filter(|_| size != 0)
        else {
            return invalid_mapping();
        };
        (aligned as *mut c_void, size)
    } else {
        (base, size)
    };
    let (lowest, highest) = address_range(flags);
    // GXDK placeholders can later be replaced by 2 MiB pages. Check the
    // title's flags, not the placeholders synthesized below for 64 KiB pages.
    let align_2m = kind & MEM_RESERVE_PLACEHOLDER != 0 || kind & PAGES_64K == PAGES_2M;
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if align_2m { 2 * MIB } else { 0 },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // Windows needs a placeholder under a pagefile view. Keep the title's
    // page size and protection for the view that will replace it.
    let placeholder = clustered || (kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0);
    let reservation = Reservation {
        size,
        clustered,
        protect: if explicit_mapping && placeholder { protect } else { PAGE_READWRITE },
    };
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            if explicit_mapping {
                physical().reservations.insert(base as usize, reservation);
            }
            larp_gpu::regions::reserved(base as usize, size, asked_kind, flags, asked_protect, true);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    // The write-combined heap is committed as the title allocates from it
    // (`larp_gpu::wcdemand`), where its allocator's entries are hooked.
    let on_demand = base.is_null() && larp_gpu::wcdemand::on_demand(asked_kind, flags, asked_protect);
    if on_demand {
        kind &= !MEM_COMMIT;
    }
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`larp_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    } else {
        // At an address of the title's own: none of it stays kept.
        give_back(base as usize, size);
    }
    // 32-bit memory from the low 4 GiB kept for it, where it is kept.
    let kept = if constrained && highest < LOW_END {
        from_kept(size, requirements.Alignment, kind, protect)
    } else {
        None
    };
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let at = kept.unwrap_or_else(|| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                &mut parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    });
    if at.is_null() {
        failed(base, size, kind, flags, protect, constrained && highest < LOW_END);
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc: placed by the host"
        );
    }
    if !at.is_null() {
        larp_gpu::regions::reserved(at as usize, size, asked_kind, flags, asked_protect, !base.is_null());
        if tracking() && records(kind) {
            record_reservation(at as usize, size);
        }
    }
    if on_demand && !at.is_null() {
        larp_gpu::wcdemand::reserved(at as usize, size, protect);
    }
    // What physical pages are mapped into, for their places
    // (`Physical::wanted`).
    if !at.is_null() && kind & MEM_RESERVE != 0 {
        if kind & MEM_RESERVE_PLACEHOLDER != 0 {
            physical().reservations.insert(at as usize, reservation);
        } else {
            physical().reservations.remove(&(at as usize));
        }
    }
    at
}

/// A reservation of the title the host refused: said, with the state of the
/// low 4 GiB for a 32-bit one (the title stops itself when it is refused
/// one at its graphics setup). The first eight, then each power of two.
fn failed(base: *mut c_void, size: usize, kind: u32, flags: u64, protect: u32, low: bool) {
    let error = std::io::Error::last_os_error();
    static FAILED: AtomicU32 = AtomicU32::new(0);
    let n = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 8 && !n.is_power_of_two() {
        return;
    }
    let state = if low { low_memory_state() } else { String::new() };
    tracing::warn!(
        n,
        size,
        at = format_args!("{base:p}"),
        kind = format_args!("{kind:#x}"),
        flags = format_args!("{flags:#x}"),
        protect = format_args!("{protect:#x}"),
        %error,
        low = %state,
        "XMemVirtualAlloc: the host refused it"
    );
}

// ---- The low 4 GiB, kept for the title's 32-bit memory ----
//
// The title's 32-bit memory (`ADDRESS_32BIT`) is small: chiefly its
// descriptor memory, a placeholder of 185 MiB it asks for in its graphics
// setup. With the host's bottom-up address randomization on (Windows'
// default for a program with high-entropy addresses, as larp is), the host's
// own memory lies far above 4 GiB: at the end of the title's graphics setup
// 3910 MiB of the low 4 GiB are free (one run's map). With it off (Windows
// Security, Exploit protection: "Randomize memory allocations (Bottom-up
// ASLR)" or "High-entropy ASLR"), the host's heaps, thread stacks, mapped
// files and the driver's memory fill the low 4 GiB from the bottom before the
// title asks: the same map leaves 6 MiB free, the title's 185 MiB just
// fitting. On a host that has loaded a little more by then (a full pipeline
// or shader cache of the driver's), the placeholder finds no room
// (`STATUS_NO_MEMORY`) and the title stops itself in its graphics setup
// (wizardslop #4, an RX 6900 XT: every start once its caches were full, a
// first start with empty ones getting by).
//
// So when the host's memory lands there ([`keep_low_memory`]), every free
// range of the low 4 GiB is reserved at the start as a placeholder of ours,
// and the title's 32-bit reservations are served from those ([`from_kept`]):
// the host's memory goes above 4 GiB, as with the randomization on.

/// The end of the low 4 GiB.
const LOW_END: usize = 1 << 32;

/// The ranges of the low 4 GiB reserved for the title as placeholders of
/// ours, by start: their length.
static KEPT: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// Whether the low 4 GiB is kept ([`keep_low_memory`]); [`KEPT`] is not
/// looked at otherwise.
static KEEPING: AtomicBool = AtomicBool::new(false);

fn kept() -> MutexGuard<'static, BTreeMap<usize, usize>> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Keeps the free part of the low 4 GiB for the title's 32-bit memory when
/// the host's own memory lands there: a reservation of the host's choice,
/// made and let go, below 4 GiB (see above). Not under Wine, whose own
/// placement of memory nothing here has looked at. `LARP_LOW_MEMORY=keep`
/// keeps it whatever the reservation's place, `leave` never. Call first
/// thing in a run, before the host's big allocations (the title's file and
/// its patched copy are read next).
pub fn keep_low_memory() {
    let asked = std::env::var("LARP_LOW_MEMORY").ok();
    let asked = asked.as_deref().map(str::trim);
    // SAFETY: a plain reservation of the host's choice, let go at once.
    let probe = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
    if probe != 0 {
        // SAFETY: the reservation just made, whole.
        unsafe { VirtualFree(probe as *mut c_void, 0, MEM_RELEASE) };
    }
    let low = probe != 0 && probe < LOW_END;
    let keep = match asked {
        Some("keep") => true,
        Some("leave") => false,
        _ => low && !on_wine(),
    };
    if !keep {
        tracing::debug!(
            probe = format_args!("{probe:#x}"),
            "low memory: left to the system (the host's memory lands above 4 GiB, or LARP_LOW_MEMORY=leave)"
        );
        return;
    }
    let (bytes, ranges) = keep_free(&mut kept());
    KEEPING.store(true, Ordering::Release);
    tracing::info!(
        probe = format_args!("{probe:#x}"),
        asked = asked.unwrap_or(""),
        kept_mb = bytes >> 20,
        ranges,
        "low memory: the host's own memory lands in the low 4 GiB (Windows' bottom-up address randomization \
         is off for this program); its free part is kept for the title's 32-bit memory"
    );
}

/// Whether we run under Wine (ntdll exports `wine_get_version`).
fn on_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain lookups in ntdll, always loaded.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
    }
}

/// Reserves every free range of the low 4 GiB (its whole 64 KiB blocks) as
/// a placeholder into `kept`: the bytes and ranges it kept.
fn keep_free(kept: &mut BTreeMap<usize, usize>) -> (usize, usize) {
    let (mut bytes, mut ranges) = (0, 0);
    // (the first 64 KiB are never given out)
    let mut at = PAGE;
    while at < LOW_END {
        // SAFETY: MEMORY_BASIC_INFORMATION is plain data.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries the process's own address space into `info`.
        if unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let start = info.BaseAddress as usize;
        let past = start.saturating_add(info.RegionSize);
        if past <= at {
            break;
        }
        if info.State == MEM_FREE {
            let (from, to) = (start.next_multiple_of(PAGE), past.min(LOW_END) / PAGE * PAGE);
            if to > from {
                // SAFETY: a placeholder over free addresses; a range taken
                // in the meantime fails and is left.
                let got = unsafe {
                    VirtualAlloc2(
                        GetCurrentProcess(),
                        from as *const c_void,
                        to - from,
                        MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                        PAGE_NOACCESS,
                        std::ptr::null_mut(),
                        0,
                    )
                };
                if got as usize == from {
                    kept.insert(from, to - from);
                    bytes += to - from;
                    ranges += 1;
                }
            }
        }
        at = past;
    }
    (bytes, ranges)
}

/// A 32-bit reservation of the title (`size` bytes at a multiple of
/// `align`, of `kind` and `protect` as given to the host) from the kept
/// ranges: the smallest that holds it is split. A placeholder asked for is
/// the piece itself; anything else takes the piece's place (the piece let
/// go, then reserved at its address: a host allocation landing there in
/// between makes it try the next). When nothing kept holds it, what has
/// come free in the low 4 GiB since (the title's own releases) is kept
/// first, once. None: not kept, or no room; the host is asked as before.
fn from_kept(size: usize, align: usize, kind: u32, protect: u32) -> Option<*mut c_void> {
    if size == 0 || !KEEPING.load(Ordering::Acquire) {
        return None;
    }
    let len = size.checked_next_multiple_of(PAGE)?;
    if len > LOW_END {
        return None;
    }
    let align = align.max(PAGE);
    let mut kept = kept();
    let mut topped = false;
    for _ in 0..8 {
        let Some(at) = carve(&mut kept, len, align) else {
            if topped {
                return None;
            }
            topped = true;
            keep_free(&mut kept);
            continue;
        };
        if kind & MEM_RESERVE_PLACEHOLDER != 0 && len == size {
            return Some(at as *mut c_void);
        }
        // SAFETY: a placeholder of ours, whole.
        unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
        // SAFETY: the title's arguments at an address just let go.
        let got = unsafe {
            VirtualAlloc2(GetCurrentProcess(), at as *const c_void, size, kind, protect, std::ptr::null_mut(), 0)
        };
        if !got.is_null() {
            return Some(got);
        }
        tracing::debug!(at = format_args!("{at:#x}"), size, "low memory: a kept range was taken as it was let go; the next");
    }
    None
}

/// Splits a placeholder of exactly `len` bytes at a multiple of `align` out
/// of the smallest kept range that holds one, and takes it from `kept`. A
/// range that will not split is let go to the system.
fn carve(kept: &mut BTreeMap<usize, usize>, len: usize, align: usize) -> Option<usize> {
    loop {
        let (start, size, at) = kept
            .iter()
            .filter_map(|(&start, &size)| {
                let at = start.checked_next_multiple_of(align)?;
                (at.checked_add(len).is_some_and(|end| end <= start + size)).then_some((start, size, at))
            })
            .min_by_key(|&(_, size, _)| size)?;
        kept.remove(&start);
        let past = start + size;
        // SAFETY: a range inside a placeholder of ours.
        if (at, len) != (start, size) && unsafe { VirtualFree(at as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
            let error = std::io::Error::last_os_error();
            tracing::debug!(start = format_args!("{start:#x}"), size, %error, "low memory: a kept range would not split; let go");
            // SAFETY: a placeholder of ours, whole.
            unsafe { VirtualFree(start as *mut c_void, 0, MEM_RELEASE) };
            continue;
        }
        if at > start {
            kept.insert(start, at - start);
        }
        if past > at + len {
            kept.insert(at + len, past - (at + len));
        }
        return Some(at);
    }
}

/// Before the title reserves at an address of its own: what is kept of
/// `[base, base + size)` (in whole 64 KiB blocks) is let go to the system.
fn give_back(base: usize, size: usize) {
    if !KEEPING.load(Ordering::Acquire) || base >= LOW_END {
        return;
    }
    let end = base.saturating_add(size.max(1));
    let mut kept = kept();
    let meeting: Vec<(usize, usize)> = kept
        .range(..end)
        .filter(|&(&start, &len)| start + len > base)
        .map(|(&start, &len)| (start, len))
        .collect();
    for (start, len) in meeting {
        kept.remove(&start);
        let past = start + len;
        let from = (base / PAGE * PAGE).max(start);
        let to = end.saturating_add(PAGE - 1) / PAGE * PAGE;
        let to = to.min(past);
        // SAFETY: a range inside a placeholder of ours.
        if (from, to) != (start, past) && unsafe { VirtualFree(from as *mut c_void, to - from, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } == 0 {
            // SAFETY: a placeholder of ours, whole.
            unsafe { VirtualFree(start as *mut c_void, 0, MEM_RELEASE) };
            continue;
        }
        // SAFETY: the placeholder just split out, whole.
        unsafe { VirtualFree(from as *mut c_void, 0, MEM_RELEASE) };
        if from > start {
            kept.insert(start, from - start);
        }
        if past > to {
            kept.insert(to, past - to);
        }
    }
}

/// The low 4 GiB as the host has it: free, in how many ranges, the
/// largest; and what of it is kept.
fn low_memory_state() -> String {
    let (mut free, mut ranges, mut largest) = (0usize, 0usize, 0usize);
    let mut at = 0usize;
    while at < LOW_END {
        // SAFETY: MEMORY_BASIC_INFORMATION is plain data.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries the process's own address space into `info`.
        if unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let past = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if past <= at {
            break;
        }
        if info.State == MEM_FREE {
            let len = past.min(LOW_END) - info.BaseAddress as usize;
            free += len;
            ranges += 1;
            largest = largest.max(len);
        }
        at = past;
    }
    let kept: usize = if KEEPING.load(Ordering::Acquire) { kept().values().sum() } else { 0 };
    format!(
        "the low 4 GiB: {} MiB free in {ranges} ranges, the largest {} MiB; {} MiB kept for the title",
        free >> 20,
        largest >> 20,
        kept >> 20
    )
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::debug!(found = at != 0, "xmem allocation hooks: looked up");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    HEAP_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Whether `address` can be a header-prefixed block of [`XMemAllocDefault`]: those are aligned
/// to 16 bytes at least ([`layout`]) and lie in the process's user addresses. The title's own
/// FSR 4, when its stored pipelines are refused (`DeserializeComputePipelineStateX`), frees
/// the marker `0xFFFFFDEADBEEF` through `XMemFree`; reading a header below it is an access
/// violation at an address outside the address space.
fn header_block(address: usize) -> bool {
    /// The highest user-mode address of a 64-bit Windows process.
    const USER_TOP: usize = 0x7FFF_FFFE_FFFF;
    address <= USER_TOP && address.is_multiple_of(1 << 4)
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            let free = || VirtualFree(address, 0, MEM_RELEASE) != 0;
            if tracking() {
                release_reservation(address as usize, free);
            } else {
                free();
            }
            return;
        }
        if !header_block(address as usize) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    address = format_args!("{:#x}", address as usize),
                    attributes = format_args!("{attributes:#x}"),
                    "XMemFree: an address no block of ours has (a marker of the caller's, not memory): left alone (said once)"
                );
            });
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        HEAP_BYTES.fetch_sub(size, Ordering::Relaxed);
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;
const CLUSTER_SIZE: usize = 2 * MIB;
const CLUSTER_PAGES: usize = CLUSTER_SIZE / PAGE;
const XMEM_2MB_CLUSTERS: u64 = 0x2000_0000;

/// A section, and which of its pages are committed (a bit each, in order;
/// `commit`; all of them from the start in a section committed whole): once
/// committed through any view, a page is committed for all.
/// Then its bytes, which of its places hold a page, and how the section
/// is used: an alias pool commits on CPU access; clustered pages have a
/// fixed backing order so the same frames can be mapped at either size.
struct Section(HANDLE, Box<[std::sync::atomic::AtomicU64]>, usize, Mutex<Places>, SectionKind);

#[derive(Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Ordinary,
    Alias,
    Clustered,
}

/// The count of pages the title asks for its alias pool, 0 when not known
/// ([`alias_pool_pages`]).
static ALIAS_POOL_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Pages of the alias pool committed for an access of title memory there.
static ALIAS_POOL_TOUCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title's alias pool is the allocation of `count` physical pages (the
/// count the build's hooks gave the title in place of the console's). The
/// pool's targets and buffers live on the card only and neither the title
/// nor the layer reads or writes their bytes in title memory
/// (`larp_gpu::regions`), so its pages are a reserved section whose
/// views stay uncommitted: addresses for the title to place resources at,
/// and no memory. An access there all the same commits its page, with a
/// warning that counts them. Call before the title runs.
pub fn alias_pool_pages(count: usize) {
    ALIAS_POOL_PAGES.store(count, std::sync::atomic::Ordering::Relaxed);
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn touched(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] > 1 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Whether the page is the pool's is read from the host's own record
        // of it, with no lock: the mapping table is held across a whole
        // change of mapping, a wait for readers included, and a fault passed
        // on while it is held is one no later handler serves: the process
        // dies. A reserved page of a mapped view, outside a change of
        // mapping, is a page of the pool:
        // - only this module of the layer makes sections
        //   (`XMemAllocatePhysicalPages`), so a mapped view of ours is a
        //   view of physical pages (a reserved page of a mapped view made
        //   by another library in the process is committed as well, and
        //   warned of below as the pool's: the address it names tells);
        // - a non-alias section has every page of a view committed (`commit`)
        //   before the change that maps it ends, or the view is taken away
        //   again;
        // - during a change, a fault inside it is waited out by
        //   `larp_gpu::title_memory_remapping`'s handler, which is registered
        //   after this one (at the first change; this one before the title
        //   runs) and so is called first.
        // The state test also keeps a committed page, whatever protection
        // another part of the layer set on it, from being committed again
        // read-write: its fault is not this handler's.
        use windows_sys::Win32::System::Memory::MEM_MAPPED;
        let page = at & !0xFFF;
        // SAFETY: MEMORY_BASIC_INFORMATION is plain data.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries the process's own address space into `info`.
        let known = unsafe { VirtualQuery(page as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
        if !known || info.Type != MEM_MAPPED || info.State != MEM_RESERVE {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: a reserved page of a view of the pool's reserved section.
        // The pool's pages are never marked in `Section`'s committed bits
        // (`commit` returns at once for the pool), so none is left unset here
        // for a later `commit` to trust.
        if unsafe { VirtualAlloc(page as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let n = ALIAS_POOL_TOUCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                n,
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = r.ExceptionInformation[0] == 1,
                "alias pool: the title accessed its memory, the page committed"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of a view of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(touched));
    });
}


/// Which places of a section (64 KiB each, in order) hold a page, a bit
/// each, how many views map each place, and where the search for a free
/// one starts.
#[derive(Default)]
struct Places {
    taken: Vec<u64>,
    mapped: Vec<u32>,
    next: usize,
}

impl Section {
    /// Takes a place for a page: `wanted` if it is in the section and
    /// free, else the first free one. Freed places are returned by
    /// [`Self::give`] once no view maps them.
    fn take(&self, wanted: Option<usize>) -> usize {
        let n = self.2 / PAGE;
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
        if places.taken.is_empty() {
            places.taken = vec![0; n.div_ceil(64)];
        }
        let free = |places: &Places, i: usize| {
            places.taken[i / 64] >> (i % 64) & 1 == 0
                && places.mapped.get(i).copied().unwrap_or(0) == 0
        };
        let at = match wanted.filter(|&i| i < n && free(&places, i)) {
            Some(i) => i,
            None => {
                while places.next < n && !free(&places, places.next) {
                    places.next += 1;
                }
                places.next.min(n.saturating_sub(1))
            }
        };
        places.taken[at / 64] |= 1 << (at % 64);
        at
    }

    /// Returns a freed page's place bit in [`Places::taken`] for reuse.
    /// If a view still maps it, [`Self::view_removed`] rewinds `next` when
    /// the last view is unmapped.
    fn give(&self, at: usize) {
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(word) = places.taken.get_mut(at / 64) {
            *word &= !(1 << (at % 64));
            if places.mapped.get(at).copied().unwrap_or(0) == 0 {
                places.next = places.next.min(at);
            }
        }
    }

    /// Notes that a view now maps `count` slices starting at `start`.
    fn view_added(&self, start: usize, count: usize) {
        let n = self.2 / PAGE;
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
        if places.mapped.is_empty() {
            places.mapped = vec![0; n];
        }
        for i in start..start.saturating_add(count).min(n) {
            places.mapped[i] += 1;
        }
    }

    /// Notes that a view over `count` slices starting at `start` was removed,
    /// rewinding `next` for any already-freed slice whose last view went away.
    fn view_removed(&self, start: usize, count: usize) {
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
        for i in start..start.saturating_add(count).min(places.mapped.len()) {
            places.mapped[i] = places.mapped[i].saturating_sub(1);
            if places.mapped[i] == 0
                && places.taken.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 0)
            {
                places.next = places.next.min(i);
            }
        }
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.0) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it, plus the view's host page protection.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
    protect: u32,
}

/// A page the title holds: its section, and its place in it once it has
/// one ([`Physical::assign`]).
struct Page {
    section: Arc<Section>,
    place: Option<usize>,
}

#[derive(Clone, Copy)]
struct Reservation {
    size: usize,
    clustered: bool,
    protect: u32,
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Page>,
    /// The title's reservations that take physical pages, by base: their
    /// length ([`Physical::wanted`]).
    reservations: BTreeMap<usize, Reservation>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// The placeholders known to cover exactly a range (`map` needs no
    /// split there).
    placeholders: Placeholders,
}

/// Placeholders known to cover exactly `[start, start + len)`, by start:
/// what our own calls left behind. A view taken away with its placeholder
/// kept leaves one of exactly its range, and a split one of exactly the
/// range split out (and, if the placeholder split was known, one of exactly
/// each part left over on either side). The system never joins
/// placeholders on its own, and we never ask it to. A mapping, or anything
/// that makes a belief doubtful, forgets every placeholder it touches.
/// Belief is never trusted: a view mapped where a placeholder is believed
/// to be, and failing, is mapped again after the split the belief spared.
#[derive(Default)]
struct Placeholders(BTreeMap<usize, usize>);

impl Placeholders {
    /// Whether `[base, base + len)` is known to be exactly one placeholder.
    fn exact(&self, base: usize, len: usize) -> bool {
        self.0.get(&base) == Some(&len)
    }

    /// Whether a placeholder is known to start at `at`.
    fn starts(&self, at: usize) -> bool {
        self.0.contains_key(&at)
    }

    /// Whether a placeholder is known to end at `at`.
    fn ends(&self, at: usize) -> bool {
        self.0.range(..at).next_back().is_some_and(|(&start, &len)| start + len == at)
    }

    /// Forgets the placeholders known to meet `[base, base + len)`.
    fn forget(&mut self, base: usize, len: usize) {
        let end = base + len;
        if let Some((&at, &size)) = self.0.range(..base).next_back()
            && at + size > base
        {
            self.0.remove(&at);
        }
        let inside: Vec<usize> = self.0.range(base..end).map(|(&at, _)| at).collect();
        for at in inside {
            self.0.remove(&at);
        }
    }

    /// `[base, base + len)` is now exactly one placeholder: a view of it
    /// taken away with its placeholder kept.
    fn one(&mut self, base: usize, len: usize) {
        self.forget(base, len);
        self.0.insert(base, len);
    }

    /// `[base, base + len)` was split out of the placeholder holding it.
    fn split(&mut self, base: usize, len: usize) {
        let end = base + len;
        let holder = self
            .0
            .range(..=base)
            .next_back()
            .map(|(&at, &size)| (at, at + size))
            .filter(|&(_, past)| past >= end);
        self.one(base, len);
        if let Some((at, past)) = holder {
            if at < base {
                self.0.insert(at, base - at);
            }
            if past > end {
                self.0.insert(end, past - end);
            }
        }
    }
}

impl Physical {
    /// Where `page` lives. A page gets its place in its section the first
    /// time it is asked for: `wanted` if that place is free, else the
    /// first free one. The title chooses which of an allocation's pages go
    /// where, and maps one allocation over a whole reservation in an order
    /// of its own (its graphics heap: the fourth region first); with the
    /// place taken from the address ([`Physical::wanted`]) the section
    /// follows the addresses, and memory that is consecutive for the
    /// title is consecutive in the section.
    fn assign(&mut self, page: usize, wanted: Option<usize>) {
        if let Some(p) = self.pages.get_mut(&page)
            && p.place.is_none()
        {
            p.place = Some(p.section.take(wanted));
        }
    }

    /// Where `page` lives, if it has a place yet.
    fn placed(&self, page: usize) -> Option<Slice> {
        let p = self.pages.get(&page)?;
        Some(Slice { section: p.section.clone(), index: p.place?, protect: PAGE_READWRITE })
    }

    /// The place that keeps a page mapped at `address` in the order of
    /// the addresses: its distance in pages from the start of the
    /// reservation it is mapped into.
    fn wanted(&self, address: usize) -> Option<usize> {
        self.reservation(address).map(|(base, _)| (address - base) / PAGE)
    }

    fn reservation(&self, address: usize) -> Option<(usize, Reservation)> {
        let (&base, &r) = self.reservations.range(..=address).next_back()?;
        (address - base < r.size).then_some((base, r))
    }

    /// The cluster head must be aligned, come from a clustered allocation,
    /// and still have all its frames owned by the title.
    fn cluster(&self, head: usize) -> Option<impl Iterator<Item = usize>> {
        let first = self.pages.get(&head)?;
        if first.section.4 != SectionKind::Clustered || !head.is_multiple_of(CLUSTER_PAGES * FRAMES) {
            return None;
        }
        let pages = (0..CLUSTER_PAGES).map(move |i| head + i * FRAMES);
        pages
            .clone()
            .all(|page| self.pages.get(&page).is_some_and(|p| Arc::ptr_eq(&p.section, &first.section)))
            .then_some(pages)
    }
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});
/// Published with the physical page table locked, so working-set queries
/// need not wait for maps or count its views.
static PHYSICAL_PAGE_COUNT: AtomicU32 = AtomicU32::new(0);

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let clustered = flags & XMEM_2MB_CLUSTERS != 0;
    if clustered && !n.is_multiple_of(CLUSTER_PAGES) {
        // SAFETY: the title supplied the count, and no pages were allocated.
        unsafe {
            count.write(0);
            SetLastError(ERROR_INVALID_PARAMETER);
        }
        return 0;
    }
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // Always SEC_RESERVE (#526): views are committed on map for Ordinary and
    // Clustered sections, or on first touch for Alias pool sections, avoiding
    // charging multi-GiB sections against the host commit limit upfront.
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | SEC_RESERVE,
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages: failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages: allocated"
    );
    let pool = !clustered && n == ALIAS_POOL_PAGES.load(Ordering::Relaxed);
    let committed = (0..n.div_ceil(64))
        .map(|_| std::sync::atomic::AtomicU64::new(0))
        .collect();
    let kind = if clustered {
        SectionKind::Clustered
    } else if pool {
        SectionKind::Alias
    } else {
        SectionKind::Ordinary
    };
    let section = Arc::new(Section(handle, committed, size, Mutex::default(), kind));
    PHYSICAL_BYTES.fetch_add(size, Ordering::Relaxed);
    let mut physical = physical();
    let first = if clustered {
        physical.next_page.next_multiple_of(CLUSTER_PAGES * FRAMES)
    } else {
        physical.next_page
    };
    physical.next_page = first + n * FRAMES;
    for index in 0..n {
        let number = first + index * FRAMES;
        physical.pages.insert(number, Page { section: section.clone(), place: clustered.then_some(index) });
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    PHYSICAL_PAGE_COUNT.store(physical.pages.len() as u32, Ordering::Relaxed);
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        if let Some(page) = physical.pages.remove(&unsafe { *pages.add(i) }) {
            PHYSICAL_BYTES.fetch_sub(PAGE, Ordering::Relaxed);
            if page.section.4 != SectionKind::Clustered
                && let Some(place) = page.place
            {
                page.section.give(place);
            }
        }
    }
    PHYSICAL_PAGE_COUNT.store(physical.pages.len() as u32, Ordering::Relaxed);
    1
}

fn invalid_mapping() -> *mut c_void {
    // SAFETY: sets only this calling thread's last error.
    unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
    std::ptr::null_mut()
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    let empty = pages.is_null();
    // Validate reservation/clusters and check whether already shown or what
    // remapping range must be waited for, under `physical`.
    enum MapPlan {
        Invalid,
        AlreadyShown(usize),
        Proceed {
            len: usize,
            clustered: bool,
            protect: u32,
            expanded: Option<Vec<usize>>,
            range: (usize, usize),
        },
    }
    let inspect = |physical: &Physical| -> MapPlan {
        let reservation = physical.reservation(base);
        let clustered = reservation.is_some_and(|(_, r)| r.clustered);
        let page_size = if clustered { CLUSTER_SIZE } else { PAGE };
        let Some(len) = n.checked_mul(page_size).filter(|&len| base.checked_add(len).is_some()) else {
            return MapPlan::Invalid;
        };
        if base == 0
            || clustered
                && (!base.is_multiple_of(CLUSTER_SIZE)
                    || reservation.is_some_and(|(start, r)| len > r.size - (base - start)))
        {
            return MapPlan::Invalid;
        }
        let expanded = if empty {
            None
        } else {
            // SAFETY: one entry per requested page, at the reservation's page size.
            let raw = unsafe { std::slice::from_raw_parts(pages, n) };
            if clustered {
                let mut out = Vec::with_capacity(len / PAGE);
                for &head in raw {
                    let Some(cluster) = physical.cluster(head) else {
                        return MapPlan::Invalid;
                    };
                    out.extend(cluster);
                }
                Some(out)
            } else {
                Some(raw.to_vec())
            }
        };
        if let Some(wanted) = expanded.as_deref().filter(|p| !p.is_empty())
            && shown_already(physical, base, wanted)
        {
            return MapPlan::AlreadyShown(wanted.len());
        }
        let (from, to) = reach(physical, base, len);
        let range = if expanded.is_none() { (from, to) } else { joins(physical, from, to) };
        let protect = reservation.map_or(PAGE_READWRITE, |(_, r)| r.protect);
        MapPlan::Proceed { len, clustered, protect, expanded, range }
    };
    let _changing;
    let (mut physical, len, clustered, protect, expanded) = {
        let lock = physical();
        let (mut from, mut to, first_len) = match inspect(&lock) {
            MapPlan::Invalid => return invalid_mapping(),
            MapPlan::AlreadyShown(count) => {
                #[cfg(feature = "diagnostics")]
                count_change(count, !empty);
                larp_gpu::mapping_note(3, count as u64);
                return address;
            }
            MapPlan::Proceed { len, range: (from, to), .. } => (from, to, len),
        };
        #[cfg(feature = "diagnostics")]
        count_change(first_len / PAGE, !empty);
        #[cfg(not(feature = "diagnostics"))]
        let _ = first_len;
        drop(lock);
        // Release `PHYSICAL` across `title_memory_remapping`, then re-acquire
        // and re-validate both reservation/cluster ownership and range.
        loop {
            let changing = larp_gpu::title_memory_remapping(from, to - from);
            let lock = physical();
            match inspect(&lock) {
                MapPlan::Invalid => {
                    drop(lock);
                    drop(changing);
                    return invalid_mapping();
                }
                MapPlan::AlreadyShown(count) => {
                    drop(lock);
                    drop(changing);
                    larp_gpu::mapping_note(3, count as u64);
                    return address;
                }
                MapPlan::Proceed {
                    len,
                    clustered,
                    protect,
                    expanded,
                    range: (new_from, new_to),
                } => {
                    if new_from >= from && new_to <= to {
                        _changing = changing;
                        break (lock, len, clustered, protect, expanded);
                    }
                    (from, to) = (from.min(new_from), to.max(new_to));
                    drop(lock);
                    drop(changing);
                }
            }
        }
    };
    // Validate every page handle before unmapping `[base, base + len)` so an
    // invalid page array never leaves the previous virtual range torn down.
    if let Some(pages) = expanded.as_deref() {
        for &page in pages {
            let valid = match physical.pages.get(&page) {
                Some(p) => !clustered || p.place.is_some(),
                None => false,
            };
            if !valid {
                tracing::warn!(page, "XMemMapPhysicalPages: unknown page");
                return std::ptr::null_mut();
            }
        }
    }
    unmap(&mut physical, base, len);
    let Some(pages) = expanded.as_deref() else {
        return address;
    };
    // Pages mapped for the first time take their places by their
    // addresses (`Physical::assign`). Clustered pages have fixed offsets.
    if !clustered {
        let wanted = physical.wanted(base);
        for (k, page) in pages.iter().enumerate() {
            physical.assign(*page, wanted.map(|w| w + k));
        }
    }
    let mut i = 0;
    while i < pages.len() {
        let Some(mut first) = physical.placed(pages[i]) else {
            tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
            return std::ptr::null_mut();
        };
        first.protect = protect;
        // One view per run of consecutive slices of one section.
        let run = 1 + pages[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(page, k)| {
                physical.placed(*page).is_some_and(|s| {
                    Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                })
            })
            .count();
        if let Some(next) = pages.get(i + run).and_then(|page| physical.placed(*page)) {
            let why = if Arc::ptr_eq(&next.section, &first.section) {
                larp_gpu::ViewShort::Place
            } else {
                larp_gpu::ViewShort::Section
            };
            larp_gpu::title_memory_view_short(why, 1);
        }
        if !map_joined(&mut physical, base + i * PAGE, run * PAGE, first) {
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Whether the thread is in `XMemMapPhysicalPagesScatter`.
    static IN_SCATTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics: an `XMemMapPhysicalPages` call of `n` pages, mapping them
/// (`map`) or clearing them, counted by who called: the scattered mapping,
/// or the title from where it returns to (taken from the stack; first frame
/// skipped is this function, the second `XMemMapPhysicalPages`).
#[cfg(feature = "diagnostics")]
#[inline(never)]
fn count_change(n: usize, map: bool) {
    let origin = if IN_SCATTER.get() {
        larp_gpu::MappingOrigin::Scatter
    } else {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame.
        let found = unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1;
        larp_gpu::MappingOrigin::Title {
            at: if found { frame as usize } else { 0 },
            image: crate::runtime::main_image().unwrap_or(0),
        }
    };
    larp_gpu::mapping_change(origin, map, n as u64);
}

/// For the alias pool's layout on the host and its diagnostics line
/// (`larp_gpu::regions::pool_pages`, `log_pool`): each 64 KiB page of `[from, to)` a view shows now, as its address and
/// the physical page it shows, named by its section and its place there
/// ([`Physical::assign`]: one place for each page, kept while the page
/// lives). The views are what is mapped, so nothing more is kept for it.
/// `false`, with nothing listed, while a mapping call holds the table: the
/// askers hold locks of `larp_gpu`'s and do not wait for one (a mapping
/// call waits for the title memory's readers under the table's lock).
fn mapped_pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
    let physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    let first = physical
        .views
        .range(..=from)
        .next_back()
        .filter(|(base, (len, _))| **base + len > from)
        .map_or(from, |(&base, _)| base);
    for (&base, (len, slice)) in physical.views.range(first..to) {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut at = if base < from { base + (from - base).next_multiple_of(PAGE) } else { base };
        while at < (base + len).min(to) {
            out.push((at, [section, slice.index + (at - base) / PAGE]));
            at += PAGE;
        }
    }
    true
}

/// Whether every page of `pages` is shown at `base` on, page after page, by
/// the views mapped now: mapping them there again changes nothing.
fn shown_already(physical: &Physical, base: usize, pages: &[usize]) -> bool {
    pages.iter().enumerate().all(|(k, page)| {
        let at = base + k * PAGE;
        let Some(want) = physical.placed(*page) else {
            return false;
        };
        physical
            .views
            .range(..=at)
            .next_back()
            .filter(|(start, (size, _))| at < *start + size)
            .is_some_and(|(start, (_, slice))| {
                Arc::ptr_eq(&slice.section, &want.section) && slice.index + (at - start) / PAGE == want.index
            })
    })
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // Addresses that follow one another and are all mapped or all cleared
    // go to `XMemMapPhysicalPages` as one run: one view for the pages that
    // also follow one another in their section, one call to take a run
    // away. A view per page made tens of thousands of views, and under
    // Wine every view mapped or taken away costs a walk of the server's
    // list of them all, under the lock over the process's memory map (0.3
    // to 0.4 ms each with the world loaded). Windows cannot cut
    // a mapped view, so a later change of one page of a run takes its view
    // away whole and maps the rest again; a title thread touching the rest
    // in that moment faults, waits and goes on
    // (`larp_gpu::title_memory_remapping`'s handler).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (addresses, pages) = unsafe {
            (std::slice::from_raw_parts(addresses, n), (!pages.is_null()).then(|| std::slice::from_raw_parts(pages, n)))
        };
        let clear = |i: usize| pages.is_none_or(|p| p[i] == 0);
        let runs = (0..n)
            .filter(|&i| i == 0 || addresses[i] as usize != addresses[i - 1] as usize + PAGE || clear(i) != clear(i - 1))
            .count();
        larp_gpu::mapping_note(0, 1);
        larp_gpu::mapping_note(1, n as u64);
        larp_gpu::mapping_note(2, runs as u64);
    }
    // The runs' calls below are counted as the scattered mapping's.
    #[cfg(feature = "diagnostics")]
    let _scattering = {
        struct Scattering;
        impl Drop for Scattering {
            fn drop(&mut self) {
                IN_SCATTER.set(false);
            }
        }
        IN_SCATTER.set(true);
        Scattering
    };
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let address = |i: usize| unsafe { *addresses.add(i) };
    // SAFETY: as above.
    let clear = |i: usize| pages.is_null() || unsafe { *pages.add(i) } == 0;
    // Pages shown already where the title maps them stay out of the runs
    // (a run with one of them inside would be taken away and mapped again
    // whole, a gap over a page that does not change).
    let shown: Vec<bool> = {
        let physical = physical();
        let mut shown = Vec::with_capacity(n);
        for i in 0..n {
            let at = address(i) as usize;
            if physical.reservation(at).is_some_and(|(_, r)| r.clustered) {
                invalid_mapping();
                return 0;
            }
            // SAFETY: inside the title's `n` pages.
            shown.push(!clear(i) && shown_already(&physical, at, unsafe { std::slice::from_raw_parts(pages.add(i), 1) }));
        }
        shown
    };
    let mut i = 0;
    while i < n {
        if shown[i] {
            larp_gpu::mapping_note(3, 1);
            i += 1;
            continue;
        }
        let mut run = 1;
        while i + run < n
            && !shown[i + run]
            && address(i + run) as usize == address(i) as usize + run * PAGE
            && clear(i + run) == clear(i)
        {
            run += 1;
        }
        // SAFETY: inside the title's `n` pages.
        let page = if clear(i) { std::ptr::null() } else { unsafe { pages.add(i) } };
        if XMemMapPhysicalPages(address(i), run, page).is_null() {
            return 0;
        }
        i += run;
    }
    1
}

/// The most a view grows to by joining its neighbours ([`map_joined`]). A
/// view is taken away and mapped again whole for every page that joins it
/// and for every page of it the title changes, and for that moment none of
/// it is mapped.
const VIEW_MOST: usize = 64 * PAGE;

/// [`map`], after joining the view to its neighbours: where the view that
/// ends at `base` shows the places just before `slice`'s in the same
/// section, or the view that starts at the range's end those just after,
/// that view is taken away and one view is mapped over both, up to
/// [`VIEW_MOST`]. So the views follow the places whatever the order the
/// title maps its pages in: its pool at start-up goes page by page, 47,380
/// calls, and one view a page left as many views for the system to keep,
/// which under Wine every later change of mapping walks (the server's list
/// of a process's views: 0.3 to 0.4 ms a call with 50,000 of them,
/// in two runs). The caller's change of mapping holds the neighbours
/// too ([`joins`]).
fn map_joined(physical: &mut Physical, mut base: usize, mut len: usize, mut slice: Slice) -> bool {
    let fresh = (base, base + len);
    let mut joined = 0;
    if let Some((&at, (size, s))) = physical.views.range(..base).next_back()
        && at + size == base
        && size + len <= VIEW_MOST
        && Arc::ptr_eq(&s.section, &slice.section)
        && s.protect == slice.protect
        && s.index + size / PAGE == slice.index
    {
        let (size, s) = (*size, s.clone());
        lift(physical, at);
        (base, len, slice) = (at, len + size, s);
        joined += 1;
    }
    if let Some((size, s)) = physical.views.get(&(base + len))
        && size + len <= VIEW_MOST
        && Arc::ptr_eq(&s.section, &slice.section)
        && s.protect == slice.protect
        && s.index == slice.index + len / PAGE
    {
        let size = *size;
        lift(physical, base + len);
        len += size;
        joined += 1;
    }
    if joined > 0 {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Joined, joined);
        // One placeholder under the view to be: `map` then maps at once.
        join(physical, base, len);
    }
    map(physical, base, len, slice, fresh)
}

/// The bytes a mapping of `[from, to)` changes with the neighbours
/// [`map_joined`] may join: the view ending at `from` and the one starting
/// at `to`, where they could still grow.
fn joins(physical: &Physical, from: usize, to: usize) -> (usize, usize) {
    let mut reach = (from, to);
    if let Some((&at, &(size, _))) = physical.views.range(..from).next_back()
        && at + size == from
        && size < VIEW_MOST
    {
        reach.0 = at;
    }
    if let Some(&(size, _)) = physical.views.get(&to)
        && size < VIEW_MOST
    {
        reach.1 = to + size;
    }
    reach
}

/// Takes the whole view at `at` away, to be mapped again at once as part
/// of a longer one: what it shows does not change, and the GPU side is
/// told so (`larp_gpu::title_memory_view_again`: as for what stays of a
/// view `unmap` cuts).
fn lift(physical: &mut Physical, at: usize) {
    let Some((size, slice)) = physical.views.remove(&at) else {
        return;
    };
    slice.section.view_removed(slice.index, size / PAGE);
    larp_gpu::title_memory_view_again(at, size);
    // SAFETY: a view we mapped; it becomes a placeholder again.
    let unmapped = larp_gpu::mapping_call(true, || unsafe {
        UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, MEM_PRESERVE_PLACEHOLDER)
    });
    if unmapped != 0 {
        physical.placeholders.one(at, size);
    }
    larp_gpu::title_memory_view_call(false, size / PAGE, physical.views.len());
}

/// Joins the placeholders `[base, base + len)` lies over into one of
/// exactly that range: its first and last page are split out of the
/// placeholders that hold them, which makes the range's ends placeholder
/// ends, and those between are joined. Whether it is one now. None of that
/// asks the server anything under Wine.
///
/// An end of the range known to be a placeholder's end already is not split
/// out first. A view lifted to be joined leaves a placeholder of exactly its
/// range ([`lift`]), so a page that joins the view before it finds the
/// range's start known: at one frame reset the title mapped 28,700 pages one
/// by one, each joining the view before it, and each join split a first page
/// out that the joining put back. If the join fails without a split the
/// belief was wrong, and the range is joined with both, as it was before.
fn join(physical: &mut Physical, base: usize, len: usize) -> bool {
    if physical.placeholders.exact(base, len) {
        return true;
    }
    let known = [physical.placeholders.starts(base), physical.placeholders.ends(base + len)];
    join_split(physical, base, len, known) || (known != [false; 2] && join_split(physical, base, len, [false; 2]))
}

/// [`join`] with the range's first and last page split out, but for the
/// ends `spared` (the start, the end).
fn join_split(physical: &mut Physical, base: usize, len: usize, spared: [bool; 2]) -> bool {
    for (edge, spared) in [base, base + len - PAGE].into_iter().zip(spared) {
        if spared {
            continue;
        }
        // SAFETY: splits a placeholder around one page (failing harmlessly
        // when the page is the whole placeholder); acts only on
        // placeholders.
        let split = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe { VirtualFree(edge as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
            |&split| split,
        );
        if split {
            physical.placeholders.split(edge, PAGE);
        }
    }
    // SAFETY: joins placeholders that lie side by side over exactly the
    // range; fails and changes nothing otherwise.
    let joined = larp_gpu::mapping_call_of(
        larp_gpu::MappingCall::Split,
        || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0 },
        |&joined| joined,
    );
    if joined {
        physical.placeholders.one(base, len);
    }
    joined
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder. `fresh` (start, end) is the part of the
/// range that shows the title something new; the rest showed the same
/// pages a moment ago in a view taken away for this one (what stays of a
/// view cut, a neighbour joined), and the GPU side is told nothing of it
/// but the view.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice, fresh: (usize, usize)) -> bool {
    // SAFETY: maps the section in place of the placeholder that is exactly
    // the range; changes nothing where there is none.
    // (Timed with larp_gpu's memory-map calls in diagnostics builds.)
    let replace = || {
        larp_gpu::mapping_call(false, || unsafe {
            MapViewOfFile3(
                slice.section.0,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                slice.protect,
                std::ptr::null_mut(),
                0,
            )
        })
    };
    // Where the range is known to be exactly one placeholder (a page mapped
    // before and taken away since: every mapping of it after the first), a
    // split would fail and change nothing: the view is mapped without one.
    // If that fails the belief was wrong; it is forgotten and the mapping
    // goes on as it would have: split, map.
    let mut view = MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() };
    if physical.placeholders.exact(base, len) {
        larp_gpu::mapping_note(4, 1);
        view = replace();
        if view.Value as usize != base {
            larp_gpu::mapping_note(5, 1);
            physical.placeholders.forget(base, len);
        }
    }
    if view.Value as usize != base {
        // SAFETY: splits the placeholder around the range (failing
        // harmlessly when the range is the whole placeholder or lies over
        // several); acts only on placeholders.
        let split = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
            |&split| split,
        );
        if split {
            physical.placeholders.split(base, len);
        }
        view = replace();
    }
    // A range of several pages may lie over several placeholders (pages
    // taken away one by one leave one each, and the split above only works
    // inside one): they are joined into one, which the view replaces.
    if view.Value as usize != base && len > PAGE && join(physical, base, len) {
        view = replace();
    }
    // Still not: page by page, each inside the placeholder that holds it.
    if view.Value as usize != base && len > PAGE {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Placeholders, len / PAGE);
        return (0..len / PAGE).all(|k| {
            let slice = Slice { index: slice.index + k, ..slice.clone() };
            map(physical, base + k * PAGE, PAGE, slice, fresh)
        });
    }
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "physical pages: mapping failed"
        );
        return false;
    }
    // A view now: no placeholder there.
    physical.placeholders.forget(base, len);
    if !commit(base, len, &slice) {
        // SAFETY: the view just mapped, back to a placeholder.
        if unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) } != 0 {
            physical.placeholders.one(base, len);
        }
        return false;
    }
    // New contents, read-write: the GPU side's copies no longer guard it.
    let (from, to) = (fresh.0.clamp(base, base + len), fresh.1.clamp(base, base + len));
    if from < to {
        larp_gpu::title_memory_remapped(from, to - from);
    }
    // What the range shows now: what the GPU side reads in place, and the
    // addresses that show the same bytes (`larp_gpu` `titleviews`).
    larp_gpu::title_memory_view(base, len, slice.section.0 as usize, (slice.index * PAGE) as u64);
    slice.section.view_added(slice.index, len / PAGE);
    if let Some((old_len, old_slice)) = physical.views.insert(base, (len, slice)) {
        old_slice.section.view_removed(old_slice.index, old_len / PAGE);
    }
    larp_gpu::title_memory_view_call(true, len / PAGE, physical.views.len());
    true
}

/// Commits the section pages a view shows, `slice` and those after it (once
/// per page, whichever view: a page committed through one view is committed
/// in the section, for all).
fn commit(base: usize, len: usize, slice: &Slice) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let pages = slice.index..slice.index + len.div_ceil(PAGE);
    if slice.section.4 == SectionKind::Alias {
        return true;
    }
    let committed = &slice.section.1;
    if pages.clone().all(|i| committed[i / 64].load(Acquire) >> (i % 64) & 1 != 0) {
        return true;
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, slice.protect) }.is_null() {
        for i in pages {
            committed[i / 64].fetch_or(1 << (i % 64), Release);
        }
        return true;
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        larp_loader::log_crash(&commit_limit_message(len, &error, queried.then_some(&info)));
    } else {
        tracing::warn!(len, %error, "physical pages: committing failed");
    }
    false
}

fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "larp: Windows commit limit reached while committing {len} bytes of physical pages: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Start and end of the bytes whose mapping `unmap(physical, base, len)`
/// and mapping `[base, base + len)` again change: the range, and the whole
/// of the views reaching out of it (`unmap` takes them away and maps what
/// stays of them again).
fn reach(physical: &Physical, base: usize, len: usize) -> (usize, usize) {
    let end = base.saturating_add(len);
    if len == 0 {
        return (base, end); // `unmap` changes nothing
    }
    let mut reach = (base, end);
    // As `unmap` finds them: the view holding `base`, the last starting
    // inside (views do not overlap).
    if let Some((&at, &(size, _))) = physical.views.range(..=base).next_back()
        && at + size > base
    {
        reach = (at, end.max(at + size));
    }
    if let Some((&at, &(size, _))) = physical.views.range(base + 1..end).next_back() {
        reach.1 = reach.1.max(at + size);
    }
    reach
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(physical: &mut Physical, base: usize, len: usize) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside.
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        slice.section.view_removed(slice.index, size / PAGE);
        // The part that goes shows nothing from here on; the rest is mapped
        // again below at the same addresses and shows what it showed: the
        // GPU side gives up its guards there (the new views are read-write)
        // and is told nothing else, so that no page the title still uses
        // reads as gone for a moment (a placed texture looked at again).
        let (gone, gone_end) = (at.max(base), (at + size).min(end));
        larp_gpu::title_memory_remapped(gone, gone_end - gone);
        if at < gone {
            larp_gpu::title_memory_view_again(at, gone - at);
        }
        if gone_end < at + size {
            larp_gpu::title_memory_view_again(gone_end, at + size - gone_end);
        }
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let unmapped = larp_gpu::mapping_call(true, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        });
        // A placeholder of exactly the view's range (what is mapped again
        // of it below splits it).
        if unmapped != 0 {
            physical.placeholders.one(at, size);
        }
        larp_gpu::title_memory_view_call(false, size / PAGE, physical.views.len());
        let again = base.saturating_sub(at) + (at + size).saturating_sub(end);
        if again > 0 {
            larp_gpu::title_memory_view_cut(again / PAGE);
        }
        if at < base {
            map(physical, at, base - at, slice.clone(), (at, at));
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice }, (end, end));
        }
    }
}

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and what it uses (see below). No tools memory: a
/// retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    let (gpu_optimal, standard) = larp_gpu::console::current().title_memory();
    // What the title is told, logged at the first asking and at every 1,024th.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    let logged = asked.is_multiple_of(1024);
    // The title's own figure only when it is told it: nothing of it is
    // recorded otherwise ([`tracking`]).
    let title = report_title_memory();
    let own = title.then(title_used).flatten();
    let process = counters.PagefileUsage;
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: told(own, process, title),
        physical_pages: PHYSICAL_PAGE_COUNT.load(Ordering::Relaxed),
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    if logged {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            told_mb = stats.title_used >> 20,
            title_mb = ?own.map(|own| own >> 20),
            process_mb = process >> 20,
            physical_pages = stats.physical_pages,
            "title memory: the title asked how much it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::debug!(kind, size, "XMemTransferMemory: called");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = larp_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    larp_gpu::regions::mapped_pages_from(mapped_pages);
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

/// The title's releases of memory, to forget its reservations as they go
/// (see [`title_virtual_free`]).
pub(crate) fn release_module() -> HleModule {
    HleModule {
        name: "xmem release",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![crate::HleExport {
            name: "VirtualFree",
            address: title_virtual_free as *const () as usize,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A complete walk's total.
    fn walk(reservations: &mut BTreeMap<usize, usize>) -> usize {
        committed_private(reservations).expect("a complete walk")
    }

    /// A query that fails partway gives no total, and the reservation is
    /// kept to be walked again; one that answers every region gives one.
    #[test]
    fn title_memory_walk_with_a_failed_query_gives_no_total() {
        use windows_sys::Win32::System::Memory::MEM_PRIVATE;
        const BASE: usize = 0x10_0000_0000;
        let region = |at: usize, size: usize| {
            MEMORY_BASIC_INFORMATION {
                BaseAddress: at as *mut c_void,
                AllocationBase: BASE as *mut c_void,
                RegionSize: size,
                State: MEM_COMMIT,
                Type: MEM_PRIVATE,
                ..Default::default()
            }
        };
        let mut reservations = BTreeMap::from([(BASE, 4 * MIB)]);
        // The first 1 MiB answered, then nothing.
        let mut asked = 0;
        let total = committed_private_with(&mut reservations, |at| {
            asked += 1;
            (at == BASE).then(|| region(at, MIB))
        });
        assert_eq!(total, None, "a partial total is not given");
        assert_eq!(asked, 2);
        assert!(reservations.contains_key(&BASE), "kept, to be walked again");
        // A region of no size is no answer either.
        let total = committed_private_with(&mut reservations, |at| Some(region(at, if at == BASE { MIB } else { 0 })));
        assert_eq!(total, None);
        // Every region answered: the whole.
        let total = committed_private_with(&mut reservations, |at| Some(region(at, MIB)));
        assert_eq!(total, Some(4 * MIB));
    }

    /// A reservation counts what is committed of it.
    #[test]
    fn title_memory_counts_committed_pages_of_its_reservations() {
        const SIZE: usize = 4 * MIB;
        // SAFETY: a fresh reservation of our own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let mut reservations = BTreeMap::from([(base, SIZE)]);
        assert_eq!(walk(&mut reservations), 0, "reserved only");
        // Two separate committed ranges: 64 KiB at the start, 1 MiB at 2 MiB.
        for (at, len) in [(base, 64 << 10), (base + 2 * MIB, MIB)] {
            // SAFETY: inside the reservation.
            assert!(!unsafe { VirtualAlloc(at as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        }
        assert_eq!(walk(&mut reservations), (64 << 10) + MIB);
        assert_eq!(reservations.len(), 1);
        // SAFETY: our reservation, released whole.
        assert_ne!(unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) }, 0);
    }

    /// A reservation whose base was reused by a smaller allocation, with
    /// another allocation right after it, is forgotten: the walk never
    /// counts memory of another allocation. (Told by a fake query, so no
    /// test depends on the system giving an address back.)
    #[test]
    fn title_memory_forgets_a_reservation_whose_base_is_reused_smaller() {
        use windows_sys::Win32::System::Memory::MEM_PRIVATE;
        const BASE: usize = 0x11_0000_0000;
        const SIZE: usize = 4 * MIB;
        const SMALL: usize = 64 << 10;
        let mut reservations = BTreeMap::from([(BASE, SIZE)]);
        // At the base, a committed 64 KiB allocation of its own base; after
        // it, another allocation's.
        let total = committed_private_with(&mut reservations, |at| {
            Some(MEMORY_BASIC_INFORMATION {
                BaseAddress: at as *mut c_void,
                AllocationBase: (if at < BASE + SMALL { BASE } else { BASE + SMALL }) as *mut c_void,
                RegionSize: SMALL,
                State: MEM_COMMIT,
                Type: MEM_PRIVATE,
                ..Default::default()
            })
        });
        assert_eq!(total, Some(0), "nothing of another allocation is counted");
        assert!(reservations.is_empty(), "the stale reservation is forgotten");
    }

    /// A reservation the title releases is counted until then and forgotten
    /// at the release, so a later allocation of exactly the same base and
    /// size (which the walk alone could not tell apart) is never counted.
    #[test]
    fn title_memory_forgets_a_reservation_at_its_release() {
        const SIZE: usize = 4 * MIB;
        // SAFETY: a fresh reservation of our own, committed in full.
        let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        record_reservation(base, SIZE);
        assert_eq!(walk(&mut BTreeMap::from([(base, SIZE)])), SIZE, "counted before the release");
        assert_ne!(title_virtual_free(base as *mut c_void, 0, MEM_RELEASE), 0);
        assert!(!reservations().contains_key(&base), "forgotten at the release");
    }

    /// A release forgets only the entry it found: one recorded at the same
    /// base by another thread between the release and the forgetting stays.
    /// A failed release forgets nothing.
    #[test]
    fn a_release_forgets_only_the_reservation_it_released() {
        const SIZE: usize = 4 * MIB;
        // Addresses no test allocates; `free` stands in for the host.
        let (raced, plain, failed) = (0x7d_0000_0000, 0x7d_1000_0000, 0x7d_2000_0000);
        record_reservation(raced, SIZE);
        let first = reservations()[&raced];
        assert!(release_reservation(raced, || {
            record_reservation(raced, SIZE);
            true
        }));
        let after = reservations().get(&raced).copied();
        assert!(after.is_some_and(|r| r != first), "the new reservation stays: {after:?}");
        record_reservation(plain, SIZE);
        assert!(release_reservation(plain, || true));
        assert!(!reservations().contains_key(&plain));
        record_reservation(failed, SIZE);
        assert!(!release_reservation(failed, || false));
        assert!(reservations().contains_key(&failed), "not released, not forgotten");
        reservations().retain(|&at, _| at != raced && at != failed);
    }

    /// `XMemVirtualAlloc` records a reservation of its own but not a
    /// placeholder for 64 KiB pages, and the 32-bit default allocator's
    /// block is a reservation forgotten at `XMemFreeDefault`.
    #[test]
    fn xmem_records_its_reservations_but_not_placeholders() {
        const SIZE: usize = 4 * MIB;
        let at = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | MEM_COMMIT, 0, PAGE_READWRITE) as usize;
        assert_ne!(at, 0);
        assert_eq!(reservations().get(&at).map(|r| r.size), Some(SIZE));
        assert_ne!(title_virtual_free(at as *mut c_void, 0, MEM_RELEASE), 0);
        assert!(!reservations().contains_key(&at));
        assert!(records(MEM_RESERVE) && records(MEM_RESERVE | MEM_COMMIT));
        assert!(!records(MEM_COMMIT) && !records(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER));
        let placeholder = XMemVirtualAlloc(std::ptr::null_mut(), SIZE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE) as usize;
        assert_ne!(placeholder, 0);
        assert!(!reservations().contains_key(&placeholder), "a placeholder is not recorded");
        let block = XMemAllocDefault(SIZE, ALLOC_32BIT);
        assert!(!block.is_null());
        assert!(reservations().contains_key(&(block as usize)), "a 32-bit block is a reservation");
        XMemFreeDefault(block, ALLOC_32BIT);
        assert!(!reservations().contains_key(&(block as usize)), "forgotten at its free");
    }

    /// A marker freed as if it were memory is left alone; a block of ours is still freed.
    #[test]
    fn xmem_free_leaves_an_address_that_is_no_block_alone() {
        const MARKER: usize = 0x000F_FFFF_DEAD_BEEF;
        assert!(!header_block(MARKER), "above the user addresses");
        assert!(!header_block(0x1234_5678_9ABF), "not aligned as a block is");
        // Reads no header: this faulted before.
        XMemFreeDefault(MARKER as *mut c_void, 0xa800_4000);
        XMemFreeDefault(0x1234_5678_9ABF_usize as *mut c_void, 0);
        for attributes in [0, 5 << ALIGNMENT_SHIFT, 12 << ALIGNMENT_SHIFT] {
            let block = XMemAllocDefault(100, attributes);
            assert!(!block.is_null() && header_block(block as usize), "{attributes:#x}");
            XMemFreeDefault(block, attributes);
        }
    }

    /// `LARP_TITLE_MEMORY` and what the title is told.
    #[test]
    fn the_title_is_told_its_own_memory_only_when_asked_and_known() {
        assert_eq!(title_mode(None), Some(false));
        assert_eq!(title_mode(Some("process")), Some(false));
        assert_eq!(title_mode(Some(" Title ")), Some(true));
        for unknown in ["1", "on", "titel"] {
            assert_eq!(title_mode(Some(unknown)), None, "{unknown}");
        }
        assert_eq!(told(Some(5), 9, true), 5);
        assert_eq!(told(Some(5), 9, false), 9);
        assert_eq!(told(None, 9, true), 9, "no figure yet: the process'");
    }

    /// The release hook serves the title's `VirtualFree` from kernel32,
    /// kernelbase and the memory API set, and is listed only when asked.
    #[test]
    fn the_release_hook_is_listed_only_with_title_memory() {
        let hook = release_module();
        assert_eq!(hook.dlls, ["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"]);
        assert_eq!(hook.exports[0].address, title_virtual_free as *const () as usize);
        let listed = |title| super::super::all_with(title).iter().any(|m| m.name == hook.name);
        assert!(listed(true) && !listed(false));
    }

    /// The walk of a copy forgets a reservation found released, but not a
    /// new one recorded at the same base meanwhile (another number).
    #[test]
    fn title_memory_walk_forgets_released_but_keeps_one_recorded_since() {
        use windows_sys::Win32::System::Memory::MEM_FREE;
        const SIZE: usize = 4 * MIB;
        // An address no test allocates; the walk is told it is free.
        let base = 0x7e_0000_0000;
        record_reservation(base, SIZE);
        let first = reservations()[&base];
        // The walk's copy, and its finding: released.
        let recorded = [(base, first)];
        let mut walked = BTreeMap::from([(base, SIZE)]);
        let free = |at: usize| {
            Some(MEMORY_BASIC_INFORMATION {
                BaseAddress: at as *mut c_void,
                RegionSize: SIZE,
                State: MEM_FREE,
                ..Default::default()
            })
        };
        assert_eq!(committed_private_with(&mut walked, free), Some(0));
        assert!(walked.is_empty(), "found released");
        // Meanwhile the title made it again.
        record_reservation(base, SIZE);
        let second = reservations()[&base];
        assert_ne!(first, second);
        forget_walked_out(&recorded, &walked);
        assert_eq!(reservations().get(&base), Some(&second), "the newer one stays");
        // Without one made since, the released one is forgotten.
        forget_walked_out(&[(base, second)], &walked);
        assert!(!reservations().contains_key(&base));
    }

    /// Physical pages count from their allocation to their release, a page
    /// at a time, and a page released twice counts once.
    #[test]
    fn title_memory_counts_physical_pages_while_they_are_held() {
        let before = PHYSICAL_BYTES.load(Ordering::Relaxed);
        let mut count = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(count, 3);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + 3 * PAGE);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before + PAGE);
        // The first again (already released) and the last: only the last counts.
        let again = [pages[0], pages[2]];
        assert_eq!(XMemFreePhysicalPages(2, again.as_ptr()), 1);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
        // A failed allocation counts nothing.
        let mut none = 0usize;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut none, pages.as_mut_ptr()), 0);
        assert_eq!(PHYSICAL_BYTES.load(Ordering::Relaxed), before);
    }

    /// `XMemAllocDefault` blocks count while they live.
    #[test]
    fn title_memory_counts_default_allocator_blocks() {
        let before = HEAP_BYTES.load(Ordering::Relaxed);
        let block = XMemAllocDefault(1000, 0);
        assert!(!block.is_null());
        assert!(HEAP_BYTES.load(Ordering::Relaxed) >= before + 1000);
        XMemFreeDefault(block, 0);
        assert_eq!(HEAP_BYTES.load(Ordering::Relaxed), before);
    }

    /// A reservation of `PAGES` placeholder pages cut at `cuts` (pages from
    /// its start), with the placeholders `known` (start and length in
    /// pages) believed, and a view mapped in place of the placeholder that
    /// starts at page `view`: its base and the beliefs.
    fn placeholders_cut(cuts: &[usize], known: &[(usize, usize)], view: Option<usize>) -> (usize, Physical) {
        // SAFETY: reserves a placeholder of our own.
        let base = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                PAGES * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        } as usize;
        assert_ne!(base, 0);
        let mut from = 0;
        for &cut in cuts {
            // SAFETY: splits `[from, cut)` out of the placeholder that is the reservation's rest.
            let split = unsafe {
                VirtualFree((base + from * PAGE) as *mut c_void, (cut - from) * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
            };
            assert_ne!(split, 0);
            if view == Some(from) {
                let len = (cut - from) * PAGE;
                // SAFETY: a section of our own, mapped in place of the
                // placeholder just split out; the view keeps the section.
                let mapped = unsafe {
                    let section =
                        CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE, 0, len as u32, std::ptr::null());
                    assert!(!section.is_null());
                    let mapped = MapViewOfFile3(
                        section,
                        GetCurrentProcess(),
                        (base + from * PAGE) as *const c_void,
                        0,
                        len,
                        MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    );
                    CloseHandle(section);
                    mapped
                };
                assert_eq!(mapped.Value as usize, base + from * PAGE);
            }
            from = cut;
        }
        let mut physical = Physical::default();
        for &(at, len) in known {
            physical.placeholders.0.insert(base + at * PAGE, len * PAGE);
        }
        (base, physical)
    }
    const PAGES: usize = 16;

    /// The placeholders (and a view in place of one) the system has over the
    /// reservation at `base` (start and length in pages), which are then
    /// released.
    fn placeholders_there(base: usize) -> Vec<(usize, usize)> {
        let (mut there, mut at) = (Vec::new(), base);
        while at < base + PAGES * PAGE {
            // SAFETY: a plain query of our own reservation.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            assert_ne!(got, 0);
            assert_eq!(info.AllocationBase as usize, at, "a placeholder starts where the one before ends");
            there.push(((at - base) / PAGE, info.RegionSize / PAGE));
            // SAFETY: releases a placeholder of our own, or takes our view away.
            let released = unsafe {
                if info.Type == windows_sys::Win32::System::Memory::MEM_MAPPED {
                    UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, 0)
                } else {
                    VirtualFree(at as *mut c_void, 0, MEM_RELEASE)
                }
            };
            assert_ne!(released, 0);
            at += info.RegionSize;
        }
        there
    }

    /// `join` leaves what it left when it split both ends out every time
    /// (`join_split` with nothing spared, which is the body it had): the same
    /// answer, the same placeholders in the system and the same beliefs,
    /// whether the ends are known, unknown or wrongly believed, and where
    /// the range cannot be joined (it lies over a mapped view).
    #[test]
    fn a_join_that_spares_known_ends_leaves_what_both_splits_left() {
        type Case = (&'static str, &'static [usize], &'static [(usize, usize)], (usize, usize), Option<usize>);
        let cases: [Case; 10] = [
            ("a page joins the view lifted before it", &[2, 6], &[(2, 4)], (2, 5), None),
            ("a page joins the view lifted after it", &[7, 11], &[(7, 4)], (6, 5), None),
            ("a page between two views lifted", &[2, 6, 7, 10], &[(2, 4), (7, 3)], (2, 8), None),
            ("nothing known", &[], &[], (3, 5), None),
            ("pages taken away one by one", &[4, 5, 6, 7, 8], &[(4, 1), (5, 1), (6, 1), (7, 1)], (4, 4), None),
            ("a start wrongly believed", &[], &[(3, 2)], (3, 5), None),
            ("an end wrongly believed", &[2], &[(2, 6)], (2, 5), None),
            ("both ends wrongly believed", &[], &[(3, 2), (6, 2)], (3, 5), None),
            ("a view after the view lifted", &[2, 6, 8], &[(2, 4)], (2, 5), Some(6)),
            ("a view in a range with nothing known", &[4, 6], &[], (3, 5), Some(4)),
        ];
        for (what, cuts, known, (at, len), view) in cases {
            let after = |spare: bool| {
                let (base, mut physical) = placeholders_cut(cuts, known, view);
                let joined = if spare {
                    join(&mut physical, base + at * PAGE, len * PAGE)
                } else {
                    join_split(&mut physical, base + at * PAGE, len * PAGE, [false; 2])
                };
                let believed: Vec<(usize, usize)> =
                    physical.placeholders.0.iter().map(|(&start, &len)| ((start - base) / PAGE, len / PAGE)).collect();
                (joined, placeholders_there(base), believed)
            };
            let (spared, both) = (after(true), after(false));
            assert_eq!(spared, both, "{what}");
            assert_eq!(spared.0, view.is_none(), "{what}");
            // Joined: one placeholder of exactly the range, and known to be.
            assert_eq!(spared.1.contains(&(at, len)), spared.0, "{what}: the system's, {:?}", spared.1);
            assert_eq!(spared.2.contains(&(at, len)), spared.0, "{what}: believed, {:?}", spared.2);
        }
    }

    /// What `Placeholders::starts` and `ends` say of the placeholders known.
    #[test]
    fn placeholders_known_to_start_and_end() {
        let mut known = Placeholders::default();
        known.one(4 * PAGE, 2 * PAGE);
        assert!(known.starts(4 * PAGE) && known.ends(6 * PAGE));
        assert!(!known.starts(5 * PAGE) && !known.starts(6 * PAGE));
        assert!(!known.ends(4 * PAGE) && !known.ends(5 * PAGE) && !known.ends(7 * PAGE));
        known.one(6 * PAGE, PAGE);
        assert!(known.starts(6 * PAGE) && known.ends(6 * PAGE) && known.ends(7 * PAGE));
    }
}
