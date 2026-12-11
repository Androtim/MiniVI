//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `LARP_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`plan_masks`]: Intel P-cores, asymmetric X3D V-Cache
//!   CCD, or CCD0 on symmetric 16-core dual-CCD CPUs with ≥ 14 fast logical
//!   threads), with the layer's threads that do a frame's work beside them,
//!   and the title's masks are not passed on: the host's scheduler spreads
//!   those threads over those cores. When at least 4 overflow logical threads
//!   remain (Intel E-cores or secondary Ryzen CCD1) and `LARP_CORES_BG` is not
//!   disabled (`0`/`off`/`false`/`no`), heavy in-play background workers
//!   (in-play pipeline compilers, blob writers, DirectStorage decompression,
//!   stale cache pruning) offload onto those overflow cores ([`background_thread`]).
//!   Menu/preload burst workers and host libraries' threads remain unbound.
//!   The process itself is not bound: a thread's mask must lie inside its
//!   process's. A new thread starts with its process's mask, not its creator's
//!   (on Windows; Wine's server does the same), so each thread is bound by
//!   itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`larp_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike to the process binds nothing.
//! - `ccd0`: like `fast`, but also pins symmetric multi-CCD hosts whose
//!   single L3 domain has fewer than 14 fast logical threads (e.g. 12-core
//!   dual-CCD 6c/12t per CCD) to the single best L3 domain.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// Minimum overflow logical processors required before offloading heavy
/// background runtime workers (pipeline compilers, blob writers, DirectStorage
/// decompression, cache pruning) away from the title's fast cores.
const MIN_BACKGROUND_THREADS: u32 = 4;

/// Planned processor affinity masks for the current process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PlacementPlan {
    /// Mask for title threads and GPU frame threads (`None` = leave unbound).
    title: Option<u64>,
    /// Overflow mask (Intel E-cores or secondary Ryzen CCD) for heavy
    /// background runtime workers (`None` = leave unbound).
    background: Option<u64>,
}

/// Pure topology planner: given `(efficiency_class, core_mask)` pairs, L3
/// `(cache_size_bytes, cache_mask)` domains, the process's `allowed` mask, the
/// active `mode`, and whether background worker offload (`offload_bg`) is
/// enabled, returns the title/frame affinity mask and optional overflow
/// background mask.
fn plan_masks(
    cores: &[(u8, u64)],
    caches: &[(u64, u64)],
    allowed: u64,
    mode: Mode,
    offload_bg: bool,
) -> PlacementPlan {
    if !matches!(mode, Mode::Fast | Mode::Ccd0) || allowed == 0 || cores.is_empty() {
        return PlacementPlan::default();
    }
    let Some(fastest) = cores.iter().map(|core| core.0).max() else {
        return PlacementPlan::default();
    };
    let fast = cores
        .iter()
        .filter(|core| core.0 == fastest)
        .fold(0u64, |all, core| all | core.1);
    if fast == 0 {
        return PlacementPlan::default();
    }

    // Distinct L3 domains that cover at least one fastest-class logical processor.
    let mut fast_caches: Vec<(u64, u64)> = Vec::new();
    for &(size, mask) in caches {
        let overlap = mask & fast;
        if overlap != 0 {
            if let Some(existing) = fast_caches.iter_mut().find(|(_, existing)| *existing == overlap) {
                existing.0 = existing.0.max(size);
            } else {
                fast_caches.push((size, overlap));
            }
        }
    }

    let candidate = if fast_caches.is_empty() {
        fast
    } else {
        let largest = fast_caches.iter().map(|c| c.0).max().unwrap_or(0);
        let top_domains: Vec<u64> = fast_caches
            .iter()
            .filter(|c| c.0 == largest)
            .map(|c| c.1)
            .collect();
        if top_domains.len() == 1 {
            // Single largest L3 domain (single-CCD, asymmetric X3D V-Cache CCD,
            // or Intel hybrid P-cores sharing one L3).
            top_domains[0]
        } else {
            // Symmetric multi-CCD host (e.g. 5900X/5950X/7900X/7950X/9900X/9950X):
            // prefer the single L3 domain with the most allowed logical threads
            // (tie-breaking to lowest logical index = CCD0).
            let best_domain = top_domains
                .iter()
                .copied()
                .filter(|&m| (m & allowed) != 0)
                .max_by(|&a, &b| {
                    let ca = (a & allowed).count_ones();
                    let cb = (b & allowed).count_ones();
                    ca.cmp(&cb)
                        .then_with(|| (b & allowed).trailing_zeros().cmp(&(a & allowed).trailing_zeros()))
                });
            match best_domain {
                Some(domain)
                    if mode == Mode::Ccd0
                        || (domain & allowed).count_ones() >= CONSOLE_PROCESSORS as u32 =>
                {
                    domain
                }
                _ => top_domains.iter().fold(0u64, |all, &m| all | m),
            }
        }
    };

    let wanted = candidate & allowed;
    if wanted == 0 || wanted == allowed {
        return PlacementPlan::default();
    }
    let overflow = allowed & !wanted;
    let background = (offload_bg && overflow.count_ones() >= MIN_BACKGROUND_THREADS).then_some(overflow);
    PlacementPlan {
        title: Some(wanted),
        background,
    }
}

/// The host's level-3 cache domains in processor group 0: `(size_bytes, mask)`.
fn l3_caches() -> Vec<(u64, u64)> {
    /// A cache's entry: its level at 8, its size at 12, its processors'
    /// mask at 40 and their group at 48.
    const ENTRY: usize = 56;
    described(CACHE)
        .unwrap_or_default()
        .iter()
        .filter(|entry| entry.len() >= ENTRY && entry[8] == 3 && word(entry, 48, 2) == 0)
        .map(|entry| (word(entry, 12, 4), word(entry, 40, 8)))
        .collect()
}

/// What `LARP_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Fast,
    Ccd0,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_CORES").ok();
        let mode = match raw.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("ccd0") => Mode::Ccd0,
            Some("title") => Mode::Title,
            Some("free") => Mode::Free,
            Some("fast") | None => Mode::Fast,
            Some(_) => {
                let other = raw.as_deref().map(str::trim).unwrap_or("");
                tracing::warn!(
                    "thread placement: LARP_CORES={other} is none of fast, ccd0, title and free; fast is used"
                );
                Mode::Fast
            }
        };
        if mode == Mode::Free {
            tracing::info!("thread placement: LARP_CORES=free; nothing is bound");
        }
        mode
    })
}

/// Whether heavy background runtime workers offload onto overflow cores
/// (Intel E-cores / secondary Ryzen CCD) when available (`LARP_CORES_BG`,
/// default on unless `0`/`off`/`false`/`no`).
fn offload_background_wanted() -> bool {
    std::env::var("LARP_CORES_BG").map_or(true, |v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Reads the mode and, in [`Mode::Fast`] / [`Mode::Ccd0`], which processors
/// title/frame and background threads are bound to, and registers the GPU
/// layer callbacks. Called once, before any title code runs.
pub fn start() {
    let plan = placement_plan();
    if plan.title.is_some() {
        larp_gpu::on_frame_thread(frame_thread);
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(report);
    }
    if plan.background.is_some() {
        larp_gpu::on_background_thread(background_thread);
    }
}

fn placement_plan() -> PlacementPlan {
    static PLAN: OnceLock<PlacementPlan> = OnceLock::new();
    *PLAN.get_or_init(|| {
        let m = mode();
        if matches!(m, Mode::Fast | Mode::Ccd0) {
            chosen(m)
        } else {
            PlacementPlan::default()
        }
    })
}

/// The processors the title's threads and the layer's frame threads are
/// bound to: in [`Mode::Fast`] / [`Mode::Ccd0`] the host's better cores
/// within the process's processors, where they are fewer than those;
/// otherwise none, and nothing is bound.
fn bound_to() -> Option<usize> {
    placement_plan().title.map(|m| m as usize)
}

/// The overflow processors (E-cores / secondary CCD) that heavy background
/// runtime workers are bound to, if available and enabled (`LARP_CORES_BG`).
fn background_bound_to() -> Option<usize> {
    placement_plan().background.map(|m| m as usize)
}

fn chosen(m: Mode) -> PlacementPlan {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return PlacementPlan::default();
    }
    let Ok(cores) = classed_cores() else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return PlacementPlan::default();
    };
    let caches = l3_caches();
    let plan = plan_masks(&cores, &caches, allowed as u64, m, offload_background_wanted());
    let Some(wanted) = plan.title else {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
        return PlacementPlan::default();
    };
    match plan.background {
        Some(bg) => tracing::info!(
            bound = listed(wanted),
            background = listed(bg),
            free = listed(allowed as u64),
            "thread placement: title & GPU frame threads bound to fast/single-CCD cores; \
             background workers (in-play pipeline compiles, blob writers, DirectStorage decompression, \
             cache pruning) offloaded to overflow cores (LARP_CORES_BG=0 disables offload)"
        ),
        None => tracing::info!(
            bound = listed(wanted),
            free = listed(allowed as u64),
            "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
             as each starts; every other thread runs on all of the process's processors"
        ),
    }
    plan
}

/// Whose a bound thread is.
#[derive(Clone, Copy)]
enum Side {
    Title = 0,
    Layer = 1,
    Background = 2,
}

/// Threads bound so far: title, layer frame, background workers; and binds refused.
static BOUND_THREADS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Binds `thread` to `mask`, if any.
fn bind_mask(thread: *mut c_void, mask: Option<usize>, side: Side) {
    let Some(mask) = mask else { return };
    let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
    if set(thread, mask) == 0 {
        if BOUND_THREADS[3].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                error = %std::io::Error::last_os_error(),
                "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
            );
        }
        return;
    }
    BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
}

/// Binds `thread` to [`bound_to`]'s processors, if any.
fn bind(thread: *mut c_void, side: Side) {
    bind_mask(thread, bound_to(), side);
}

/// Binds the calling heavy background worker thread (in-play pipeline compiler,
/// blob writer, cache pruner, DirectStorage decompression worker) onto the
/// overflow cores (Intel E-cores or secondary Ryzen CCD), when present.
pub fn background_thread() {
    bind_mask(current_thread(), background_bound_to(), Side::Background);
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text), and gives it the console's floating
/// point mode ([`console_float_mode`]). Called first by such a thread.
pub fn title_thread() {
    console_float_mode();
    bind(current_thread(), Side::Title);
}

/// MXCSR's flush-to-zero (results) and denormals-are-zero (inputs) bits.
const FTZ_DAZ: u32 = 0x8000 | 0x0040;

/// Whether title threads get [`FTZ_DAZ`]: on unless `LARP_DENORMALS=keep`.
fn flush_denormals() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let keep = std::env::var("LARP_DENORMALS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("keep"));
        tracing::info!(
            flush = !keep,
            "title threads: denormal floats flushed to zero as on the console (LARP_DENORMALS=keep turns it off)"
        );
        !keep
    })
}

/// Sets flush-to-zero and denormals-are-zero on the calling thread, as the
/// console runs title code. Avoids 10-100x x86 denormal microcode assists
/// in audio filters/reverb tails, physics, and animation.
pub fn console_float_mode() {
    if !flush_denormals() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut csr = 0u32;
        // SAFETY: reads and writes this thread's SSE control word; only FTZ/DAZ bits change.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack));
            csr |= FTZ_DAZ;
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack));
        }
    }
}

/// Sets flush-to-zero and denormals-are-zero on a suspended thread's
/// floating-point context (`SetThreadContext`) before it resumes, keeping
/// the original Win32 start routine intact.
#[cfg(target_arch = "x86_64")]
fn set_thread_float_mode(thread: *mut c_void) {
    use windows_sys::Win32::System::Diagnostics::Debug::{
        CONTEXT, CONTEXT_FLOATING_POINT_AMD64, GetThreadContext, SetThreadContext,
    };

    #[repr(C, align(16))]
    struct AlignedContext(CONTEXT);

    // SAFETY: `CONTEXT` is plain data; 16-byte alignment is required by `GetThreadContext`.
    let mut ctx = AlignedContext(unsafe { std::mem::zeroed() });
    ctx.0.ContextFlags = CONTEXT_FLOATING_POINT_AMD64;
    // SAFETY: `thread` is a suspended thread handle and `ctx` is 16-byte aligned.
    if unsafe { GetThreadContext(thread, &raw mut ctx.0) } == 0 {
        tracing::debug!(
            error = %std::io::Error::last_os_error(),
            "thread float mode: GetThreadContext failed"
        );
        return;
    }
    ctx.0.MxCsr |= FTZ_DAZ;
    // SAFETY: `FltSave` is the active union member when `CONTEXT_FLOATING_POINT_AMD64` is set.
    unsafe { ctx.0.Anonymous.FltSave.MxCsr |= FTZ_DAZ };
    // SAFETY: `ctx` came from `GetThreadContext` and remains 16-byte aligned.
    if unsafe { SetThreadContext(thread, &raw const ctx.0) } == 0 {
        tracing::debug!(
            error = %std::io::Error::last_os_error(),
            "thread float mode: SetThreadContext failed"
        );
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn set_thread_float_mode(_thread: *mut c_void) {}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`larp_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 4]> = Mutex::new([0; 4]);
    let now: [u64; 4] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: bound so far: {} title threads, {} frame threads, {} background workers; {} binds refused",
        now[0],
        now[1],
        now[2],
        now[3]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    let need_bind = bound_to().is_some();
    let need_float = !start.is_null() && flush_denormals();
    if !need_bind && !need_float {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    if need_bind {
        bind(thread, Side::Title);
    }
    if need_float {
        set_thread_float_mode(thread);
    }
    if flags & CREATE_SUSPENDED == 0 {
        host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread);
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![hle_export!(SetThreadGroupAffinity), hle_export!(SetThreadAffinityMask), hle_export!(CreateThread)],
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod ftz_daz_tests {
    use super::*;

    fn mxcsr() -> u32 {
        let mut csr = 0u32;
        // SAFETY: reads this thread's SSE control word.
        unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack)) };
        csr
    }

    extern "system" fn report(out: *mut c_void) -> u32 {
        let tiny = std::hint::black_box(f32::from_bits(1));
        // SAFETY: the test passes a `[u32; 2]` that outlives the thread.
        unsafe { out.cast::<[u32; 2]>().write([mxcsr(), (tiny * std::hint::black_box(1.0f32)).to_bits()]) };
        7
    }

    #[test]
    fn title_threads_flush_denormals_without_wrapping_start() {
        const THREAD_QUERY_SET_WIN32_START_ADDRESS: u32 = 9;
        let query = host!(
            "ntdll.dll",
            "NtQueryInformationThread": extern "system" fn(*mut c_void, u32, *mut usize, u32, *mut u32) -> i32
        );
        let wait = host!("kernel32.dll", "WaitForSingleObject": extern "system" fn(*mut c_void, u32) -> u32);
        let resume = host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32);
        let code = host!("kernel32.dll", "GetExitCodeThread": extern "system" fn(*mut c_void, *mut u32) -> i32);
        let close = host!("kernel32.dll", "CloseHandle": extern "system" fn(*mut c_void) -> i32);

        let mut seen = [0u32; 2];
        let thread = CreateThread(
            std::ptr::null(),
            0,
            report as *const c_void,
            (&raw mut seen).cast(),
            CREATE_SUSPENDED,
            std::ptr::null_mut(),
        );
        assert!(!thread.is_null());

        let mut win32_start = 0usize;
        let status = query(
            thread,
            THREAD_QUERY_SET_WIN32_START_ADDRESS,
            &raw mut win32_start,
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        );
        assert_eq!(status, 0);
        assert_eq!(win32_start, report as *const () as usize);

        assert_ne!(resume(thread), u32::MAX);
        assert_eq!(wait(thread, 10_000), 0);
        let mut exit = 0;
        assert!(code(thread, &mut exit) != 0);
        assert_eq!(exit, 7);
        if flush_denormals() {
            assert_eq!(seen[0] & FTZ_DAZ, FTZ_DAZ, "mxcsr {:#x}", seen[0]);
            assert_eq!(seen[1], 0, "denormal was not flushed");
        }
        close(thread);
    }

    #[test]
    fn topology_plan_handles_single_ccd_dual_ccd_x3d_and_intel_hybrid() {
        const MB32: u64 = 32 << 20;
        const MB96: u64 = 96 << 20;

        // 1. Single-CCD 8c/16t (e.g. 5800X3D / 7800X3D / 9800X3D): no-op.
        let single_cores: Vec<(u8, u64)> = (0..8).map(|i| (0, 0b11u64 << (i * 2))).collect();
        let single_caches = [(MB96, 0xFFFFu64)];
        assert_eq!(
            plan_masks(&single_cores, &single_caches, 0xFFFF, Mode::Fast, true),
            PlacementPlan::default()
        );

        // 2. Asymmetric dual-CCD 16c/32t (7950X3D / 9950X3D): V-Cache CCD0 + CCD1 background offload.
        let dual16_cores: Vec<(u8, u64)> = (0..16).map(|i| (0, 0b11u64 << (i * 2))).collect();
        let x3d_caches = [(MB96, 0x0000_FFFFu64), (MB32, 0xFFFF_0000u64)];
        assert_eq!(
            plan_masks(&dual16_cores, &x3d_caches, 0xFFFF_FFFF, Mode::Fast, true),
            PlacementPlan {
                title: Some(0x0000_FFFF),
                background: Some(0xFFFF_0000),
            }
        );

        // 3. Symmetric dual-CCD 16c/32t (5950X / 7950X / 9950X): CCD0 (16t >= 14) + CCD1 offload.
        let sym16_caches = [(MB32, 0x0000_FFFFu64), (MB32, 0xFFFF_0000u64)];
        assert_eq!(
            plan_masks(&dual16_cores, &sym16_caches, 0xFFFF_FFFF, Mode::Fast, true),
            PlacementPlan {
                title: Some(0x0000_FFFF),
                background: Some(0xFFFF_0000),
            }
        );
        // With LARP_CORES_BG=0: title still pinned to CCD0, background left unbound.
        assert_eq!(
            plan_masks(&dual16_cores, &sym16_caches, 0xFFFF_FFFF, Mode::Fast, false),
            PlacementPlan {
                title: Some(0x0000_FFFF),
                background: None,
            }
        );

        // 4. Symmetric dual-CCD 12c/24t (5900X / 7900X / 9900X):
        // `fast` keeps unbound (CCD0 is 12t < 14), `ccd0` forces CCD0 + CCD1 offload.
        let dual12_cores: Vec<(u8, u64)> = (0..12).map(|i| (0, 0b11u64 << (i * 2))).collect();
        let sym12_caches = [(MB32, 0x0000_0FFFu64), (MB32, 0x00FF_F000u64)];
        assert_eq!(
            plan_masks(&dual12_cores, &sym12_caches, 0x00FF_FFFF, Mode::Fast, true),
            PlacementPlan::default()
        );
        assert_eq!(
            plan_masks(&dual12_cores, &sym12_caches, 0x00FF_FFFF, Mode::Ccd0, true),
            PlacementPlan {
                title: Some(0x0000_0FFF),
                background: Some(0x00FF_F000),
            }
        );

        // 5. Intel hybrid 8P(16t) + 16E(16t) (14900K): P-cores for title/frame, 16 E-cores for background.
        let mut intel_cores: Vec<(u8, u64)> = (0..8).map(|i| (1, 0b11u64 << (i * 2))).collect();
        intel_cores.extend((16..32).map(|t| (0, 1u64 << t)));
        let intel_caches = [(36 << 20, 0xFFFF_FFFFu64)];
        assert_eq!(
            plan_masks(&intel_cores, &intel_caches, 0xFFFF_FFFF, Mode::Fast, true),
            PlacementPlan {
                title: Some(0x0000_FFFF),
                background: Some(0xFFFF_0000),
            }
        );

        // 6. Small Intel hybrid 6P(12t) + 2E(2t): P-cores bound, but 2E < MIN_BACKGROUND_THREADS so no bg offload.
        let mut small_hybrid: Vec<(u8, u64)> = (0..6).map(|i| (1, 0b11u64 << (i * 2))).collect();
        small_hybrid.extend((12..14).map(|t| (0, 1u64 << t)));
        assert_eq!(
            plan_masks(&small_hybrid, &[(24 << 20, 0x3FFF)], 0x3FFF, Mode::Fast, true),
            PlacementPlan {
                title: Some(0x0FFF),
                background: None,
            }
        );

        // 7. Process Lasso / user pre-pinned allowed masks:
        //    - Asymmetric X3D pre-pinned strictly to CCD1 -> wanted == 0 -> unbound.
        assert_eq!(
            plan_masks(&dual16_cores, &x3d_caches, 0xFFFF_0000, Mode::Fast, true),
            PlacementPlan::default()
        );
        //    - Symmetric dual-CCD pre-pinned strictly to CCD1 -> wanted == allowed -> unbound.
        assert_eq!(
            plan_masks(&dual16_cores, &sym16_caches, 0xFFFF_0000, Mode::Fast, true),
            PlacementPlan::default()
        );

        // 8. Zen 2 multi-CCX (8c/16t split into two 4c/8t CCXs): 8t < 14 -> unbound in Mode::Fast.
        let zen2_caches = [(16 << 20, 0x00FFu64), (16 << 20, 0xFF00u64)];
        assert_eq!(
            plan_masks(&single_cores, &zen2_caches, 0xFFFF, Mode::Fast, true),
            PlacementPlan::default()
        );

        // 9. Duplicate L3 entries with larger later size still pick the larger V-Cache CCD.
        let dup_caches = [
            (MB32, 0x0000_FFFFu64),
            (MB96, 0x0000_FFFFu64),
            (MB32, 0xFFFF_0000u64),
        ];
        assert_eq!(
            plan_masks(&dual16_cores, &dup_caches, 0xFFFF_FFFF, Mode::Fast, true),
            PlacementPlan {
                title: Some(0x0000_FFFF),
                background: Some(0xFFFF_0000),
            }
        );

        // 10. Mode::Title and Mode::Free leave plan_masks unbound.
        assert_eq!(
            plan_masks(&dual16_cores, &x3d_caches, 0xFFFF_FFFF, Mode::Title, true),
            PlacementPlan::default()
        );
        assert_eq!(
            plan_masks(&dual16_cores, &x3d_caches, 0xFFFF_FFFF, Mode::Free, true),
            PlacementPlan::default()
        );
    }
}
