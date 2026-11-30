//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! Each submission's bytes are copied out of CPU-side mirrors into dedicated
//! upload memory when dirty ranges are taken, so subsequent submissions'
//! refreshes never overwrite data an earlier submission's shaders still read.
//! Short word-aligned runs up to 256 bytes are packed as `(offset, value)`
//! pairs and scattered in one compute dispatch per copy; longer runs go as
//! direct copy commands.
//!
//! Upload buffers up to `256 MiB` are recycled via size-bucketed spares and
//! trimmed under memory pressure down to what recent submissions actually used,
//! dropping unneeded buffers asynchronously on a dedicated background thread.
//! Buffers past `256 MiB` (such as transient world-load bursts) are allocated at
//! exact 64 KiB steps and freed immediately after their submission finishes.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64};

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// `VICTORY_SEND_PASS_ASIDE=1` or `VICTORY_SEND_PASS_AWAY=1`: builds the scatter
/// compute pipeline asynchronously on a background thread so submissions never
/// stall waiting on initial shader compilation.
fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    static ASIDE: OnceLock<bool> = OnceLock::new();
    if *ASIDE.get_or_init(|| {
        ["VICTORY_SEND_PASS_AWAY", "VICTORY_SEND_PASS_ASIDE"]
            .iter()
            .any(|name| std::env::var_os(name).is_some_and(|v| v == "1"))
    }) {
        static ASKED: std::sync::Once = std::sync::Once::new();
        ASKED.call_once(|| {
            let spawned = std::thread::Builder::new().name("victory-send-pass".into()).spawn(|| {
                let began = std::time::Instant::now();
                PASS.get_or_init(|| super::host().and_then(make_pass));
                tracing::info!(ms = began.elapsed().as_millis() as u64, "the send pass is made aside");
            });
            if spawned.is_err() {
                let _ = PASS.set(None);
            }
        });
        return PASS.get()?.as_ref();
    }
    PASS.get_or_init(|| make_pass(host)).as_ref()
}

fn make_pass(host: &Host) -> Option<Pass> {
    let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
    // SAFETY: the code lives through the calls; the root signature is
    // inside it.
    unsafe {
        let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
        let pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .ok()?;
        name(&pso, || "victory: changed words sent to the card".into());
        Some(Pass { root, pso })
    }
}

/// Minimum send buffer allocation (`8 MiB`).
const LEAST: u64 = 8 << 20;
/// Linear step size above `64 MiB` up to `BIG`.
const STEP: u64 = 64 << 20;
/// Largest send buffer retained in `SPARE` (`256 MiB`); larger transient buffers
/// are sized in `64 KiB` multiples and freed asynchronously once complete.
const BIG: u64 = 256 << 20;
/// Size classes by powers of two from `LEAST` (`8 MiB`) up to `2+ GiB`.
const CLASSES: usize = 10;
/// Minimum hot spare floor retained during normal memory pressure (`16 MiB`).
const HOT_FLOOR: u64 = 16 << 20;
/// Free RAM threshold (`8 GiB`) where full extra spares up to `kept()` stay.
const ROOMY: u64 = 8 << 30;

#[inline]
fn class(size: u64) -> usize {
    ((size.max(LEAST).ilog2() - LEAST.ilog2()) as usize).min(CLASSES - 1)
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// Bytes requested at the standardized `made_for` size while lent to a
    /// submission (decremented in `give_back` or `Drop`).
    lent: Option<u64>,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

impl Drop for Memory {
    fn drop(&mut self) {
        if let Some(need) = self.lent.take() {
            IN_USE.back(self.size, need);
        }
    }
}

/// Tracks active and peak send buffer counts per class and working-set bytes
/// between periodic sweeps.
struct InUse {
    now: [AtomicU32; CLASSES],
    most: [AtomicU32; CLASSES],
    need_now: AtomicU64,
    need_most: AtomicU64,
}

impl InUse {
    const fn new() -> Self {
        Self {
            now: [const { AtomicU32::new(0) }; CLASSES],
            most: [const { AtomicU32::new(0) }; CLASSES],
            need_now: AtomicU64::new(0),
            need_most: AtomicU64::new(0),
        }
    }

    fn lend(&self, size: u64, need: u64) {
        let idx = class(size);
        let cur = self.now[idx].fetch_add(1, Ordering::Relaxed) + 1;
        self.most[idx].fetch_max(cur, Ordering::Relaxed);
        let bytes = self.need_now.fetch_add(need, Ordering::Relaxed) + need;
        self.need_most.fetch_max(bytes, Ordering::Relaxed);
    }

    fn back(&self, size: u64, need: u64) {
        let _ = self.now[class(size)].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
        let _ = self.need_now.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(need)));
    }

    fn roll(&self) -> Sweep {
        let out = self.need_now.load(Ordering::Relaxed);
        Sweep {
            most: std::array::from_fn(|i| self.most[i].swap(self.now[i].load(Ordering::Relaxed), Ordering::Relaxed)),
            need: self.need_most.swap(out, Ordering::Relaxed),
            out,
        }
    }
}

static IN_USE: InUse = InUse::new();

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sweep {
    most: [u32; CLASSES],
    need: u64,
    out: u64,
}

/// Recent sweep demand history used to prevent buffer thrashing under pressure.
static SEEN: Mutex<VecDeque<Sweep>> = Mutex::new(VecDeque::new());

fn keep_sweeps() -> usize {
    static SWEEPS: OnceLock<usize> = OnceLock::new();
    *SWEEPS.get_or_init(|| {
        std::env::var("VICTORY_SEND_KEEP_SECONDS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(10)
            .min(600)
    })
}

/// Since the last sweep: buffers created (`[0]`), bytes created (`[1]`),
/// buffers retired (`[2]`), and bytes retired (`[3]`).
static CHURN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

fn remember(seen: &mut VecDeque<Sweep>, sweep: Sweep, sweeps: usize) {
    if sweeps == 0 {
        seen.clear();
        return;
    }
    seen.push_back(sweep);
    while seen.len() > sweeps {
        seen.pop_front();
    }
}

fn wanted(seen: &VecDeque<Sweep>) -> [u32; CLASSES] {
    seen.iter()
        .fold([0; CLASSES], |most, sweep| std::array::from_fn(|i| most[i].max(sweep.most[i])))
}

fn room(cap: u64, free: u64) -> u64 {
    ((u128::from(cap) * u128::from(free.min(ROOMY))) / u128::from(ROOMY)) as u64
}

/// Maximum upload spares retained between sweeps (`VICTORY_SEND_SPARE_MB` overrides).
fn kept() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        if let Some(mb) = std::env::var("VICTORY_SEND_SPARE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            return mb << 20;
        }
        match (
            on_card(),
            crate::residency::small_host_ram(),
            crate::residency::limited_host_ram(),
        ) {
            (true, true, _) => 64 << 20,
            (true, false, _) => 256 << 20,
            (false, true, _) => 128 << 20,
            (false, false, true) => 256 << 20,
            (false, false, false) => 768 << 20,
        }
    })
}

/// Records the past second's upload working-set demand and logs churn when active.
pub(super) fn tick() {
    let sweep = IN_USE.roll();
    remember(&mut SEEN.lock().unwrap_or_else(|e| e.into_inner()), sweep, keep_sweeps());
    let [made, made_bytes, gone, gone_bytes] = std::array::from_fn(|i| CHURN[i].swap(0, Ordering::Relaxed));
    if made + gone > 0 {
        let spare: u64 = SPARE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|m| m.size).sum();
        tracing::info!(
            made,
            made_mib = made_bytes >> 20,
            let_go = gone,
            let_go_mib = gone_bytes >> 20,
            spare_mib = spare >> 20,
            needed_at_once_mib = sweep.need >> 20,
            "submission send memory since the last sweep (VICTORY_SEND_OWN)"
        );
    }
}

#[derive(Debug, PartialEq)]
struct Line {
    wanted: [u32; CLASSES],
    need: u64,
    floor: u64,
    room: u64,
}

fn trim_line(critical: bool, seen: &VecDeque<Sweep>, free: u64, cap: u64) -> Line {
    if critical {
        return Line { wanted: [0; CLASSES], need: 0, floor: 0, room: 0 };
    }
    let Some(last) = seen.back() else {
        return Line { wanted: [0; CLASSES], need: 0, floor: HOT_FLOOR, room: 0 };
    };
    let busiest = seen.iter().map(|sweep| sweep.need).max().unwrap_or(0);
    Line {
        wanted: wanted(seen),
        need: busiest.saturating_sub(last.out),
        floor: HOT_FLOOR,
        room: room(cap, free),
    }
}

fn staying(sizes: &[u64], line: &Line) -> Vec<bool> {
    let mut stay = vec![false; sizes.len()];
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| (class(sizes[i]), std::cmp::Reverse(sizes[i])));
    let mut left = line.wanted;
    let mut held = 0u64;
    for &i in &order {
        let c = class(sizes[i]);
        if left[c] > 0 {
            left[c] -= 1;
            stay[i] = true;
            held += sizes[i];
        }
    }
    order.sort_by_key(|&i| sizes[i]);
    for &i in &order {
        if !stay[i] && (held < line.need || held + sizes[i] <= line.floor) {
            stay[i] = true;
            held += sizes[i];
        }
    }
    let mut beyond = 0u64;
    for &i in &order {
        if !stay[i] && beyond + sizes[i] <= line.room {
            stay[i] = true;
            beyond += sizes[i];
        }
    }
    stay
}

/// Drops unneeded upload buffers on a dedicated background thread so unmapping
/// never stalls the submission thread.
fn let_go(going: Vec<Memory>) {
    if going.is_empty() {
        return;
    }
    CHURN[2].fetch_add(going.len() as u64, Ordering::Relaxed);
    CHURN[3].fetch_add(going.iter().map(|m| m.size).sum(), Ordering::Relaxed);
    static FREE: OnceLock<Option<std::sync::mpsc::Sender<Vec<Memory>>>> = OnceLock::new();
    let free = FREE.get_or_init(|| {
        let (send, gone) = std::sync::mpsc::channel::<Vec<Memory>>();
        std::thread::Builder::new()
            .name("victory-send-free".into())
            .spawn(move || {
                for batch in gone {
                    drop(batch);
                }
            })
            .ok()
            .map(|_| send)
    });
    match free {
        Some(send) => {
            if let Err(back) = send.send(going) {
                drop(back.0);
            }
        }
        None => drop(going),
    }
}

/// Under host memory pressure, trims idle send buffers down to the recent
/// working set (or drops all spares when commit headroom is critical).
pub(super) fn trim() {
    let critical = crate::residency::critical_commit();
    let free = if critical { 0 } else { crate::residency::physical_free() };
    let line = trim_line(critical, &SEEN.lock().unwrap_or_else(|e| e.into_inner()), free, kept());
    let going: Vec<Memory> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let sizes: Vec<u64> = spare.iter().map(|m| m.size).collect();
        let (stay, going): (Vec<_>, Vec<_>) = std::mem::take(&mut *spare)
            .into_iter()
            .zip(staying(&sizes, &line))
            .partition(|(_, stays)| *stays);
        *spare = stay.into_iter().map(|(m, _)| m).collect();
        going.into_iter().map(|(m, _)| m).collect()
    };
    let_go(going);
    if critical {
        SPARE_PLANS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`).
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn fit(sizes: impl Iterator<Item = u64>, size: u64) -> Option<usize> {
    sizes.enumerate().filter(|&(_, s)| s >= size).min_by_key(|&(_, s)| s).map(|(i, _)| i)
}

/// Rounds `size` up by powers of two up to `64 MiB`, by `64 MiB` steps up to
/// `256 MiB`, and by exact `64 KiB` multiples beyond `256 MiB`.
fn made_for(size: u64) -> u64 {
    let size = size.max(LEAST);
    if size <= STEP {
        size.next_power_of_two()
    } else if size <= BIG {
        size.next_multiple_of(STEP)
    } else {
        size.next_multiple_of(64 << 10)
    }
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    let need = made_for(size);
    let taken = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        fit(spare.iter().map(|m| m.size), size).map(|i| spare.swap_remove(i))
    };
    let mut mem = match taken {
        Some(mem) => mem,
        None => {
            let alloc_size = need;
            let mapped = if on_card() { host.mapped_card_buffer(alloc_size, false) } else { None };
            let (buffer, data) = match mapped {
                Some(made) => made,
                None => host.upload_buffer(alloc_size)?,
            };
            name(&buffer, || "bytes a submission sends up".into());
            CHURN[0].fetch_add(1, Ordering::Relaxed);
            CHURN[1].fetch_add(alloc_size, Ordering::Relaxed);
            Memory {
                buffer,
                data: data as usize,
                size: alloc_size,
                lent: None,
            }
        }
    };
    if mem.size <= BIG {
        IN_USE.lend(mem.size, need);
        mem.lent = Some(need);
    }
    Some(mem)
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    if let Some(need) = memory.lent.take() {
        IN_USE.back(memory.size, need);
    }
    if memory.size > BIG {
        let_go(vec![memory]);
        return;
    }
    let most = kept();
    let mut going = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        spare.sort_by_key(|m| std::cmp::Reverse(m.size));
        let mut bytes: u64 = spare.iter().map(|m| m.size).sum();
        while bytes > most && !spare.is_empty() {
            let gone = spare.remove(0);
            bytes -= gone.size;
            going.push(gone);
        }
    }
    let_go(going);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// One copy's sends: slice bounds in [`PlanBuffers::runs`] (offset in the
/// copy, in the memory, bytes), and its pairs (where in the memory, how many).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Copy {
    runs_start: usize,
    runs_len: usize,
    pairs: (u64, u32),
}

const MAX_SPARE_PLANS: usize = 4;
const MAX_SPARE_COPIES: usize = 4096;
const MAX_SPARE_RUNS: usize = 16_384;
const MAX_SCRATCH_CAP: usize = 16_384;
const MAX_BARRIER_SCRATCH_CAP: usize = 4096;

/// Recycled flattened plan buffers (`copies` + contiguous `runs`).
static SPARE_PLANS: Mutex<Vec<(Vec<Copy>, Vec<(usize, u64, usize)>)>> = Mutex::new(Vec::new());

/// Flattened per-submission send plan (`copies` indexing into one contiguous
/// `runs` buffer), recycled into [`SPARE_PLANS`] on drop.
#[derive(Default)]
struct PlanBuffers {
    copies: Vec<Copy>,
    runs: Vec<(usize, u64, usize)>,
}

impl PlanBuffers {
    fn take() -> Self {
        let (mut copies, mut runs) = SPARE_PLANS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        copies.clear();
        runs.clear();
        Self { copies, runs }
    }

    #[inline]
    fn copy_runs(&self, copy: &Copy) -> &[(usize, u64, usize)] {
        &self.runs[copy.runs_start..copy.runs_start + copy.runs_len]
    }
}

impl Drop for PlanBuffers {
    fn drop(&mut self) {
        if self.copies.capacity() == 0 && self.runs.capacity() == 0 {
            return;
        }
        self.copies.clear();
        self.runs.clear();
        if self.copies.capacity() > MAX_SPARE_COPIES {
            self.copies = Vec::new();
        }
        if self.runs.capacity() > MAX_SPARE_RUNS {
            self.runs = Vec::new();
        }
        if self.copies.capacity() == 0 && self.runs.capacity() == 0 {
            return;
        }
        let mut spare = SPARE_PLANS.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < MAX_SPARE_PLANS {
            spare.push((std::mem::take(&mut self.copies), std::mem::take(&mut self.runs)));
        }
    }
}

/// Reusable thread-local scratch buffers for [`take`].
#[derive(Default)]
struct TakeScratch {
    chunk_plans: Vec<(usize, usize, usize, u64)>,
    moves: Vec<(usize, usize, usize)>,
    copy_pieces: Vec<(usize, usize, usize)>,
    copy_tasks: Vec<(usize, usize)>,
}

impl TakeScratch {
    fn reset(&mut self) {
        self.chunk_plans.clear();
        self.moves.clear();
        self.copy_pieces.clear();
        self.copy_tasks.clear();
        if self.chunk_plans.capacity() > MAX_SCRATCH_CAP {
            self.chunk_plans = Vec::new();
        }
        if self.moves.capacity() > MAX_SCRATCH_CAP {
            self.moves = Vec::new();
        }
        if self.copy_pieces.capacity() > MAX_SCRATCH_CAP {
            self.copy_pieces = Vec::new();
        }
        if self.copy_tasks.capacity() > MAX_SCRATCH_CAP {
            self.copy_tasks = Vec::new();
        }
    }
}

thread_local! {
    static TAKE_SCRATCH: std::cell::Cell<Option<TakeScratch>> = const { std::cell::Cell::new(None) };
}

struct TakeScratchGuard(TakeScratch);

impl TakeScratchGuard {
    fn take() -> Self {
        let mut s = TAKE_SCRATCH.with(|c| c.take()).unwrap_or_default();
        s.chunk_plans.clear();
        s.moves.clear();
        s.copy_pieces.clear();
        s.copy_tasks.clear();
        Self(s)
    }
}

impl Drop for TakeScratchGuard {
    fn drop(&mut self) {
        self.0.reset();
        TAKE_SCRATCH.with(|c| c.set(Some(std::mem::take(&mut self.0))));
    }
}

/// Reusable thread-local barrier scratch for [`Own::record`].
#[derive(Default)]
struct RecordScratch {
    first: Vec<D3D12_RESOURCE_BARRIER>,
    last: Vec<D3D12_RESOURCE_BARRIER>,
}

impl RecordScratch {
    fn reset(&mut self) {
        self.first.clear();
        self.last.clear();
        if self.first.capacity() > MAX_BARRIER_SCRATCH_CAP {
            self.first = Vec::new();
        }
        if self.last.capacity() > MAX_BARRIER_SCRATCH_CAP {
            self.last = Vec::new();
        }
    }
}

thread_local! {
    static RECORD_SCRATCH: std::cell::Cell<Option<RecordScratch>> = const { std::cell::Cell::new(None) };
}

struct RecordScratchGuard(RecordScratch);

impl RecordScratchGuard {
    fn take() -> Self {
        let mut s = RECORD_SCRATCH.with(|c| c.take()).unwrap_or_default();
        s.first.clear();
        s.last.clear();
        Self(s)
    }
}

impl Drop for RecordScratchGuard {
    fn drop(&mut self) {
        self.0.reset();
        RECORD_SCRATCH.with(|c| c.set(Some(std::mem::take(&mut self.0))));
    }
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    plan: PlanBuffers,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;
/// Target byte size per parallel copy task into upload memory.
const COPY_TASK_BYTES: usize = 128 << 10;
/// Minimum total long-run copy bytes to parallelize when there is no scatter work.
const PARALLEL_COPY_MIN_BYTES: u64 = 256 << 10;
/// Minimum number of long runs to parallelize even when each is small.
const PARALLEL_COPY_MIN_RUNS: usize = 64;
/// Minimum bytes for the many-small-runs path to create at least two tasks.
const PARALLEL_COPY_SMALL_BYTES: u64 = COPY_TASK_BYTES as u64 + 1;

fn parallel_copy_work(moves: usize, total_run_bytes: u64, scatter: bool) -> bool {
    moves > 0
        && (scatter
            || total_run_bytes >= PARALLEL_COPY_MIN_BYTES
            || (moves >= PARALLEL_COPY_MIN_RUNS && total_run_bytes >= PARALLEL_COPY_SMALL_BYTES))
}

/// Slices large copy runs into [`COPY_TASK_BYTES`] pieces and packs smaller runs
/// into contiguous task ranges `(piece_start, piece_end)` of ~[`COPY_TASK_BYTES`].
fn pack_copy_tasks_into(
    moves: &[(usize, usize, usize)],
    pieces: &mut Vec<(usize, usize, usize)>,
    tasks: &mut Vec<(usize, usize)>,
) {
    pieces.clear();
    tasks.clear();
    pieces.reserve(moves.len());
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut from, mut to, mut len) in moves {
        while len > COPY_TASK_BYTES {
            if task_bytes > 0 {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, COPY_TASK_BYTES));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            from += COPY_TASK_BYTES;
            to += COPY_TASK_BYTES;
            len -= COPY_TASK_BYTES;
        }
        if len > 0 {
            if task_bytes > 0 && task_bytes + len > COPY_TASK_BYTES {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, len));
            task_bytes += len;
        }
    }
    if task_start < pieces.len() {
        tasks.push((task_start, pieces.len()));
    }
}

#[cfg(test)]
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::new();
    let mut tasks = Vec::new();
    pack_copy_tasks_into(moves, &mut pieces, &mut tasks);
    (pieces, tasks)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlanSummary {
    used: u64,
    total_run_bytes: u64,
    total_pair_words: u64,
}

/// Plans flattened long runs and short-word scatter chunks across dirty copies
/// into reusable buffers without per-copy `Vec` allocations.
fn plan_dirty_ranges<'a>(
    dirty_ranges: impl ExactSizeIterator<Item = &'a [(usize, usize)]>,
    plan: &mut PlanBuffers,
    chunk_plans: &mut Vec<(usize, usize, usize, u64)>,
) -> PlanSummary {
    plan.copies.clear();
    plan.runs.clear();
    chunk_plans.clear();
    plan.copies.reserve(dirty_ranges.len());
    let mut at = 0u64;
    let mut total_run_bytes = 0u64;
    let mut total_pair_words = 0u64;
    for (dirty_idx, ranges) in dirty_ranges.enumerate() {
        let runs_start = plan.runs.len();
        let mut words = 0usize;
        let mut chunk_start = 0usize;
        let mut chunk_words = 0usize;
        let mut chunk_rel_words = 0usize;
        for (idx, &(a, b)) in ranges.iter().enumerate() {
            let len = b - a;
            if short(a, len) {
                let w = len / 4;
                words += w;
                chunk_words += w;
            } else {
                plan.runs.push((a, at, len));
                at += (len as u64).next_multiple_of(16);
                total_run_bytes += len as u64;
            }
            if idx + 1 - chunk_start == RUNS_AT_A_TIME || idx + 1 == ranges.len() {
                if chunk_words > 0 {
                    chunk_plans.push((dirty_idx, chunk_start, idx + 1, (chunk_rel_words * 8) as u64));
                    chunk_rel_words += chunk_words;
                    chunk_words = 0;
                }
                chunk_start = idx + 1;
            }
        }
        let runs_len = plan.runs.len() - runs_start;
        total_pair_words += words as u64;
        plan.copies.push(Copy {
            runs_start,
            runs_len,
            pairs: (at, words as u32),
        });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    PlanSummary {
        used: at,
        total_run_bytes,
        total_pair_words,
    }
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<Vec<(usize, usize)>>)]) -> Option<Own> {
    const INLINE_WORDS: usize = 2048;
    let began = std::time::Instant::now();
    pass(host)?;
    let mut plan = PlanBuffers::take();
    let mut scratch = TakeScratchGuard::take();
    let summary = plan_dirty_ranges(dirty.iter().map(|(_, r)| r.as_slice()), &mut plan, &mut scratch.0.chunk_plans);
    if summary.used == 0 {
        return None;
    }
    let memory = memory(host, summary.used)?;
    let TakeScratch {
        chunk_plans,
        moves,
        copy_pieces,
        copy_tasks,
    } = &mut scratch.0;
    moves.reserve(plan.runs.len());
    for ((shadow, _), copy) in dirty.iter().zip(&plan.copies) {
        let from = shadow.card_data() as usize;
        for &(a, to, n) in plan.copy_runs(copy) {
            moves.push((from + a, memory.data + to as usize, n));
        }
    }
    let run_scatter = |i: usize| {
        let (dirty_idx, start_idx, end_idx, rel_bytes) = chunk_plans[i];
        let from = dirty[dirty_idx].0.card_data() as usize;
        let base_to = plan.copies[dirty_idx].pairs.0 + rel_bytes;
        let mut to = (memory.data + base_to as usize) as *mut [u32; 2];
        for &(a, b) in &dirty[dirty_idx].1[start_idx..end_idx] {
            let len = b - a;
            if !short(a, len) {
                continue;
            }
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's CPU mapping and the non-overlapping
                // chunk region allocated in `memory.data`.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    STATS[0].fetch_add(summary.total_run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(summary.total_pair_words, Ordering::Relaxed);
    if parallel_copy_work(moves.len(), summary.total_run_bytes, !chunk_plans.is_empty()) {
        pack_copy_tasks_into(moves, copy_pieces, copy_tasks);
        let n_scatter = chunk_plans.len();
        let total_tasks = n_scatter + copy_tasks.len();
        let one = |i: usize| {
            if i < n_scatter {
                run_scatter(i);
            } else {
                let (lo, hi) = copy_tasks[i - n_scatter];
                for &(from, to, len) in &copy_pieces[lo..hi] {
                    // SAFETY: disjoint non-overlapping destination slices in
                    // `memory.data` and read-only CPU-side source mappings.
                    unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
                }
            }
        };
        if total_tasks > 1 {
            crate::land::each_under(total_tasks, &one);
        } else if total_tasks == 1 {
            one(0);
        }
    } else {
        if !chunk_plans.is_empty() {
            if chunk_plans.len() > 1 && summary.total_pair_words >= INLINE_WORDS as u64 {
                crate::land::each_under(chunk_plans.len(), &run_scatter);
            } else {
                for i in 0..chunk_plans.len() {
                    run_scatter(i);
                }
            }
        }
        for &(from, to, len) in moves.iter() {
            // SAFETY: inside the CPU-side mapping and `memory.data`.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
        }
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, plan })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<Vec<(usize, usize)>>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let mut scratch = RecordScratchGuard::take();
        let (first, last) = (&mut scratch.0.first, &mut scratch.0.last);
        for ((shadow, _), copy) in dirty.iter().zip(&self.plan.copies) {
            let copy_runs = self.plan.copy_runs(copy);
            for &(a, from, n) in copy_runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy_runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy_runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(first);
            }
            if let Some(pass) = pass(host)
                && self.plan.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.plan.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const CAP: u64 = 768 * MIB;

    fn line(wanted: [u32; CLASSES], need: u64, room_bytes: u64) -> Line {
        Line {
            wanted,
            need,
            floor: HOT_FLOOR,
            room: room_bytes,
        }
    }

    fn trimmed(spare: Vec<u64>, l: &Line) -> Vec<u64> {
        let stay = staying(&spare, l);
        spare.into_iter().zip(stay).filter(|&(_, stays)| stays).map(|(s, _)| s).collect()
    }

    fn sweep(need: u64, out: u64, most: &[(u64, u32)]) -> Sweep {
        let mut s = Sweep { need, out, ..Sweep::default() };
        for &(size, n) in most {
            s.most[class(size)] = n;
        }
        s
    }

    #[test]
    fn parallel_copy_threshold_requires_multiple_tasks() {
        assert!(!parallel_copy_work(PARALLEL_COPY_MIN_RUNS, COPY_TASK_BYTES as u64, false));
        assert!(parallel_copy_work(PARALLEL_COPY_MIN_RUNS, PARALLEL_COPY_SMALL_BYTES, false));
        assert!(!parallel_copy_work(PARALLEL_COPY_MIN_RUNS - 1, PARALLEL_COPY_SMALL_BYTES, false));
        assert!(parallel_copy_work(1, PARALLEL_COPY_MIN_BYTES, false));
        assert!(parallel_copy_work(1, 0, true));
    }

    #[test]
    fn pack_copy_tasks_splits_large_and_groups_small() {
        let moves = vec![
            (0x1000, 0x2000, 4096),
            (0x3000, 0x4000, 8192),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES * 2 + 5000),
            (0x90_0000, 0xa0_0000, 1024),
        ];
        let (pieces, tasks) = pack_copy_tasks(&moves);
        assert!(tasks.len() >= 3);
        let mut covered = 0usize;
        let mut reconstructed = Vec::new();
        for &(lo, hi) in &tasks {
            assert!(lo < hi);
            assert_eq!(lo, covered);
            covered = hi;
            for &p in &pieces[lo..hi] {
                reconstructed.push(p);
            }
        }
        assert_eq!(covered, pieces.len());
        let expected_bytes: usize = moves.iter().map(|m| m.2).sum();
        let actual_bytes: usize = reconstructed.iter().map(|m| m.2).sum();
        assert_eq!(actual_bytes, expected_bytes);
        assert_eq!(reconstructed[2], (0x10_0000, 0x20_0000, COPY_TASK_BYTES));
        assert_eq!(reconstructed[3], (0x10_0000 + COPY_TASK_BYTES, 0x20_0000 + COPY_TASK_BYTES, COPY_TASK_BYTES));
        assert_eq!(reconstructed[4], (0x10_0000 + COPY_TASK_BYTES * 2, 0x20_0000 + COPY_TASK_BYTES * 2, 5000));
    }

    #[test]
    fn pack_copy_tasks_handles_empty_exact_and_zero_length() {
        let (pieces, tasks) = pack_copy_tasks(&[]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[(0x1000, 0x2000, 0), (0x3000, 0x4000, 0)]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[
            (0x1000, 0x2000, 0),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES),
            (0x30_0000, 0x40_0000, 0),
        ]);
        assert_eq!(pieces, vec![(0x10_0000, 0x20_0000, COPY_TASK_BYTES)]);
        assert_eq!(tasks, vec![(0, 1)]);
    }

    #[test]
    fn send_memory_classes_and_sizing_bound_large_allocations() {
        assert_eq!(class(0), 0);
        assert_eq!(class(LEAST), 0);
        assert_eq!(class(16 * MIB - 1), 0);
        assert_eq!(class(16 * MIB), 1);
        assert_eq!(class(64 * MIB), 3);
        assert_eq!(class(192 * MIB), class(128 * MIB));

        assert_eq!(made_for(1), LEAST);
        assert_eq!(made_for(30 * MIB), 32 * MIB);
        assert_eq!(made_for(STEP), STEP);
        assert_eq!(made_for(STEP + 1), 2 * STEP);
        assert_eq!(made_for(100 * MIB), 128 * MIB);
        assert_eq!(made_for(BIG), BIG);
        // Past BIG: exact 64 KiB steps instead of doubling to 4 GiB.
        assert_eq!(made_for(257 * MIB), 257 * MIB);
        assert_eq!(made_for(257 * MIB + 1), 257 * MIB + (64 << 10));
        assert_eq!(made_for(2112 * MIB), 2112 * MIB);
        assert_eq!(fit([64 * MIB, 16 * MIB, 32 * MIB].into_iter(), 12 * MIB), Some(1));
        assert_eq!(fit([8 * MIB].into_iter(), 12 * MIB), None);
    }

    #[test]
    fn in_use_tracks_window_and_trim_preserves_working_set() {
        let used = InUse::new();
        used.lend(32 * MIB, 32 * MIB);
        used.lend(128 * MIB, 8 * MIB);
        used.back(32 * MIB, 32 * MIB);
        assert_eq!(used.roll(), sweep(40 * MIB, 8 * MIB, &[(32 * MIB, 1), (128 * MIB, 1)]));
        used.back(128 * MIB, 8 * MIB);

        assert_eq!(room(CAP, 8 * GIB), CAP);
        assert_eq!(room(CAP, 2 * GIB), 192 * MIB);
        assert_eq!(room(CAP, 0), 0);

        let mut seen = VecDeque::new();
        let walk = [(32 * MIB, 2), (16 * MIB, 2), (8 * MIB, 2)];
        remember(&mut seen, sweep(112 * MIB, 56 * MIB, &walk), 10);
        remember(&mut seen, sweep(560 * MIB, 0, &[(128 * MIB, 1)]), 10);
        let mut expected = [0; CLASSES];
        for (size, n) in walk {
            expected[class(size)] = n;
        }
        expected[class(128 * MIB)] = 1;
        assert_eq!(trim_line(false, &seen, 2 * GIB, CAP), line(expected, 560 * MIB, 192 * MIB));
        assert_eq!(trim_line(true, &seen, 16 * GIB, CAP), Line { wanted: [0; CLASSES], need: 0, floor: 0, room: 0 });

        let spares = vec![64 * MIB, 32 * MIB, 8 * MIB];
        let mut one_small = [0; CLASSES];
        one_small[class(8 * MIB)] = 1;
        assert_eq!(trimmed(spares, &line(one_small, 0, 0)), vec![8 * MIB]);
    }

    #[test]
    fn plan_dirty_ranges_flattens_runs_and_partitions_scatter_chunks() {
        let mut plan = PlanBuffers::default();
        let mut chunks = Vec::new();
        let first: Vec<(usize, usize)> = (0..(RUNS_AT_A_TIME + 5)).map(|i| (i * 4, i * 4 + 4)).collect();
        let second = vec![(0, 512), (512, 516)];
        let dirty = [first.as_slice(), second.as_slice()];
        let summary = plan_dirty_ranges(dirty.iter().copied(), &mut plan, &mut chunks);
        assert_eq!(plan.copies.len(), 2);
        assert_eq!(plan.copy_runs(&plan.copies[0]).len(), 0);
        assert_eq!(plan.copy_runs(&plan.copies[1]), &[(0, (RUNS_AT_A_TIME as u64 + 5) * 8 + 8, 512)]);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], (0, 0, RUNS_AT_A_TIME, 0));
        assert_eq!(chunks[1], (0, RUNS_AT_A_TIME, RUNS_AT_A_TIME + 5, (RUNS_AT_A_TIME * 8) as u64));
        assert_eq!(chunks[2], (1, 0, 2, 0));
        assert_eq!(summary.total_run_bytes, 512);
        assert_eq!(summary.total_pair_words, (RUNS_AT_A_TIME + 6) as u64);
    }
}
