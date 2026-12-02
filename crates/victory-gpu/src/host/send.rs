//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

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
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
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

/// `VICTORY_SEND_PASS_ASIDE=1` (off without it): the pass is made on a
/// thread of ours at the first ask, and until it is, [`take`] has nothing
/// and the copies go up the plain way, so the submission never waits in the
/// driver for it.
fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    static ASIDE: OnceLock<bool> = OnceLock::new();
    if *ASIDE.get_or_init(|| std::env::var_os("VICTORY_SEND_PASS_ASIDE").is_some_and(|v| v == "1")) {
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

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    last_used_ms: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

fn send_spare_trim_enabled(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v.trim() != "0")
}

fn spare_trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| send_spare_trim_enabled(std::env::var("VICTORY_SEND_SPARE_TRIM").ok().as_deref()))
}

fn send_spare_limit(on_card: bool, critical: bool, pressured: bool, limited_ram: bool, trim_on: bool) -> u64 {
    if !trim_on {
        return if on_card { 256 << 20 } else { 768 << 20 };
    }
    if critical {
        if on_card { 64 << 20 } else { 96 << 20 }
    } else if pressured {
        if on_card { 96 << 20 } else { 128 << 20 }
    } else if limited_ram {
        if on_card { 128 << 20 } else { 192 << 20 }
    } else if on_card {
        128 << 20
    } else {
        256 << 20
    }
}

fn send_alloc_size(size: u64) -> u64 {
    const MIN: u64 = 1 << 20;
    const POWER_OF_TWO_CAP: u64 = 16 << 20;
    const STEP: u64 = 8 << 20;
    if size <= POWER_OF_TWO_CAP {
        size.max(MIN).next_power_of_two()
    } else {
        size.next_multiple_of(STEP)
    }
}

/// Removes stale entries first (largest-first down to `stale_floor`), then removes
/// remaining largest entries until total bytes fit within `limit`, returning removed
/// items so callers drop D3D12 allocations outside locks.
fn trim_spare_items<T>(
    spare: &mut Vec<T>,
    size_of: impl Fn(&T) -> u64,
    last_used_of: impl Fn(&T) -> u64,
    now: u64,
    idle_ms: Option<u64>,
    stale_floor: u64,
    limit: u64,
) -> Vec<T> {
    let is_stale = |item: &T| idle_ms.is_some_and(|ms| now.saturating_sub(last_used_of(item)) >= ms);
    spare.sort_by_key(|item| std::cmp::Reverse((is_stale(item), size_of(item))));
    let mut total: u64 = spare.iter().map(&size_of).sum();
    let mut freed = Vec::new();
    if idle_ms.is_some() {
        while total > stale_floor && spare.first().is_some_and(&is_stale) {
            let item = spare.remove(0);
            total = total.saturating_sub(size_of(&item));
            freed.push(item);
        }
    }
    spare.sort_by_key(|item| std::cmp::Reverse(size_of(item)));
    while total > limit && !spare.is_empty() {
        let item = spare.remove(0);
        total = total.saturating_sub(size_of(&item));
        freed.push(item);
    }
    freed
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    let now = now_ms();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            let mut m = spare.swap_remove(i);
            m.last_used_ms = now;
            return Some(m);
        }
    }
    // Powers of two from 1 MiB up to 16 MiB and 8 MiB steps above it avoid overshoot.
    let size = send_alloc_size(size);
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
        last_used_ms: now,
    })
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    let now = now_ms();
    memory.last_used_ms = now;
    let limit = send_spare_limit(
        on_card(),
        crate::residency::critical_commit(),
        crate::residency::pressured(),
        crate::residency::limited_host_ram(),
        spare_trim_on(),
    );
    let freed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        trim_spare_items(&mut spare, |m| m.size, |m| m.last_used_ms, now, None, limit, limit)
    };
    if !freed.is_empty() {
        drop_aside(freed);
    }
}

/// Drops stale or excess idle submission send buffers asynchronously during host memory pressure.
pub(super) fn trim_under_pressure(critical: bool) {
    if !spare_trim_on() {
        return;
    }
    let now = now_ms();
    let idle_ms = if critical { 5_000 } else { 10_000 };
    let stale_floor = 32 << 20;
    let limit = send_spare_limit(
        on_card(),
        critical,
        true,
        crate::residency::limited_host_ram(),
        true,
    );
    let freed = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        trim_spare_items(&mut spare, |m| m.size, |m| m.last_used_ms, now, Some(idle_ms), stale_floor, limit)
    };
    if !freed.is_empty() {
        drop_aside(freed);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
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
/// into contiguous task ranges `(piece_start, piece_end)` of ~[`COPY_TASK_BYTES`]
/// so parallel workers fill upload memory concurrently without fine-grained
/// claiming overhead.
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::with_capacity(moves.len());
    let mut tasks = Vec::new();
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
    (pieces, tasks)
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, std::sync::Arc<Vec<(usize, usize)>>)]) -> Option<Own> {
    const INLINE_WORDS: usize = 2048;
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let is_short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut total_run_bytes = 0u64;
    let mut total_moves = 0usize;
    let mut total_words = 0usize;
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for (_, ranges) in dirty {
        let mut long_count = 0usize;
        let mut words = 0usize;
        for &r in ranges.iter() {
            if is_short(&r) {
                words += (r.1 - r.0) / 4;
            } else {
                long_count += 1;
            }
        }
        let mut runs = if long_count > 0 { Vec::with_capacity(long_count) } else { Vec::new() };
        if long_count > 0 {
            for &r @ (a, b) in ranges.iter() {
                if !is_short(&r) {
                    let len = b - a;
                    runs.push((a, at, len));
                    at += (len as u64).next_multiple_of(16);
                    total_run_bytes += len as u64;
                }
            }
            total_moves += long_count;
        }
        copies.push(Copy { runs, pairs: (at, words as u32) });
        total_words += words;
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = if total_moves > 0 { Vec::with_capacity(total_moves) } else { Vec::new() };
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        for &(a, to, n) in &copy.runs {
            moves.push((from + a, memory.data + to as usize, n));
        }
        if copy.pairs.1 > 0 {
            // (80,000 runs of some words a frame: in pieces of work.)
            let mut to = memory.data + copy.pairs.0 as usize;
            if ranges.len() <= RUNS_AT_A_TIME {
                work.push((from, ranges.as_slice(), to));
            } else {
                for chunk in ranges.chunks(RUNS_AT_A_TIME) {
                    let words: usize = chunk.iter().filter(|r| is_short(r)).map(|r| (r.1 - r.0) / 4).sum();
                    if words > 0 {
                        work.push((from, chunk, to));
                        to += words * 8;
                    }
                }
            }
        }
    }
    let run_scatter = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &r @ (a, b) in ranges {
            if !is_short(&r) {
                continue;
            }
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    STATS[0].fetch_add(total_run_bytes, Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(total_words as u64, Ordering::Relaxed);
    if parallel_copy_work(moves.len(), total_run_bytes, !work.is_empty()) {
        let (copy_pieces, copy_tasks) = pack_copy_tasks(&moves);
        let n_scatter = work.len();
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
        if !work.is_empty() {
            if work.len() > 1 && total_words >= INLINE_WORDS {
                crate::land::each_under(work.len(), &run_scatter);
            } else {
                for i in 0..work.len() {
                    run_scatter(i);
                }
            }
        }
        for &(from, to, len) in &moves {
            // SAFETY: inside the CPU-side mapping and `memory.data`.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
        }
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies })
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
        // Multiple chunks of a reserved arena share one underlying `ID3D12Resource`,
        // so track transitions per unique resource pointer to avoid duplicate barriers.
        let mut by_buf: Vec<(*mut std::ffi::c_void, &ID3D12Resource, bool, bool, bool)> = Vec::new();
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            let card_off = shadow.card_offset();
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, card_off + a as u64, &self.memory.buffer, from, n as u64) };
            }
            let has_dest = looked(shadow) || !copy.runs.is_empty();
            let has_pairs = copy.pairs.1 > 0;
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some())
                && (!copy.runs.is_empty() || has_pairs);
            let raw = shadow.buffer.as_raw();
            if let Some(entry) = by_buf.iter_mut().find(|e| e.0 == raw) {
                entry.2 |= has_dest;
                entry.3 |= has_pairs;
                entry.4 |= hashed;
            } else {
                by_buf.push((raw, &shadow.buffer, has_dest, has_pairs, hashed));
            }
        }
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for &(_, buffer, has_dest, has_pairs, hashed) in &by_buf {
            let mut state = has_dest.then_some(dest);
            if has_pairs {
                if let Some(was) = state {
                    first.push(transition(buffer, was, write));
                }
                state = Some(write);
            }
            if let Some(was) = state
                && hashed
            {
                last.push(transition(buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress() + shadow.card_offset());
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
                list.ResourceBarrier(&last);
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
    use super::{
        COPY_TASK_BYTES, PARALLEL_COPY_MIN_BYTES, PARALLEL_COPY_MIN_RUNS, PARALLEL_COPY_SMALL_BYTES,
        pack_copy_tasks, parallel_copy_work, send_alloc_size, send_spare_limit, send_spare_trim_enabled,
        trim_spare_items,
    };

    #[test]
    fn send_spare_limit_scales_with_pressure_and_honors_kill_switch() {
        assert!(send_spare_trim_enabled(None));
        assert!(send_spare_trim_enabled(Some("1")));
        assert!(!send_spare_trim_enabled(Some("0")));
        assert!(!send_spare_trim_enabled(Some(" 0 ")));

        assert_eq!(send_spare_limit(false, true, true, true, false), 768 << 20);
        assert_eq!(send_spare_limit(true, true, true, true, false), 256 << 20);
        assert_eq!(send_spare_limit(false, true, true, false, true), 96 << 20);
        assert_eq!(send_spare_limit(true, true, true, false, true), 64 << 20);
        assert_eq!(send_spare_limit(false, false, true, false, true), 128 << 20);
        assert_eq!(send_spare_limit(true, false, true, false, true), 96 << 20);
        assert_eq!(send_spare_limit(false, false, false, true, true), 192 << 20);
        assert_eq!(send_spare_limit(true, false, false, true, true), 128 << 20);
        assert_eq!(send_spare_limit(false, false, false, false, true), 256 << 20);
        assert_eq!(send_spare_limit(true, false, false, false, true), 128 << 20);
    }

    #[test]
    fn send_alloc_size_right_sizes_small_and_large_sends() {
        assert_eq!(send_alloc_size(1), 1 << 20);
        assert_eq!(send_alloc_size(1 << 20), 1 << 20);
        assert_eq!(send_alloc_size((1 << 20) + 512), 2 << 20);
        assert_eq!(send_alloc_size(4 << 20), 4 << 20);
        assert_eq!(send_alloc_size(8 << 20), 8 << 20);
        assert_eq!(send_alloc_size(16 << 20), 16 << 20);
        assert_eq!(send_alloc_size(17 << 20), 24 << 20);
        assert_eq!(send_alloc_size(33 << 20), 40 << 20);
    }

    #[test]
    fn trim_spare_items_evicts_stale_first_then_largest_over_limit() {
        let now = 20_000;
        let mut spare = vec![
            (16u64 << 20, 19_000u64), // hot 16 MiB
            (64 << 20, 19_500),       // hot 64 MiB
            (32 << 20, 1_000),        // stale 32 MiB
            (8 << 20, 2_000),         // stale 8 MiB
        ];
        // Stale eviction drops total from 120 MiB down toward stale_floor (32 MiB):
        // removes stale 32 MiB (total=88) and stale 8 MiB (total=80), while hot items remain <= 96 MiB limit.
        let freed = trim_spare_items(&mut spare, |s| s.0, |s| s.1, now, Some(5_000), 32 << 20, 96 << 20);
        assert_eq!(freed, vec![(32 << 20, 1_000), (8 << 20, 2_000)]);
        assert_eq!(spare, vec![(64 << 20, 19_500), (16 << 20, 19_000)]);

        // Over hard limit without idle check evicts largest first.
        let freed2 = trim_spare_items(&mut spare, |s| s.0, |s| s.1, now, None, 32 << 20, 32 << 20);
        assert_eq!(freed2, vec![(64 << 20, 19_500)]);
        assert_eq!(spare, vec![(16 << 20, 19_000)]);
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
        // Verify contiguous reconstruction of the large split move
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
}
