//! Early fed-heap copy-queue sends (`larpcity/larp#6200`).
//!
//! Dispatches queued fed graphics heap copies as soon as `EARLY_BYTES` (512 KiB)
//! accumulate so the copy queue overlaps with CPU recording and prior-frame GPU
//! execution instead of stalling the graphics queue behind a 22-25 MB burst.

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{CopyClass, CopyRef, Host, finished, host_if_initialized, started};

// Dedicated uploads are normally retired against a started submission. Early
// copies have none yet, so hold both endpoints through the copy fence instead.
type EarlyBuffers = (u64, Vec<ID3D12Resource>);
static EARLY_BUFFERS: Mutex<Vec<EarlyBuffers>> = Mutex::new(Vec::new());

pub(super) fn release_early(host: &Host) {
    // SAFETY: query only, with the host fence alive. A later append can
    // safely wait for the next sweep if this snapshot misses it.
    let completed = unsafe { host.copy_fence.GetCompletedValue() };
    let mut held = EARLY_BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let ready = held.partition_point(|(at, _)| *at <= completed);
    let expired: Vec<_> = held.drain(..ready).collect();
    drop(held);
    drop(expired);
}

#[derive(Default)]
struct EarlySkips {
    busy: AtomicU64,
    live: AtomicU64,
}

static EARLY_SKIPS: Mutex<Vec<Arc<EarlySkips>>> = Mutex::new(Vec::new());

thread_local! {
    static EARLY_FEED_SKIPS: Arc<EarlySkips> = {
        let counts = Arc::new(EarlySkips::default());
        EARLY_SKIPS.lock().unwrap_or_else(|e| e.into_inner()).push(counts.clone());
        counts
    };
}

pub(super) fn take_early_skips() -> [u64; 2] {
    let mut total = [0; 2];
    EARLY_SKIPS.lock().unwrap_or_else(|e| e.into_inner()).retain(|counts| {
        let active = Arc::strong_count(counts) > 1;
        total[0] += counts.busy.swap(0, Ordering::Relaxed);
        total[1] += counts.live.swap(0, Ordering::Relaxed);
        active
    });
    total
}

pub(crate) fn heap_early() {
    if let Some(host) = host_if_initialized() {
        host.try_feed_early(crate::heapfeed::take_for_send);
    }
}

impl Host {
    pub(super) fn try_feed_early(
        &self,
        take: impl FnOnce(u64) -> Option<(Vec<crate::heapfeed::Queued>, ID3D12Resource)>,
    ) {
        let Ok(_lock) = self.submitted.try_lock() else {
            EARLY_FEED_SKIPS.with(|c| c.busy.fetch_add(1, Ordering::Relaxed));
            return;
        };
        // The copy queue waiting for graphics here can form a cycle. Leave
        // writes staged until normal submission if any older reader is live.
        let prior = started();
        if prior > finished() {
            EARLY_FEED_SKIPS.with(|c| c.live.fetch_add(1, Ordering::Relaxed));
            return;
        }
        let number = prior + 1;
        let Some((queued, buffer)) = take(number) else { return };
        let copies: Vec<_> = queued
            .iter()
            .map(|q| CopyRef {
                class: CopyClass::Heap,
                to: &buffer,
                from: &q.buffer,
                offset: q.offset,
                at: q.at,
                len: q.len,
            })
            .collect();
        self.copy_send_refs(number, &copies);
        self.signal_copies();
        let value = self.copy_sent.load(Ordering::Acquire);
        let mut held = vec![buffer];
        held.extend(queued.into_iter().filter(|q| q.arena.is_none()).map(|q| q.buffer));
        EARLY_BUFFERS.lock().unwrap_or_else(|e| e.into_inner()).push((value, held));
        drop(_lock);
        release_early(self);
    }

    /// Chunks of the pieces' buffers moved out of the emptiest chunk heaps
    /// (`crate::sparse::moves`, `larpcity/larp#5692`), for submission `number`.
    pub(super) fn tiles_move(&self, number: u64) {
        use windows::Win32::Graphics::Direct3D12::ID3D12CommandList;
        use windows::core::Interface;
        let Some(moves) = crate::sparse::moves() else { return };
        let _zone = larp_tracy::zone!("sparse: chunks moved");
        let Some((lease, list)) = self.small_list() else {
            super::fail(format_args!("no host list for the moved chunks' copies"));
        };
        crate::cardzones::layer(&list, true, "layer: geometry chunks moved");
        // SAFETY: the list is open (its last submission finished); the buffers are live.
        unsafe { moves.record(&list) };
        crate::cardzones::layer_close(&list);
        // SAFETY: an open list of ours.
        if let Err(e) = unsafe { list.Close() } {
            super::fail(format_args!("the moved chunks' copies could not be closed ({e})"));
        }
        let Ok(sent) = list.cast::<ID3D12CommandList>() else {
            super::fail(format_args!("the moved chunks' list is no command list"));
        };
        self.tiles_send(true, |queue| moves.send(queue, &sent));
        self.geometry_tiles_sent();
        super::keep_small(number, (lease, list), Vec::new());
        self.card_sent(crate::queues::GRAPHICS);
        super::retire(moves.old);
    }
}
