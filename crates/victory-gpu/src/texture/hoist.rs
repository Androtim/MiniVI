//! Uploads of textures picked by index put in the order lists are submitted,
//! not the order they were translated (`VICTORY_THIN_UPLOAD_ORDER`, on unless
//! `0`, with thin lists, `crate::list::thin`).
//!
//! Adapted cleanly from `TrustNo1/Darner` commit `623f176` (GPL-3.0).
//!
//! With thin lists worker threads translate lists out of submission order.
//! A texture pass (`crate::draw::State::heap_textures`) takes a slot out of the
//! due queue and may write its descriptor at once, while the upload into the
//! host copy it points at waits for the pass list's prelude at submission
//! (`super::prelude_uploads`). A list translated after the pass but submitted
//! before the pass list finds the slot not due and samples an un-uploaded host
//! copy. Queuing the texture-pass uploads here lets each submission claim them
//! in [`take`] ahead of its own lists.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::PreludeUpload;

/// Whether `VICTORY_THIN_UPLOAD_ORDER` is enabled (on unless `0`).
fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_UPLOAD_ORDER").is_none_or(|v| v != "0"))
}

/// Whether uploads recorded by texture passes are claimed by the next submission ([`take`]).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted() && crate::list::thin::on();
        if on {
            tracing::info!(
                limit_us = wait_limit().as_micros() as u64,
                "thin lists: uploads recorded by texture passes are claimed by the next submission (VICTORY_THIN_UPLOAD_ORDER)"
            );
        }
        on
    })
}

/// Maximum microseconds a submission waits for in-flight passes of the closed epoch
/// (`VICTORY_THIN_UPLOAD_WAIT_US`, defaults to 50,000 us).
pub(crate) fn wait_limit() -> Duration {
    static US: OnceLock<u64> = OnceLock::new();
    Duration::from_micros(*US.get_or_init(|| {
        std::env::var("VICTORY_THIN_UPLOAD_WAIT_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(50_000)
    }))
}

thread_local! {
    /// Guards this thread currently holds so [`Hoist::take`] does not deadlock waiting on itself.
    static HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Queue paired with a two-phase alternating epoch of open passes.
pub(crate) struct Hoist<T> {
    queue: Mutex<Vec<T>>,
    epoch: AtomicU64,
    open: [AtomicU64; 2],
    waiting: AtomicU64,
    lock: Mutex<()>,
    closed: Condvar,
}

/// Items taken from a closed [`Hoist`] epoch.
pub(crate) struct Taken<T> {
    pub(crate) items: Vec<T>,
    pub(crate) waited: Duration,
    /// True if open passes of the closed epoch were still active at the wait limit.
    pub(crate) timed_out: bool,
}

/// Guard keeping an epoch open until dropped.
pub(crate) struct Open<'a, T> {
    hoist: &'a Hoist<T>,
    side: usize,
    held: bool,
}

impl<T> Hoist<T> {
    pub(crate) const fn new() -> Self {
        Self {
            queue: Mutex::new(Vec::new()),
            epoch: AtomicU64::new(0),
            open: [AtomicU64::new(0), AtomicU64::new(0)],
            waiting: AtomicU64::new(0),
            lock: Mutex::new(()),
            closed: Condvar::new(),
        }
    }

    /// Opens a pass in the current epoch, tracked as held by this thread.
    pub(crate) fn open(&self) -> Open<'_, T> {
        self.open_on(true)
    }

    /// Opens a pass that may finish on another thread (`crate::host::aside`).
    pub(crate) fn open_detached(&self) -> Open<'_, T> {
        self.open_on(false)
    }

    fn open_on(&self, held: bool) -> Open<'_, T> {
        loop {
            let epoch = self.epoch.load(SeqCst);
            let side = (epoch & 1) as usize;
            self.open[side].fetch_add(1, SeqCst);
            if self.epoch.load(SeqCst) == epoch {
                if held {
                    HELD.set(HELD.get() + 1);
                }
                return Open { hoist: self, side, held };
            }
            self.close(side);
        }
    }

    fn close(&self, side: usize) {
        if self.open[side].fetch_sub(1, SeqCst) == 1 && self.waiting.load(SeqCst) > 0 {
            let _lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.closed.notify_all();
        }
    }

    pub(crate) fn push(&self, item: T) {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).push(item);
    }

    /// Closes the current epoch, waits up to `limit` for open passes on the closed side,
    /// and drains all queued items.
    pub(crate) fn take(&self, limit: Duration) -> Taken<T> {
        let started = Instant::now();
        let mut timed_out = false;
        {
            let mut lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let side = (self.epoch.fetch_add(1, SeqCst) & 1) as usize;
            if HELD.get() == 0 {
                self.waiting.fetch_add(1, SeqCst);
                while self.open[side].load(SeqCst) > 0 {
                    let left = limit.saturating_sub(started.elapsed());
                    if left.is_zero() {
                        timed_out = true;
                        break;
                    }
                    lock = self.closed.wait_timeout(lock, left).unwrap_or_else(|e| e.into_inner()).0;
                }
                self.waiting.fetch_sub(1, SeqCst);
            }
        }
        let waited = started.elapsed();
        let items = std::mem::take(&mut *self.queue.lock().unwrap_or_else(|e| e.into_inner()));
        Taken { items, waited, timed_out }
    }
}

impl<T> Drop for Open<'_, T> {
    fn drop(&mut self) {
        if self.held {
            HELD.set(HELD.get().saturating_sub(1));
        }
        self.hoist.close(self.side);
    }
}

static HOISTED: Hoist<PreludeUpload> = Hoist::new();

static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

pub(crate) fn open() -> Open<'static, PreludeUpload> {
    HOISTED.open()
}

pub(crate) fn push(upload: PreludeUpload) {
    STATS[0].fetch_add(1, Relaxed);
    HOISTED.push(upload);
}

pub(crate) fn take() -> Vec<PreludeUpload> {
    let taken = HOISTED.take(wait_limit());
    let us = taken.waited.as_micros() as u64;
    if us > 0 {
        STATS[5].fetch_add(1, Relaxed);
        STATS[6].fetch_add(us, Relaxed);
        STATS[7].fetch_max(us, Relaxed);
    }
    STATS[8].fetch_add(u64::from(taken.timed_out), Relaxed);
    taken.items
}

pub(crate) fn claimed(claimed: usize, idle: usize) {
    STATS[1].fetch_add(claimed as u64, Relaxed);
    STATS[2].fetch_add(idle as u64, Relaxed);
}

pub(crate) fn own_list(again: bool) {
    STATS[if again { 4 } else { 3 }].fetch_add(1, Relaxed);
}

pub(crate) fn line() {
    if !on() {
        return;
    }
    let [pushed, moved, idle, skipped, again, waits, wait_us, longest, timeouts] =
        STATS.each_ref().map(|s| s.swap(0, Relaxed));
    tracing::info!(
        "thin upload order: {pushed} uploads queued, {moved} claimed ahead ({idle} idle), \
         {skipped} skipped by own list ({again} uploaded again); waited {waits} times ({wait_us} us total, max {longest} us, {timeouts} timeouts)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn take_drains_without_waiting() {
        let hoist = Hoist::<u32>::new();
        hoist.push(1);
        hoist.push(2);
        let taken = hoist.take(Duration::from_secs(5));
        assert!(!taken.timed_out);
        assert_eq!(taken.items, vec![1, 2]);
        assert!(hoist.take(Duration::from_secs(5)).items.is_empty());
    }

    #[test]
    fn take_waits_for_open_pass_until_pushed() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let (opened_tx, opened_rx) = std::sync::mpsc::channel();
        let pass = {
            let hoist = hoist.clone();
            std::thread::spawn(move || {
                let open = hoist.open();
                opened_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(30));
                hoist.push(7);
                drop(open);
            })
        };
        opened_rx.recv().unwrap();
        let taken = hoist.take(Duration::from_secs(10));
        assert!(!taken.timed_out);
        assert_eq!(taken.items, vec![7]);
        assert!(taken.waited >= Duration::from_millis(20));
        pass.join().unwrap();
    }

    #[test]
    fn take_times_out() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let release = Arc::new(AtomicBool::new(false));
        let (opened_tx, opened_rx) = std::sync::mpsc::channel();
        let pass = {
            let (hoist, release) = (hoist.clone(), release.clone());
            std::thread::spawn(move || {
                let open = hoist.open();
                opened_tx.send(()).unwrap();
                while !release.load(SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                hoist.push(9);
                drop(open);
            })
        };
        opened_rx.recv().unwrap();
        let taken = hoist.take(Duration::from_millis(20));
        assert!(taken.timed_out);
        assert!(taken.items.is_empty());
        assert!(taken.waited >= Duration::from_millis(15));
        release.store(true, SeqCst);
        pass.join().unwrap();
        let taken = hoist.take(Duration::from_secs(5));
        assert_eq!(taken.items, vec![9]);
    }

    #[test]
    fn take_inside_a_pass_does_not_wait_for_itself() {
        let hoist = Hoist::<u32>::new();
        let _open = hoist.open();
        let taken = hoist.take(Duration::from_secs(5));
        assert!(!taken.timed_out);
        assert!(taken.waited < Duration::from_secs(1));
    }

    #[test]
    fn a_detached_pass_is_waited_for_and_ends_elsewhere() {
        let hoist: &'static Hoist<u32> = Box::leak(Box::new(Hoist::new()));
        let open = hoist.open_detached();
        assert_eq!(HELD.get(), 0);
        assert!(hoist.take(Duration::from_millis(10)).timed_out);
        drop(open);
        let open = hoist.open_detached();
        let pass = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            hoist.push(3);
            drop(open);
        });
        let taken = hoist.take(Duration::from_secs(10));
        assert!(!taken.timed_out);
        assert_eq!(taken.items, vec![3]);
        pass.join().unwrap();
        assert_eq!(HELD.get(), 0);
    }

    #[test]
    fn epochs_alternate() {
        let hoist = Arc::new(Hoist::<u32>::new());
        let _ = hoist.take(Duration::ZERO);
        let (opened_tx, opened_rx) = std::sync::mpsc::channel();
        let (end_tx, end_rx) = std::sync::mpsc::channel::<()>();
        let pass = {
            let hoist = hoist.clone();
            std::thread::spawn(move || {
                let open = hoist.open();
                opened_tx.send(()).unwrap();
                end_rx.recv().unwrap();
                drop(open);
            })
        };
        opened_rx.recv().unwrap();
        assert!(hoist.take(Duration::from_millis(10)).timed_out);
        end_tx.send(()).unwrap();
        pass.join().unwrap();
        assert!(!hoist.take(Duration::from_millis(10)).timed_out);
        assert!(!hoist.take(Duration::from_millis(10)).timed_out);
    }
}
