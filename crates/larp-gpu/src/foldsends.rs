//! `LARP_FOLD_SENDS`: the lists of the layer's own that go to the graphics
//! queue ahead of a graphics-queue title submission (uploads into texture
//! objects, the mip handles' copies, the texture events' uploads, readback
//! objects' bytes up, card copies brought up to date) are held while the
//! submission is prepared and go as its first lists, in the title's
//! ExecuteCommandLists, instead of one call each.
//!
//! On unless set to `0` (the old path: one call per list sent ahead).

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12CommandList;

fn parse(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// `LARP_FOLD_SENDS`, read once.
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse(std::env::var("LARP_FOLD_SENDS").ok().as_deref());
        tracing::info!(
            on,
            "perf: the layer's sends ahead of a submission go in its own call (LARP_FOLD_SENDS)"
        );
        on
    })
}

/// The lists held on one thread while it prepares a submission.
#[derive(Debug)]
pub(crate) struct Holder<T> {
    open: bool,
    lists: Vec<T>,
    /// The signal behind the sends was asked for while lists were held.
    owed: bool,
}

impl<T> Default for Holder<T> {
    fn default() -> Self {
        Self {
            open: false,
            lists: Vec::new(),
            owed: false,
        }
    }
}

impl<T> Holder<T> {
    /// Opens for a submission. What an earlier one left (nothing, unless
    /// its send was skipped) comes back, to go out first, with whether its
    /// signal was owed.
    pub(crate) fn open(&mut self) -> (Vec<T>, bool) {
        let left = self.close();
        self.open = true;
        left
    }

    pub(crate) fn holding(&self) -> bool {
        self.open
    }

    /// Holds `list` if open; else gives it back, to be sent now.
    pub(crate) fn hold(&mut self, list: T) -> Option<T> {
        if self.open {
            self.lists.push(list);
            None
        } else {
            Some(list)
        }
    }

    /// The signal behind the sends: owed if lists are held (true: the
    /// caller does not signal now), else to be signalled now (false).
    pub(crate) fn owe_signal(&mut self) -> bool {
        if self.open && !self.lists.is_empty() {
            self.owed = true;
            true
        } else {
            false
        }
    }

    /// What is held, staying open (an owed signal stays owed): for work
    /// sent to the queue apart from the submission's call.
    pub(crate) fn flush(&mut self) -> Vec<T> {
        std::mem::take(&mut self.lists)
    }

    /// What is held, for the submission's call, and whether the signal is
    /// owed; closed.
    pub(crate) fn close(&mut self) -> (Vec<T>, bool) {
        self.open = false;
        (std::mem::take(&mut self.lists), std::mem::take(&mut self.owed))
    }
}

thread_local! {
    static HELD: RefCell<Holder<ID3D12CommandList>> = RefCell::new(Holder::default());
}

/// Opens this thread's holder for a graphics submission ([`Holder::open`]).
pub(crate) fn open() -> (Vec<ID3D12CommandList>, bool) {
    let out = HELD.with(|h| h.borrow_mut().open());
    if !out.0.is_empty() {
        COUNTS[n::FLUSH_LEFT].fetch_add(1, Relaxed);
        COUNTS[n::FLUSHED].fetch_add(out.0.len() as u64, Relaxed);
    }
    out
}

/// Whether this thread holds the layer's sends ahead.
pub(crate) fn holding() -> bool {
    HELD.with(|h| h.borrow().holding())
}

/// [`Holder::hold`] on this thread.
pub(crate) fn hold(list: ID3D12CommandList) -> Option<ID3D12CommandList> {
    let held = HELD.with(|h| h.borrow_mut().hold(list));
    if held.is_none() {
        COUNTS[n::HELD].fetch_add(1, Relaxed);
    }
    held
}

/// [`Holder::owe_signal`] on this thread.
pub(crate) fn owe_signal() -> bool {
    HELD.with(|h| h.borrow_mut().owe_signal())
}

/// [`Holder::flush`] on this thread; `why` counts it (`n::FLUSH_*`) when
/// something was held.
pub(crate) fn flush(why: usize) -> Vec<ID3D12CommandList> {
    let out = HELD.with(|h| h.borrow_mut().flush());
    if !out.is_empty() {
        COUNTS[why].fetch_add(1, Relaxed);
        COUNTS[n::FLUSHED].fetch_add(out.len() as u64, Relaxed);
    }
    out
}

/// [`Holder::close`] on this thread, for the submission's call.
pub(crate) fn close() -> (Vec<ID3D12CommandList>, bool) {
    let out = HELD.with(|h| h.borrow_mut().close());
    if !out.0.is_empty() {
        COUNTS[n::SUBMISSIONS].fetch_add(1, Relaxed);
        COUNTS[n::FOLDED].fetch_add(out.0.len() as u64, Relaxed);
    }
    out
}

/// Counters, written with the periodic lines when the switch is on.
pub(crate) mod n {
    pub(crate) const HELD: usize = 0;
    pub(crate) const SUBMISSIONS: usize = 1;
    pub(crate) const FOLDED: usize = 2;
    pub(crate) const FLUSHED: usize = 3;
    pub(crate) const FLUSH_TILES: usize = 4;
    pub(crate) const FLUSH_FETCH: usize = 5;
    pub(crate) const FLUSH_OWN: usize = 6;
    pub(crate) const FLUSH_LEFT: usize = 7;
    pub(crate) const COUNT: usize = 8;
}

static COUNTS: [AtomicU64; n::COUNT] = [const { AtomicU64::new(0) }; n::COUNT];

/// The counts since the last line, with the periodic lines (`crate::host`).
pub(crate) fn report() {
    if !on() {
        return;
    }
    static LAST: std::sync::Mutex<[u64; n::COUNT]> = std::sync::Mutex::new([0; n::COUNT]);
    let now: [u64; n::COUNT] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let d: [u64; n::COUNT] = std::array::from_fn(|i| now[i] - last[i]);
    *last = now;
    if d[n::HELD] > 0 {
        tracing::debug!(
            "fold sends: lists held {}, folded {} (over {} submissions), flushed apart {} (tiles {}, fetch {}, own {}, left {})",
            d[n::HELD],
            d[n::FOLDED],
            d[n::SUBMISSIONS],
            d[n::FLUSHED],
            d[n::FLUSH_TILES],
            d[n::FLUSH_FETCH],
            d[n::FLUSH_OWN],
            d[n::FLUSH_LEFT],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses() {
        assert!(parse(None), "on unless set to 0");
        assert!(parse(Some("")));
        assert!(parse(Some("1")));
        assert!(parse(Some("on")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some(" 0 ")));
    }

    #[test]
    fn closed_holder_gives_lists_back() {
        let mut h = Holder::<u32>::default();
        assert!(!h.holding());
        assert_eq!(h.hold(7), Some(7));
        assert!(!h.owe_signal(), "nothing held: the signal is made now");
        assert_eq!(h.close(), (vec![], false));
    }

    #[test]
    fn held_lists_keep_their_order_and_go_with_the_submission() {
        let mut h = Holder::<u32>::default();
        assert_eq!(h.open(), (vec![], false));
        assert!(h.holding());
        assert!(!h.owe_signal(), "nothing held yet: the signal is made now");
        assert_eq!(h.hold(1), None);
        assert_eq!(h.hold(2), None);
        assert!(h.owe_signal());
        assert_eq!(h.hold(3), None);
        assert_eq!(h.close(), (vec![1, 2, 3], true));
        assert!(!h.holding());
        assert_eq!(h.hold(4), Some(4), "closed: sent at once");
    }

    #[test]
    fn a_flush_sends_what_is_held_and_stays_open() {
        let mut h = Holder::<u32>::default();
        h.open();
        h.hold(1);
        assert!(h.owe_signal());
        assert_eq!(h.flush(), vec![1]);
        assert!(h.holding());
        assert_eq!(h.flush(), Vec::<u32>::new());
        h.hold(2);
        assert_eq!(h.close(), (vec![2], true), "the signal stays owed to the submission's call");
    }

    #[test]
    fn opening_returns_what_was_left() {
        let mut h = Holder::<u32>::default();
        h.open();
        h.hold(1);
        h.owe_signal();
        assert_eq!(h.open(), (vec![1], true));
        assert!(h.holding());
        assert_eq!(h.close(), (vec![], false));
    }
}
