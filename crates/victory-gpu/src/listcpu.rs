//! Cuts of the processor time the threads that translate the title's list
//! calls spend on lookups whose answer comes back the same, draw after draw.
//! In a busy crowded area the eight list threads used 281 ms of processor a
//! frame, much of it in short lookups behind locks every one of them takes:
//! the texture made for a view of placed memory (a mutex over the whole table
//! of them), what a descriptor's record names (a lock over every view of the
//! run), the host copy of the memory a buffer view names (another over every
//! title buffer, and one over the windows outside them). Taking a lock shared
//! by all threads writes its cache line, which goes from processor to
//! processor with every read even when nobody writes the table.
//!
//! Each cut has a switch of its own, on unless `0`; diagnostics builds can
//! turn it while the title runs (`VICTORY_AB`). What a cut answers is what
//! the lookup it stands for answers: tests below and in the modules hold that.
//!
//! Measured inside runs
//! (`VICTORY_AB`, 10 s phases in a mixed order in a busy area, drift fitted):
//! the list threads' processor time 16 ms a frame less with the three on 32
//! logical processors (of 255), 14 less held to 12 (of 209).

/// A switch that is on unless its variable is `0` (or `VICTORY_AB` names it:
/// on and off while the title runs).
macro_rules! asked {
    ($name:literal) => {{
        static ASKED: std::sync::OnceLock<Result<bool, u32>> = std::sync::OnceLock::new();
        let asked = ASKED.get_or_init(|| {
            #[cfg(all(windows, feature = "diagnostics"))]
            if let Some(bit) = crate::ab::bit($name) {
                return Err(bit);
            }
            Ok(std::env::var_os($name).is_none_or(|v| v != "0"))
        });
        match *asked {
            Ok(on) => on,
            #[cfg(all(windows, feature = "diagnostics"))]
            Err(bit) => crate::ab::on(bit),
            #[cfg(not(all(windows, feature = "diagnostics")))]
            Err(_) => true,
        }
    }};
}

/// `VICTORY_PLACED_SEEN` (on unless `0`): a thread remembers the textures it
/// was given for views of placed memory (`crate::resource`'s `texture_at`: an
/// address and a resource description) and takes a remembered one without
/// the table of them, which every list thread locked for every such view a
/// draw read (and walked: a B-tree of 64-byte keys). A texture made for a
/// place and a description is kept for the run (the table is only ever added
/// to), so a remembered answer stays the table's.
pub(crate) fn placed_seen() -> bool {
    asked!("VICTORY_PLACED_SEEN")
}

/// `VICTORY_VIEWS_SHARDED` (on unless `0`): the table of every view the title
/// wrote (`crate::descriptor`'s `VIEWS`), which every list thread reads for
/// every slot a draw reads, is read under a lock of the reading thread's own
/// ([`ReadMostly`]) instead of one lock all of them share.
pub(crate) fn views_sharded() -> bool {
    asked!("VICTORY_VIEWS_SHARDED")
}

/// `VICTORY_SHADOW_SHARDED` (on unless `0`): the tables of the host copies of
/// title memory (`crate::shadow`'s `BUFFERS`, the title's buffers, and
/// `LOOSE`, the windows of memory outside them), which every list thread
/// reads for every buffer a draw names, are read as [`views_sharded`] reads
/// the views'.
pub(crate) fn shadow_sharded() -> bool {
    asked!("VICTORY_SHADOW_SHARDED")
}

/// Locks a reader may take ([`ReadMostly`]): one of [`SHARDS`] by its
/// thread, or (the switch off) the whole's, the last.
const SHARDS: usize = 16;
const WHOLE: usize = SHARDS;

/// [`ReadMostly`]s there may be ([`ReadMostly::new`]'s `id`): 0 the views,
/// 1 and 2 the host copies of title memory, 3 and 4 tests'.
const READ_MOSTLY: usize = 5;

/// A lock on a cache line of its own (and its neighbour's: the processor
/// fetches lines in pairs).
#[repr(align(128))]
struct Padded(std::sync::RwLock<()>);

/// Which of [`SHARDS`] this thread reads under.
fn shard() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static MINE: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % SHARDS;
    }
    MINE.with(|m| *m)
}

/// The read lock a thread holds on a [`ReadMostly`] for all the read guards
/// of it the thread holds: taken by the first of them, let go when the last
/// goes (in whatever order they go), and never taken again meanwhile.
struct Held {
    /// The [`ReadMostly`] (its address: its `id` is one by agreement only).
    of: usize,
    /// Its read guards this thread holds.
    guards: u32,
    _lock: std::sync::RwLockReadGuard<'static, ()>,
}

thread_local! {
    /// By [`ReadMostly`] (its `id`): the read lock this thread holds on it.
    static HELD: std::cell::RefCell<[Option<Held>; READ_MOSTLY]> =
        const { std::cell::RefCell::new([const { None }; READ_MOSTLY]) };
}

/// Something read far more often than written, by many threads at once.
/// A reader takes the whole's lock, or with `sharded` (its switch, which
/// may turn while the title runs) the lock of its own thread among
/// [`SHARDS`], each on lines of its own: readers on different processors
/// then write no line another reads. A writer takes every lock in order, so
/// that it is alone whichever lock the readers took. A thread that reads
/// again while it reads takes no lock again: the one its first read took
/// stays held until its last read guard goes, and keeps writers out.
/// (Taking a read lock it holds already would wait behind a writer waiting
/// for that lock, who waits for it: `std`'s `RwLock` lets no new reader
/// past a waiting writer. And a writer waiting between two different
/// locks would wait forever.) Readers and writers exclude each other
/// exactly as with one `RwLock`; unlike it, a thread may read while it
/// reads.
pub(crate) struct ReadMostly<T> {
    locks: [Padded; SHARDS + 1],
    data: std::cell::UnsafeCell<T>,
    sharded: fn() -> bool,
    id: usize,
}

// SAFETY: the data is reached only through the guards, a reader's under a
// lock every writer takes for writing, a writer's under all of them.
unsafe impl<T: Send> Send for ReadMostly<T> {}
// SAFETY: as above; readers on several threads share `&T`.
unsafe impl<T: Send + Sync> Sync for ReadMostly<T> {}

impl<T> ReadMostly<T> {
    /// `id`: a number of its own below [`READ_MOSTLY`].
    pub(crate) const fn new(data: T, sharded: fn() -> bool, id: usize) -> Self {
        assert!(id < READ_MOSTLY);
        Self {
            locks: [const { Padded(std::sync::RwLock::new(())) }; SHARDS + 1],
            data: std::cell::UnsafeCell::new(data),
            sharded,
            id,
        }
    }

    /// Shared access (a lock that excludes writers only). A thread that
    /// holds a read guard of it already is given another at once.
    pub(crate) fn read(&'static self) -> ReadGuard<'static, T> {
        self.reading(|lock| Some(lock.read().unwrap_or_else(|e| e.into_inner())))
            .expect("a read that waits is always given its lock")
    }

    /// [`Self::read`] if no writer holds or waits for the lock it would take
    /// (or this thread holds a read guard of it already).
    pub(crate) fn try_read(&'static self) -> Option<ReadGuard<'static, T>> {
        self.reading(|lock| match lock.try_read() {
            Ok(held) => Some(held),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        })
    }

    /// A read guard: one more of the read this thread holds, or one with
    /// the lock `take` takes, the thread's own (`sharded`) or the whole's,
    /// kept in [`HELD`] for the reads to come while it is held.
    fn reading(
        &'static self,
        take: impl FnOnce(&'static std::sync::RwLock<()>) -> Option<std::sync::RwLockReadGuard<'static, ()>>,
    ) -> Option<ReadGuard<'static, T>> {
        let me = std::ptr::from_ref(self).addr();
        let id = self.id;
        // Some(true): this thread holds a read of it (one guard more);
        // Some(false): none. None: the thread's locals are gone (it is
        // ending) or another table has this `id`: the guard keeps a lock of
        // its own.
        let mine = HELD
            .try_with(|held| match &mut held.borrow_mut()[id] {
                Some(h) if h.of == me => {
                    h.guards += 1;
                    Some(true)
                }
                Some(_) => None,
                None => Some(false),
            })
            .ok()
            .flatten();
        // SAFETY (the data of both guards below): a read lock is held, by
        // this thread's table or by the guard, that every writer takes for
        // writing, until the guard goes.
        if mine == Some(true) {
            return Some(ReadGuard { own: None, id, data: unsafe { &*self.data.get() } });
        }
        let at = if (self.sharded)() { shard() } else { WHOLE };
        let mut own = Some(take(&self.locks[at].0)?);
        if mine == Some(false) {
            let _ = HELD.try_with(|held| {
                let mut held = held.borrow_mut();
                if held[id].is_none() {
                    held[id] = own.take().map(|lock| Held { of: me, guards: 1, _lock: lock });
                }
            });
        }
        Some(ReadGuard { own, id, data: unsafe { &*self.data.get() } })
    }

    /// Sole access.
    pub(crate) fn write(&self) -> WriteGuard<'_, T> {
        let locks = std::array::from_fn(|i| self.locks[i].0.write().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: every lock a reader may take is held for writing.
        WriteGuard { _locks: locks, data: unsafe { &mut *self.data.get() } }
    }

    /// [`Self::write`] if no reader or writer holds any of the locks now.
    pub(crate) fn try_write(&self) -> Option<WriteGuard<'_, T>> {
        let mut blocked = false;
        let held: [Option<std::sync::RwLockWriteGuard<'_, ()>>; SHARDS + 1] = std::array::from_fn(|i| {
            if blocked {
                return None;
            }
            match self.locks[i].0.try_write() {
                Ok(guard) => Some(guard),
                Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => {
                    blocked = true;
                    None
                }
            }
        });
        if blocked {
            // (Those taken are let go as `held` drops.)
            return None;
        }
        let locks = held.map(|guard| guard.expect("every lock was taken"));
        // SAFETY: as in `write`.
        Some(WriteGuard { _locks: locks, data: unsafe { &mut *self.data.get() } })
    }
}

/// [`ReadMostly::read`]'s guard (never sent to another thread: it may be
/// one of the guards its thread's table holds the lock for).
pub(crate) struct ReadGuard<'a, T> {
    /// The lock, when the guard holds one of its own (else [`HELD`] does).
    own: Option<std::sync::RwLockReadGuard<'a, ()>>,
    id: usize,
    data: &'a T,
}

impl<T> Drop for ReadGuard<'_, T> {
    fn drop(&mut self) {
        if self.own.is_some() {
            // (Its lock goes with it.)
            return;
        }
        let id = self.id;
        // The thread's last guard of it lets the lock go, once the table is
        // let be. (While the thread ends its table may be gone already, and
        // the lock with it.)
        let last = HELD.try_with(|held| {
            let mut held = held.borrow_mut();
            let h = held[id].as_mut()?;
            h.guards -= 1;
            if h.guards == 0 { held[id].take() } else { None }
        });
        drop(last);
    }
}

impl<T> std::ops::Deref for ReadGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.data
    }
}

/// [`ReadMostly::write`]'s guard.
pub(crate) struct WriteGuard<'a, T> {
    _locks: [std::sync::RwLockWriteGuard<'a, ()>; SHARDS + 1],
    data: &'a mut T,
}

impl<T> std::ops::Deref for WriteGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.data
    }
}

impl<T> std::ops::DerefMut for WriteGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.data
    }
}

/// A small table a thread keeps of answers by key: one place a key (by its
/// hash), the last answer put there wins. `N` is a power of two.
pub(crate) struct Remembered<K, V, const N: usize> {
    places: Vec<Option<(K, V)>>,
}

impl<K: PartialEq + Copy, V: Copy, const N: usize> Remembered<K, V, N> {
    pub(crate) const fn new() -> Self {
        Self { places: Vec::new() }
    }

    /// The answer kept for `key` (whose hash is `hash`), if any.
    #[inline]
    pub(crate) fn get(&self, hash: u64, key: &K) -> Option<V> {
        match self.places.get(Self::at(hash))? {
            Some((k, v)) if k == key => Some(*v),
            _ => None,
        }
    }

    /// Keeps `value` for `key`.
    pub(crate) fn put(&mut self, hash: u64, key: K, value: V) {
        if self.places.is_empty() {
            self.places.resize_with(N, || None);
        }
        let at = Self::at(hash);
        self.places[at] = Some((key, value));
    }

    #[inline]
    fn at(hash: u64) -> usize {
        (hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as usize & (N - 1)
    }
}

/// A hash of words, for [`Remembered`]: two multiplications a word.
#[inline]
pub(crate) fn hash_words(seed: u64, words: &[u32]) -> u64 {
    let mut h = seed ^ 0x243F_6A88_85A3_08D3;
    for &w in words {
        h = (h ^ u64::from(w)).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(23);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn a_remembered_answer_is_the_one_put_for_that_key() {
        let mut r: Remembered<(u64, [u32; 14]), usize, 64> = Remembered::new();
        let key = (0x10_0000, [3; 14]);
        let h = hash_words(key.0, &key.1);
        assert_eq!(r.get(h, &key), None);
        r.put(h, key, 7);
        assert_eq!(r.get(h, &key), Some(7));
        // Another key that lands on the same place is not given its answer.
        let other = (0x20_0000, [3; 14]);
        assert_eq!(r.get(h, &other), None);
        // Keys that differ in one word never share an answer.
        for i in 0..14 {
            let mut k = key;
            k.1[i] ^= 1;
            assert_eq!(r.get(hash_words(k.0, &k.1), &k), None);
        }
    }

    /// Writers keep two words equal; readers, some under the whole's lock and
    /// some under their own while the switch turns on and off, never see
    /// them differ, and every write lands; `try_write` and `try_read` give
    /// way to a holder and take the lock once it is free.
    #[test]
    fn readers_never_see_a_write_half_done_whichever_lock_they_take() {
        use std::sync::atomic::AtomicBool;
        static SHARDED: AtomicBool = AtomicBool::new(false);
        fn sharded() -> bool {
            SHARDED.load(Relaxed)
        }
        static PAIR: ReadMostly<(u64, u64)> = ReadMostly::new((0, 0), sharded, 3);
        const WRITES: u64 = 20_000;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            let turner = stop.clone();
            s.spawn(move || {
                while !turner.load(Relaxed) {
                    SHARDED.fetch_xor(true, Relaxed);
                    std::thread::yield_now();
                }
            });
            let mut readers = Vec::new();
            for _ in 0..6 {
                let stop = stop.clone();
                readers.push(s.spawn(move || {
                    let mut looks = 0u64;
                    while !stop.load(Relaxed) {
                        let pair = PAIR.read();
                        assert_eq!(pair.0, pair.1, "a write seen half done");
                        // Read again while reading: no lock taken again, so
                        // no wait behind a writer waiting for the one held.
                        let again = PAIR.read();
                        assert_eq!(again.0, pair.0);
                        looks += 1;
                    }
                    looks
                }));
            }
            let writers: Vec<_> = (0..2)
                .map(|_| {
                    s.spawn(|| {
                        for _ in 0..WRITES {
                            let mut pair = PAIR.write();
                            pair.0 += 1;
                            std::hint::spin_loop();
                            pair.1 += 1;
                        }
                    })
                })
                .collect();
            for w in writers {
                w.join().unwrap();
            }
            stop.store(true, Relaxed);
            for r in readers {
                assert!(r.join().unwrap() > 0);
            }
        });
        let pair = PAIR.read();
        assert_eq!(*pair, (2 * WRITES, 2 * WRITES));
        assert!(PAIR.try_write().is_none(), "a reader holds it");
        drop(pair);
        let mut pair = PAIR.try_write().expect("nobody holds it");
        pair.0 += 1;
        pair.1 += 1;
        assert!(std::thread::scope(|s| s.spawn(|| PAIR.try_read().is_none()).join().unwrap()), "a writer holds it");
        drop(pair);
        assert_eq!(*PAIR.try_read().expect("nobody holds it"), (2 * WRITES + 1, 2 * WRITES + 1));
    }

    /// A thread that reads again while it reads, with a writer waiting for
    /// the lock it holds, reads at once (taking that lock again would wait
    /// behind the writer, who waits for the thread); its guards let go in
    /// either order, the writer then writes. The threads are not scoped: if
    /// the read waited they would never end, and the test must.
    #[test]
    fn a_thread_reads_again_past_a_writer_waiting_for_it() {
        fn whole() -> bool {
            false
        }
        static ONE: ReadMostly<u64> = ReadMostly::new(0, whole, 4);
        let (said, heard) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let first = ONE.read();
            let writer = std::thread::spawn(|| *ONE.write() += 1);
            // (Time for the writer to come to the lock held and wait.)
            std::thread::sleep(std::time::Duration::from_millis(200));
            let again = ONE.read();
            let _ = said.send(*again == *first && ONE.try_read().is_some());
            drop(first);
            assert_eq!(*again, 0, "no write while a guard is held");
            drop(again);
            writer.join().unwrap();
            let _ = said.send(*ONE.read() == 1);
        });
        let wait = std::time::Duration::from_secs(20);
        assert_eq!(heard.recv_timeout(wait), Ok(true), "the second read waited behind the writer");
        assert_eq!(heard.recv_timeout(wait), Ok(true), "the writer did not write once the reads were done");
    }
}
