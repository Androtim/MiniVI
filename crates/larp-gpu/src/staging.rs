//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). Idle spares go back after the load
//! ([`Staging::trim`]) or past the warm working set via [`Staging::reclaim_idle`],
//! keeping indices of active pieces stable via `Option` slots.
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
const ARENA_PIECE_MOST: u64 = 4 << 20;
/// Milliseconds an idle spare arena stays warm before [`Staging::trim`] returns it.
const IDLE_MS: u64 = 5_000;

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena<B = ID3D12Resource> {
    buffer: B,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= IDLE_MS
    }
}

/// A user's arenas.
pub(crate) struct Staging {
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let (name, made) = (self.name, self.made);
        let want = |own| Want { len, own, name, made };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            let finished = crate::host::finished();
            let free = self
                .arenas
                .iter()
                .position(|slot| slot.as_ref().is_some_and(|a| a.usage.reusable(finished)));
            let Some(i) = free else {
                return Err(want(false));
            };
            if let Some(a) = &mut self.arenas[i] {
                a.used = 0;
            }
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let fresh = Arena { buffer: made.buffer, data: made.data, used: 0, usage: Usage::default() };
        let idx = insert_arena(&mut self.arenas, fresh);
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            self.current = Some(idx);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current
            .is_some_and(|i| self.arenas[i].as_ref().is_some_and(|a| a.used + piece <= ARENA))
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().expect("current arena slot is populated");
        let at = a.used;
        a.used += piece;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        self.taken_n(arena, 1, number);
    }

    /// `count` coalesced pieces cut from arena `arena` are taken by
    /// submission `number`: decrements `waiting` by `count` so arena reuse
    /// accounting matches every underlying cut.
    pub(crate) fn taken_n(&mut self, arena: Option<usize>, count: u32, number: u64) {
        if let Some(i) = arena
            && let Some(a) = self.arenas.get_mut(i).and_then(Option::as_mut)
        {
            a.usage.waiting = a.usage.waiting.saturating_sub(count);
            a.usage.sent_in = a.usage.sent_in.max(number);
        }
    }

    /// Takes spare arenas no upload has used for a while. Keeps the current
    /// arena ready for the next cut. The caller drops the returned buffers
    /// outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) != self.current && slot.as_mut().is_some_and(|a| a.usage.expired(finished, now)) {
                released.push(slot.take().unwrap().buffer);
            }
        }
        while self.arenas.last().is_some_and(Option::is_none) {
            self.arenas.pop();
        }
        released
    }

    /// Reclaims excess idle 16 MiB upload arenas whose last submission has
    /// finished (`waiting == 0 && sent_in <= finished`), returning the backing
    /// `ID3D12Resource` handles for the caller to drop *outside* the staging
    /// lock. Keeps at most `keep_idle` idle arenas warm (prioritizing `current`).
    pub(crate) fn reclaim_idle(&mut self, finished: u64, keep_idle: usize) -> Vec<ID3D12Resource> {
        reclaim_idle_slots(&mut self.arenas, &mut self.current, finished, keep_idle)
    }
}

/// Inserts `fresh` into the first cleared (`None`) slot if one exists so that
/// slot indices stay bounded after bursts and `Piece::arena` indices remain stable.
fn insert_arena<B>(arenas: &mut Vec<Option<Arena<B>>>, fresh: Arena<B>) -> usize {
    if let Some(i) = arenas.iter().position(Option::is_none) {
        arenas[i] = Some(fresh);
        i
    } else {
        arenas.push(Some(fresh));
        arenas.len() - 1
    }
}

/// Reclaims idle `Arena<B>` slots past `keep_idle`, returning their backing
/// buffers without shifting existing slot indices.
fn reclaim_idle_slots<B>(
    arenas: &mut Vec<Option<Arena<B>>>,
    current: &mut Option<usize>,
    finished: u64,
    keep_idle: usize,
) -> Vec<B> {
    let is_idle = |a: &Arena<B>| a.usage.reusable(finished);
    let mut kept_idle = 0usize;
    if keep_idle > 0
        && let Some(cur) = *current
        && arenas.get(cur).and_then(Option::as_ref).is_some_and(is_idle)
    {
        kept_idle = 1;
    }
    let mut reclaimed = Vec::new();
    for (i, slot) in arenas.iter_mut().enumerate() {
        if *current == Some(i) && keep_idle > 0 {
            continue;
        }
        let Some(a) = slot.as_ref() else {
            continue;
        };
        if !is_idle(a) {
            continue;
        }
        if kept_idle < keep_idle {
            kept_idle += 1;
            continue;
        }
        if let Some(removed) = slot.take() {
            if *current == Some(i) {
                *current = None;
            }
            reclaimed.push(removed.buffer);
        }
    }
    while arenas.last().is_some_and(Option::is_none) {
        arenas.pop();
    }
    reclaimed
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        Some(Made { buffer, data, own: self.own, len: bytes })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_arena(waiting: u32, sent_in: u64, id: u32) -> Arena<u32> {
        Arena { buffer: id, data: std::ptr::null_mut(), used: 0, usage: Usage { waiting, sent_in, idle_since: None } }
    }

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
        assert!(!usage.expired(12, 0));
        assert!(!usage.expired(12, IDLE_MS));
        usage.waiting = 0;
        usage.sent_in = 14;
        assert!(!usage.expired(13, 2 * IDLE_MS));
        let idle_since = 3 * IDLE_MS;
        assert!(!usage.expired(14, idle_since));
        assert!(!usage.expired(14, idle_since + IDLE_MS - 1));
        assert!(usage.expired(14, idle_since + IDLE_MS));
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        let make = || Want { len: ARENA_PIECE_MOST, own: false, name: "test upload", made: |_, _| {} }.make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);
        assert!(staging.arenas[0].is_none());
        staging.taken(active.arena, 9);
        let _ = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(staging.arenas.len(), 2);
        assert_eq!(staging.arenas[1].as_ref().unwrap().usage.sent_in, 9);
    }

    #[test]
    fn reclaim_idle_evicts_excess_finished_arenas_and_preserves_active_indices() {
        let mut arenas = vec![
            Some(dummy_arena(0, 10, 1)),
            Some(dummy_arena(1, 10, 2)), // still has waiting piece
            Some(dummy_arena(0, 11, 3)),
            Some(dummy_arena(0, 20, 4)), // sent_in > finished (15)
            Some(dummy_arena(0, 12, 5)),
        ];
        let mut current = Some(4);

        // Keep 2 idle arenas (current slot 4 counts as 1, slot 0 is 2nd; slot 2 is evicted).
        let evicted = reclaim_idle_slots(&mut arenas, &mut current, 15, 2);
        assert_eq!(evicted, vec![3]);
        assert_eq!(current, Some(4));
        assert!(arenas[1].is_some());
        assert!(arenas[2].is_none());
        assert!(arenas[3].is_some());

        // Inserting a new arena reuses hole at index 2 rather than growing the Vec.
        let reused_idx = insert_arena(&mut arenas, dummy_arena(0, 15, 6));
        assert_eq!(reused_idx, 2);
        assert_eq!(arenas.len(), 5);

        // Under aggressive pressure (keep_idle = 0), all finished idle arenas including current drain
        // and trailing None slots pop cleanly once tail slots are cleared.
        let evicted_all = reclaim_idle_slots(&mut arenas, &mut current, 20, 0);
        assert_eq!(evicted_all, vec![1, 6, 4, 5]);
        assert_eq!(current, None);
        assert_eq!(arenas.len(), 2); // slot 1 (waiting=1) keeps its exact index!
    }
}
