//! A host list's D3D12 command list wrapper with barrier call coalescing.
//!
//! Ported and adapted from `ReTerryDavis/ReVIctory` (`GPL-3.0`,
//! commit `b90eeea4a9ddd03dcb7a797b07094700e606efee`).
//!
//! State transitions and UAV barriers recorded through [`Rec::barriers`] are
//! buffered instead of issuing immediate `ID3D12GraphicsCommandList::ResourceBarrier`
//! calls. They are emitted in order, in a single `ResourceBarrier` call, at the
//! next command recorded on the list (every command goes through [`Rec`]'s
//! `Deref<Target = ID3D12GraphicsCommandList>`).
//!
//! - `VICTORY_JOIN_BARRIERS=0` disables coalescing (default on).
//! - `VICTORY_JOIN_BARRIERS_MORE=0` disables transition folding (`A -> B` then
//!   `B -> C` becoming `A -> C`, and safe round-trips with no work between;
//!   default on when `VICTORY_JOIN_BARRIERS` is on).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether barriers are coalesced (`VICTORY_JOIN_BARRIERS=0` disables; default on).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_BARRIERS") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_BARRIERS").is_none_or(|v| v != "0"))
}

/// Whether consecutive transitions of the same resource are folded
/// (`VICTORY_JOIN_BARRIERS_MORE=0` disables; default on when [`on`] is on).
pub(crate) fn more() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_BARRIERS_MORE") {
        return on && self::on();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_BARRIERS_MORE").is_none_or(|v| v != "0"))
}

/// Barriers held pending emission. Resource pointers are borrowed
/// (`ManuallyDrop`): callers only pass resources that stay alive for the
/// duration of the list recording (textures in `HostList::states`, list-owned
/// scratch/budget buffers, or title resources).
struct Held(Vec<D3D12_RESOURCE_BARRIER>);

// SAFETY: borrowed interface pointers of free-threaded D3D12 objects.
unsafe impl Send for Held {}

/// Since the last frame-rate line: `[asked, emitted, folded]`.
pub(crate) static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether `b` is a UAV barrier already covered by an existing UAV barrier in
/// `held` (either a null full UAV barrier or one naming the same resource).
fn uav_covered(held: &[D3D12_RESOURCE_BARRIER], b: &D3D12_RESOURCE_BARRIER) -> bool {
    if b.Type != D3D12_RESOURCE_BARRIER_TYPE_UAV {
        return false;
    }
    // SAFETY: `Type` checked above.
    let res = unsafe { b.Anonymous.UAV.pResource.as_ref() }
        .map(|r| windows::core::Interface::as_raw(r) as usize);
    held.iter().any(|h| {
        if h.Type != D3D12_RESOURCE_BARRIER_TYPE_UAV {
            return false;
        }
        // SAFETY: `Type` checked above.
        let h_res = unsafe { h.Anonymous.UAV.pResource.as_ref() }
            .map(|r| windows::core::Interface::as_raw(r) as usize);
        h_res.is_none() || (res.is_some() && h_res == res)
    })
}

/// The resource a transition or aliasing barrier names (its raw COM pointer).
fn named(b: &D3D12_RESOURCE_BARRIER) -> Option<usize> {
    // SAFETY: union variant matches `b.Type`; pointer read only.
    unsafe {
        let p: Option<&ID3D12Resource> = match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => b.Anonymous.Transition.pResource.as_ref(),
            D3D12_RESOURCE_BARRIER_TYPE_ALIASING => b.Anonymous.Aliasing.pResourceAfter.as_ref(),
            _ => None,
        };
        p.map(|r| windows::core::Interface::as_raw(r) as usize)
    }
}

/// Read-only resource states where a transition away and back with no work
/// between is a no-op.
const READ_ONLY: i32 = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
    | D3D12_RESOURCE_STATE_INDEX_BUFFER.0
    | D3D12_RESOURCE_STATE_DEPTH_READ.0
    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
    | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
    | D3D12_RESOURCE_STATE_COPY_SOURCE.0
    | D3D12_RESOURCE_STATE_RESOLVE_SOURCE.0;

/// What a round-trip from `state` to another state and back to `state` with no
/// commands between reduces to:
/// - `Some(false)`: no-op (both transitions dropped),
/// - `Some(true)`: a UAV barrier for that resource,
/// - `None`: do not fold (e.g. `COMMON`, `COPY_DEST`, `RESOLVE_DEST`).
fn round_trip(state: D3D12_RESOURCE_STATES) -> Option<bool> {
    let s = state.0;
    if state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        return Some(true);
    }
    if state == D3D12_RESOURCE_STATE_RENDER_TARGET
        || state == D3D12_RESOURCE_STATE_DEPTH_WRITE
        || (s != 0 && s & !READ_ONLY == 0)
    {
        return Some(false);
    }
    None
}

/// Folds a transition barrier `b` into an existing held transition for the same
/// resource and subresource when `held.StateAfter == b.StateBefore`.
/// - `A -> B` + `B -> C` => `A -> C`
/// - `A -> B` + `B -> A` => dropped or UAV barrier per [`round_trip`].
fn fold(held: &mut Vec<D3D12_RESOURCE_BARRIER>, b: &D3D12_RESOURCE_BARRIER) -> bool {
    if b.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION || b.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE {
        return false;
    }
    let Some(resource) = named(b) else {
        return false;
    };
    let mut found = None;
    for (i, h) in held.iter().enumerate() {
        if named(h) == Some(resource) {
            if found.is_some() {
                return false;
            }
            found = Some(i);
        }
    }
    let Some(i) = found else {
        return false;
    };
    let h = &held[i];
    if h.Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION || h.Flags != D3D12_RESOURCE_BARRIER_FLAG_NONE {
        return false;
    }
    // SAFETY: both `h` and `b` are verified transitions.
    let (was, now) = unsafe { (&h.Anonymous.Transition, &b.Anonymous.Transition) };
    if was.Subresource != now.Subresource || was.StateAfter != now.StateBefore {
        return false;
    }
    if was.StateBefore != now.StateAfter {
        let (subresource, from, to) = (was.Subresource, was.StateBefore, now.StateAfter);
        // SAFETY: transition barrier; updating plain state fields only.
        unsafe {
            let t = &mut *held[i].Anonymous.Transition;
            t.Subresource = subresource;
            t.StateBefore = from;
            t.StateAfter = to;
        }
        return true;
    }
    let Some(wait) = round_trip(was.StateBefore) else {
        return false;
    };
    let gone = held.remove(i);
    if wait {
        // SAFETY: transition barrier; copying borrowed pointer (`ManuallyDrop`).
        let pointer: std::mem::ManuallyDrop<Option<ID3D12Resource>> =
            unsafe { std::ptr::read(&gone.Anonymous.Transition.pResource) };
        let covered = held.iter().any(|h| {
            // SAFETY: union variant checked via `h.Type`.
            h.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV
                && unsafe { h.Anonymous.UAV.pResource.as_ref() }
                    .is_none_or(|r| windows::core::Interface::as_raw(r) as usize == resource)
        });
        if !covered {
            held.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: pointer }),
                },
            });
        }
    }
    true
}

/// Merges `barriers` into `held`, invoking `emit` if a resource conflict forces
/// flushing `held` before appending. Returns `(folded_count, emitted_calls)`.
fn enqueue_barriers(
    held: &mut Vec<D3D12_RESOURCE_BARRIER>,
    barriers: &[D3D12_RESOURCE_BARRIER],
    allow_fold: bool,
    mut emit: impl FnMut(&[D3D12_RESOURCE_BARRIER]),
) -> (u64, u64) {
    let mut folded = 0u64;
    let mut emitted = 0u64;
    if barriers.len() <= 64 {
        let mut keep = 0u64;
        for (i, b) in barriers.iter().enumerate() {
            if uav_covered(held, b) || (allow_fold && fold(held, b)) {
                folded += 1;
            } else {
                keep |= 1u64 << i;
            }
        }
        if keep != 0 {
            let conflict = !held.is_empty()
                && barriers.iter().enumerate().any(|(i, b)| {
                    keep & (1u64 << i) != 0
                        && named(b).is_some_and(|r| held.iter().filter_map(named).any(|h| h == r))
                });
            if conflict {
                emit(held);
                emitted += 1;
                held.clear();
            }
            for (i, b) in barriers.iter().enumerate() {
                if keep & (1u64 << i) != 0 && !uav_covered(held, b) {
                    // SAFETY: plain copy of borrowed `ManuallyDrop` descriptors.
                    held.push(unsafe { std::ptr::read(b) });
                }
            }
        }
    } else {
        let mut rest: Vec<&D3D12_RESOURCE_BARRIER> = barriers.iter().collect();
        let before = rest.len();
        rest.retain(|b| !uav_covered(held, b) && !(allow_fold && fold(held, b)));
        folded += (before - rest.len()) as u64;
        if rest
            .iter()
            .filter_map(|b| named(b))
            .any(|r| held.iter().filter_map(named).any(|h| h == r))
        {
            if !held.is_empty() {
                emit(held);
                emitted += 1;
                held.clear();
            }
        }
        for b in rest {
            if !uav_covered(held, b) {
                // SAFETY: plain copy of borrowed `ManuallyDrop` descriptors.
                held.push(unsafe { std::ptr::read(b) });
            }
        }
    }
    (folded, emitted)
}

/// D3D12 graphics command list with deferred barrier coalescing.
pub(crate) struct Rec {
    list: ID3D12GraphicsCommandList,
    any: AtomicBool,
    held: Mutex<Held>,
}

impl Rec {
    pub(crate) fn new(list: ID3D12GraphicsCommandList) -> Self {
        Self {
            list,
            any: AtomicBool::new(false),
            held: Mutex::new(Held(Vec::new())),
        }
    }

    /// Records `barriers` now, or buffers them to coalesce with adjacent
    /// barrier calls until the next command on the list.
    ///
    /// # Safety
    /// Open command list; all referenced resources must remain alive until the
    /// barriers are flushed (at the next command or `Close`).
    pub(crate) unsafe fn barriers(&self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        if barriers.is_empty() {
            return;
        }
        if !on() {
            if self.any.load(Relaxed) {
                self.flush();
            }
            // SAFETY: caller's contract.
            unsafe { self.list.ResourceBarrier(barriers) };
            return;
        }
        let allow_fold = more();
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        let (folded, emitted) = enqueue_barriers(&mut held.0, barriers, allow_fold, |batch| {
            // SAFETY: open list; all resources in `batch` remain alive.
            unsafe { self.list.ResourceBarrier(batch) };
        });
        if folded > 0 {
            STATS[2].fetch_add(folded, Relaxed);
        }
        if emitted > 0 {
            STATS[1].fetch_add(emitted, Relaxed);
        }
        STATS[0].fetch_add(1, Relaxed);
        self.any.store(!held.0.is_empty(), Relaxed);
    }

    /// Emits any buffered barriers immediately in a single `ResourceBarrier` call.
    pub(crate) fn flush(&self) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        self.any.store(false, Relaxed);
        if !held.0.is_empty() {
            // SAFETY: open list; resources in `held` are live for this recording.
            unsafe { self.list.ResourceBarrier(&held.0) };
            held.0.clear();
            STATS[1].fetch_add(1, Relaxed);
        }
    }

    /// Discards any buffered barriers without emitting them (used when
    /// resetting a list that may not have been closed cleanly).
    pub(crate) fn clear_held(&self) {
        if self.any.swap(false, Relaxed) {
            self.held.lock().unwrap_or_else(|e| e.into_inner()).0.clear();
        }
    }
}

impl std::ops::Deref for Rec {
    type Target = ID3D12GraphicsCommandList;

    /// Returns the underlying command list after flushing any buffered barriers.
    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if self.any.load(Relaxed) {
            self.flush();
        }
        &self.list
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_transition(
        tag: usize,
        before: D3D12_RESOURCE_STATES,
        after: D3D12_RESOURCE_STATES,
        subresource: u32,
    ) -> D3D12_RESOURCE_BARRIER {
        // SAFETY: `ID3D12Resource` is a non-null COM pointer wrapper (`ManuallyDrop`
        // prevents any COM Release); used purely as an opaque pointer identity in unit tests.
        let ptr: Option<ID3D12Resource> = unsafe { std::mem::transmute(tag) };
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(ptr),
                    Subresource: subresource,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    }

    fn fake_uav(tag: Option<usize>) -> D3D12_RESOURCE_BARRIER {
        // SAFETY: `ManuallyDrop` ensures no COM AddRef/Release on synthetic pointer tags.
        let ptr: Option<ID3D12Resource> = match tag {
            Some(t) => unsafe { std::mem::transmute(t) },
            None => None,
        };
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(ptr),
                }),
            },
        }
    }

    fn snapshot(barriers: &[D3D12_RESOURCE_BARRIER]) -> Vec<(i32, Option<usize>, i32, i32)> {
        barriers
            .iter()
            .map(|b| unsafe {
                match b.Type {
                    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                        let t = &b.Anonymous.Transition;
                        (
                            b.Type.0,
                            t.pResource.as_ref().map(|r| windows::core::Interface::as_raw(r) as usize),
                            t.StateBefore.0,
                            t.StateAfter.0,
                        )
                    }
                    D3D12_RESOURCE_BARRIER_TYPE_UAV => (
                        b.Type.0,
                        b.Anonymous
                            .UAV
                            .pResource
                            .as_ref()
                            .map(|r| windows::core::Interface::as_raw(r) as usize),
                        0,
                        0,
                    ),
                    _ => (b.Type.0, None, 0, 0),
                }
            })
            .collect()
    }

    #[test]
    fn coalesces_disjoint_barriers_into_single_batch() {
        let mut held = Vec::new();
        let mut emitted = Vec::new();
        let a = fake_transition(
            0x1000,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        );
        let b = fake_transition(
            0x2000,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        );
        let (f1, e1) = enqueue_barriers(&mut held, &[a], true, |batch| emitted.push(batch.len()));
        let (f2, e2) = enqueue_barriers(&mut held, &[b], true, |batch| emitted.push(batch.len()));
        assert_eq!((f1, e1, f2, e2), (0, 0, 0, 0));
        assert!(emitted.is_empty());
        assert_eq!(held.len(), 2);
    }

    #[test]
    fn folds_chained_transitions_and_round_trips() {
        let common = D3D12_RESOURCE_STATE_COMMON;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let depth = D3D12_RESOURCE_STATE_DEPTH_WRITE;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        // A -> B then B -> C folds into A -> C.
        let mut held = vec![fake_transition(0x1000, common, dest, all)];
        assert!(fold(&mut held, &fake_transition(0x1000, dest, srv, all)));
        assert_eq!(
            snapshot(&held),
            vec![(D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0, Some(0x1000), common.0, srv.0)]
        );

        // Depth write -> SRV -> Depth write folds away completely.
        let mut held = vec![
            fake_transition(0x2000, srv, dest, all),
            fake_transition(0x1000, depth, srv, all),
        ];
        assert!(fold(&mut held, &fake_transition(0x1000, srv, depth, all)));
        assert_eq!(held.len(), 1);
        assert_eq!(named(&held[0]), Some(0x2000));

        // UAV -> SRV -> UAV folds into a per-resource UAV barrier.
        let mut held = vec![fake_transition(0x1000, uav, srv, all)];
        assert!(fold(&mut held, &fake_transition(0x1000, srv, uav, all)));
        assert_eq!(
            snapshot(&held),
            vec![(D3D12_RESOURCE_BARRIER_TYPE_UAV.0, Some(0x1000), 0, 0)]
        );
    }

    #[test]
    fn unsafe_round_trips_and_mismatches_flush_instead_of_folding() {
        let common = D3D12_RESOURCE_STATE_COMMON;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        // COMMON -> SRV -> COMMON must not fold away (copy promotion semantics);
        // enqueue_barriers must flush the first before holding the second.
        let mut held = vec![fake_transition(0x1000, common, srv, all)];
        let mut emitted = Vec::new();
        let (folded, em) = enqueue_barriers(
            &mut held,
            &[fake_transition(0x1000, srv, common, all)],
            true,
            |batch| emitted.push(snapshot(batch)),
        );
        assert_eq!((folded, em), (0, 1));
        assert_eq!(emitted.len(), 1);
        assert_eq!(
            emitted[0],
            vec![(D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0, Some(0x1000), common.0, srv.0)]
        );
        assert_eq!(
            snapshot(&held),
            vec![(D3D12_RESOURCE_BARRIER_TYPE_TRANSITION.0, Some(0x1000), srv.0, common.0)]
        );

        // COPY_DEST -> SRV -> COPY_DEST must not fold.
        let mut held = vec![fake_transition(0x1000, dest, srv, all)];
        assert!(!fold(&mut held, &fake_transition(0x1000, srv, dest, all)));

        // Subresource mismatch must not fold.
        let mut held = vec![fake_transition(0x1000, common, srv, all)];
        assert!(!fold(&mut held, &fake_transition(0x1000, srv, dest, 0)));
    }

    #[test]
    fn redundant_uav_barriers_are_deduplicated() {
        let mut held = Vec::new();
        let mut emitted = 0usize;

        // Two identical per-resource UAV barriers coalesce to one.
        let (f1, _) = enqueue_barriers(&mut held, &[fake_uav(Some(0x1000))], true, |_| emitted += 1);
        let (f2, _) = enqueue_barriers(&mut held, &[fake_uav(Some(0x1000))], true, |_| emitted += 1);
        assert_eq!((f1, f2, emitted, held.len()), (0, 1, 0, 1));

        // A full (null) UAV barrier covers subsequent specific and null UAV barriers.
        held.clear();
        let (f1, _) = enqueue_barriers(&mut held, &[fake_uav(None)], true, |_| emitted += 1);
        let (f2, _) = enqueue_barriers(
            &mut held,
            &[fake_uav(Some(0x1000)), fake_uav(None)],
            true,
            |_| emitted += 1,
        );
        assert_eq!((f1, f2, emitted, held.len()), (0, 2, 0, 1));
    }
}
