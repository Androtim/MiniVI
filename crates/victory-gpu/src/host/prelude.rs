//! Parallel planning and recording of per-list D3D12 prelude state barriers and uploads.
//!
//! Shared prelude pooling (`VICTORY_PRELUDE_SHARED`) adapted from
//! `ReZOnGithub/VIctory-lap@133b952` (GPL-3.0).

use super::*;

static PRELUDES: Mutex<Vec<(Prelude, u64)>> = Mutex::new(Vec::new());

/// The most preludes [`PRELUDES`] keeps (tighter on `<= 18 GiB` RAM hosts).
const PRELUDES_KEPT: usize = 256;
const PRELUDES_KEPT_TINY: usize = 64;

fn preludes_kept() -> usize {
    if crate::residency::tiny_host_ram() {
        PRELUDES_KEPT_TINY
    } else {
        PRELUDES_KEPT
    }
}

fn prelude_pressure_keep(critical: bool) -> usize {
    if critical { 0 } else { 16 }
}

/// Drops excess idle prelude command allocators/lists under host RAM pressure
/// and releases them off-thread via [`drop_aside`].
pub(crate) fn trim_preludes_on_pressure(critical: bool) {
    let keep = prelude_pressure_keep(critical);
    let dropped: Vec<(Prelude, u64)> = {
        let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        let excess = kept.len().saturating_sub(keep);
        if excess == 0 {
            return;
        }
        kept.drain(..excess).collect()
    };
    let n = dropped.len() as u64;
    PRELUDES_ALIVE.fetch_sub(n, Ordering::Relaxed);
    PRELUDES_GONE.fetch_add(n, Ordering::Relaxed);
    drop_aside(dropped);
}

pub(super) fn prelude_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_PRELUDE_POOL").is_none_or(|v| v != "0")
            && std::env::var_os("VICTORY_PRELUDE_SHARED").is_none_or(|v| v != "0")
    })
}

/// Preludes alive (held by a list or kept), for the memory line.
pub(crate) static PRELUDES_ALIVE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Preludes taken from [`PRELUDES`] (shared pool hits) since the start.
pub(crate) static PRELUDES_TAKEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Preludes dropped (let go) since the start.
pub(crate) static PRELUDES_GONE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// How many preludes wait in [`PRELUDES`] to be reused.
pub(crate) fn preludes_spare() -> usize {
    PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Pops a reusable prelude from [`PRELUDES`] if pooling is enabled.
pub(super) fn take_prelude_from_pool() -> Option<(Prelude, u64)> {
    if !prelude_pool() {
        return None;
    }
    let taken = PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).pop();
    if taken.is_some() {
        PRELUDES_TAKEN.fetch_add(1, Ordering::Relaxed);
    }
    taken
}

/// Takes a prelude from [`PRELUDES`] or creates a fresh one on `host`.
pub(super) fn take_prelude(host: &Host) -> Option<(Prelude, u64)> {
    take_prelude_from_pool().or_else(|| host.make_prelude().map(|p| (p, now_ms())))
}

/// Returns a single prelude back to [`PRELUDES`] (or drops overflow outside the lock).
pub(super) fn give_prelude_one(prelude: (Prelude, u64)) {
    if !prelude_pool() {
        drop(prelude);
        PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        PRELUDES_GONE.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let cap = if crate::residency::pressured() {
        prelude_pressure_keep(crate::residency::critical_commit())
    } else {
        preludes_kept()
    };
    let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
    if kept.len() < cap {
        kept.push(prelude);
    } else {
        drop(kept);
        drop(prelude);
        PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        PRELUDES_GONE.fetch_add(1, Ordering::Relaxed);
    }
}

/// Owns pooled barrier preludes across an in-flight GPU submission so their
/// command allocators remain alive until the fence finishes, and guarantees
/// [`PRELUDES_ALIVE`]/[`PRELUDES_GONE`] accounting if dropped early.
#[derive(Default)]
pub(super) struct PooledPreludes(pub(super) Vec<(Prelude, u64)>);

impl PooledPreludes {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn push(&mut self, item: (Prelude, u64)) {
        self.0.push(item);
    }
}

impl Drop for PooledPreludes {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let n = self.0.len() as u64;
            PRELUDES_ALIVE.fetch_sub(n, Ordering::Relaxed);
            PRELUDES_GONE.fetch_add(n, Ordering::Relaxed);
        }
    }
}

/// Returns barrier preludes after their GPU submission has completed.
pub(super) fn give_preludes(mut list: PooledPreludes) {
    for prelude in std::mem::take(&mut list.0) {
        give_prelude_one(prelude);
    }
}

fn parse_parallel_preludes(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| v.trim() != "0")
}

/// Whether distinct `HostList` prelude command lists are recorded in parallel
/// on `victory-under` workers (`VICTORY_PARALLEL_PRELUDES=0` disables).
fn parallel_preludes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_PARALLEL_PRELUDES").ok();
        parse_parallel_preludes(raw.as_deref())
    })
}

/// Sequentially planned resource transitions and deferred upload records ready for
/// [`HostList::record_prelude`].
pub(crate) struct PreludePlan {
    aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    pub(crate) syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    uploads: Vec<(crate::texture::PreludeUpload, crate::texture::StagedCpu, bool)>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

// SAFETY: All D3D12 resources referenced by barriers stay alive via `syncs`, `uploads`,
// and `HostList::states` during scoped submission recording; distinct lists record independently.
unsafe impl Send for PreludePlan {}
// SAFETY: `record_prelude` only takes shared `&PreludePlan` slices and independent list locks.
unsafe impl Sync for PreludePlan {}

impl HostList {
    /// Plans resource state transitions and depth-twin / upload copies ahead of
    /// [`HostList::record_prelude`], returning `None` when the list needs no prelude.
    pub(crate) fn plan_prelude(&self, uploads: Vec<(crate::texture::PreludeUpload, crate::texture::StagedCpu, bool)>) -> Option<PreludePlan> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // Any depth+UAV texture written by this list before its twin existed
        // (and not later consumed in `self.twins`) may have materialized a twin
        // on another thread or list; mark bit 1 so subsequent lists sync `depth -> twin`.
        let pending = self.pending_depth_writes.lock().unwrap_or_else(|e| e.into_inner());
        for slot in pending.values() {
            if let Some(twin) = slot.existing_twin() {
                twin.behind.fetch_or(2, Ordering::Relaxed);
            }
        }
        drop(pending);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(&texture.texture, host_state(real), host_state(state)));
                    if !states.contains_key(&key) {
                        barriers.push(transition(&texture.texture, host_state(state), host_state(real)));
                    }
                }
            }
        }
        // The uploads decided at submission: each host copy to the copy
        // destination state, and from there to the state the list starts
        // with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        for (upload, _, first_upload) in &uploads {
            let copy = &upload.copy;
            let key = std::sync::Arc::as_ptr(copy) as usize;
            // A texture cut from a block may lie where another did: what the
            // card holds of that one is done with before the first upload
            // into this one.
            if crate::pool::on() && *first_upload {
                aliasing.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: a borrowed pointer the barrier never releases.
                            pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                        }),
                    },
                });
            }
            let real = copying
                .get(&key)
                .copied()
                .unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
            if real != COPY_DEST {
                to_copy.push(transition(&copy.texture, host_state(real), host_state(COPY_DEST)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&copy.texture, host_state(COPY_DEST), host_state(real)));
                }
            }
            copying.insert(key, COPY_DEST);
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first).then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        if barriers.is_empty() && syncs.is_empty() && uploads.is_empty() {
            return None;
        }
        Some(PreludePlan {
            aliasing,
            to_copy,
            syncs,
            uploads,
            barriers,
        })
    }

    /// Records the command list for a [`PreludePlan`] produced by [`HostList::plan_prelude`].
    pub(super) fn record_prelude(&self, plan: &PreludePlan) -> Option<ID3D12CommandList> {
        let mut held = self.prelude.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_none() {
            *held = take_prelude_from_pool().or_else(|| host().and_then(|h| h.make_prelude()).map(|p| (p, now_ms())));
        }
        let Some(((allocator, list), made)) = held.as_mut() else {
            fail(format_args!("no host list for a state prelude"));
        };
        // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew here,
        // before the prelude records again; memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
        let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[1]);
        let (allocator, list) = (&*allocator, &*list);
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live. A fresh allocator is new and empty.
        let recorded = unsafe {
            (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                list.Reset(allocator, None)?;
                if !plan.aliasing.is_empty() {
                    list.ResourceBarrier(&plan.aliasing);
                }
                if !plan.to_copy.is_empty() {
                    list.ResourceBarrier(&plan.to_copy);
                }
                for (depth, twin, colour) in &plan.syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                for (upload, cpu, _) in &plan.uploads {
                    upload.record_with(list, cpu);
                }
                if !plan.barriers.is_empty() {
                    list.ResourceBarrier(&plan.barriers);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }
}

/// Records all planned preludes into `lists`, running in parallel on `victory-under`
/// whenever every planned prelude targets a distinct `HostList`.
pub(super) fn record_all(lists: &mut [Option<ID3D12CommandList>], prelude_jobs: Vec<(usize, usize, PreludePlan)>) {
    if prelude_jobs.is_empty() {
        return;
    }
    let distinct = parallel_preludes()
        && prelude_jobs.len() >= 2
        && prelude_jobs
            .iter()
            .enumerate()
            .all(|(i, &(_, pa, _))| prelude_jobs[i + 1..].iter().all(|&(_, pb, _)| pb != pa));
    if distinct {
        struct SendCmd(Option<ID3D12CommandList>);
        // SAFETY: D3D12 command lists are free-threaded COM objects transferred after recording completes.
        unsafe impl Send for SendCmd {}
        let recorded: Vec<Mutex<SendCmd>> = (0..prelude_jobs.len()).map(|_| Mutex::new(SendCmd(None))).collect();
        crate::land::each_under(prelude_jobs.len(), &|i| {
            let (_, list_ptr, ref plan) = prelude_jobs[i];
            // SAFETY: `runs` borrows every list for this scoped call; `distinct` guarantees
            // each worker accesses a separate `HostList`.
            let list = unsafe { &*(list_ptr as *const HostList) };
            if let Some(cmd) = list.record_prelude(plan) {
                recorded[i].lock().unwrap_or_else(|e| e.into_inner()).0 = Some(cmd);
            }
        });
        for ((slot, _, _), cmd) in prelude_jobs.into_iter().zip(recorded) {
            lists[slot] = cmd.into_inner().unwrap_or_else(|e| e.into_inner()).0;
        }
    } else {
        for (slot, list_ptr, plan) in prelude_jobs {
            // SAFETY: `list_ptr` came from `runs` above and stays live for this call.
            let list = unsafe { &*(list_ptr as *const HostList) };
            lists[slot] = list.record_prelude(&plan);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse_parallel_preludes_defaults_on() {
        assert!(super::parse_parallel_preludes(None));
        assert!(super::parse_parallel_preludes(Some("")));
        assert!(super::parse_parallel_preludes(Some("1")));
        assert!(!super::parse_parallel_preludes(Some("0")));
        assert!(!super::parse_parallel_preludes(Some(" 0 ")));
    }

    #[test]
    fn pooled_preludes_early_drop_updates_alive_and_gone_counts() {
        use std::sync::atomic::Ordering;
        let Some(host) = super::super::host() else {
            return;
        };
        let Some(prelude) = super::take_prelude(host) else {
            return;
        };
        let alive_before = super::PRELUDES_ALIVE.load(Ordering::Relaxed);
        let gone_before = super::PRELUDES_GONE.load(Ordering::Relaxed);
        let mut owned = super::PooledPreludes::default();
        assert!(owned.is_empty());
        owned.push(prelude);
        assert!(!owned.is_empty());
        drop(owned);
        assert_eq!(
            super::PRELUDES_ALIVE.load(Ordering::Relaxed) + 1,
            alive_before
        );
        assert_eq!(
            super::PRELUDES_GONE.load(Ordering::Relaxed),
            gone_before + 1
        );
    }
}
