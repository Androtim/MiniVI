//! Single-call submission of joined flight parts (`VICTORY_PARTS_ONE_CALL`).
//!
//! When enabled and the device supports D3D12 Enhanced Barriers, interior part
//! boundaries within an ahead submission are separated by pooled global-barrier
//! command lists so all parts run in one `ExecuteCommandLists` call without
//! inter-call GPU queue idle gaps.
//!
//! Adapted from `lobomfz/VIctory-xmem` PR #330 (`294219a`, `d192205`, GPL-3.0).

use super::*;

/// Whether joined parts of a submission go to the queue in one
/// `ExecuteCommandLists` call separated by pooled enhanced global-barrier
/// command lists (`VICTORY_PARTS_ONE_CALL=1`; off by default). Requires
/// D3D12 Enhanced Barriers (`place::enhanced_barriers`).
fn parts_in_one_call() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("VICTORY_PARTS_ONE_CALL");
        let on = asked && host().is_some_and(place::enhanced_barriers);
        if asked {
            tracing::info!(
                on,
                "joined parts of submissions go to the queue in one call with global barriers \
                 (VICTORY_PARTS_ONE_CALL; requires enhanced barriers)"
            );
        }
        on
    })
}

/// Since the last frame-rate line, for ahead submissions: `ExecuteCommandLists`
/// calls made, joined-part cut boundaries inside a submission, and boundaries
/// merged into one call behind a barrier ([`parts_in_one_call`]).
static PART_CALLS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];
const CALLS_MADE: usize = 0;
const CALLS_CUTS: usize = 1;
const CALLS_BEHIND: usize = 2;

/// Unique interior cut positions in `len` command lists where a barrier goes
/// between parts (strictly `0 < c < len`, sorted and deduplicated).
fn barriers_at(len: usize, cuts: &[usize]) -> Vec<usize> {
    let mut at: Vec<usize> = cuts.iter().copied().filter(|&c| c > 0 && c < len).collect();
    at.sort_unstable();
    at.dedup();
    at
}

/// Returns `lists` with `barrier()` inserted immediately before each index in
/// `at` (strictly increasing indices `< lists.len()`).
fn with_barriers<T>(lists: Vec<T>, at: &[usize], mut barrier: impl FnMut() -> T) -> Vec<T> {
    let mut out = Vec::with_capacity(lists.len() + at.len());
    let mut next = at.iter().peekable();
    for (i, list) in lists.into_iter().enumerate() {
        while next.next_if(|&&c| c == i).is_some() {
            out.push(barrier());
        }
        out.push(list);
    }
    out
}

/// Emits the per-frame ahead submission queue-call summary for [`super::late_line`].
pub(super) fn parts_line(frames: f64, submissions: f64) {
    let [calls, cuts, behind] = [CALLS_MADE, CALLS_CUTS, CALLS_BEHIND]
        .map(|i| PART_CALLS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if calls > 0.0 || parts_in_one_call() {
        tracing::info!(
            "calls to the queue per frame by submissions sent ahead: {calls:.1} ({submissions:.1} submissions, \
             {cuts:.1} joined parts begin inside one, {behind:.1} sent behind a barrier; VICTORY_PARTS_ONE_CALL {})",
            if parts_in_one_call() { "on" } else { "off" },
        );
    }
}

impl Host {
    /// Records pooled global enhanced-barrier command lists before each interior
    /// part cut in `at` when `VICTORY_PARTS_ONE_CALL=1`, returning `Ok(merged)`
    /// on success or `Err(lists)` to fall back to separate `ExecuteCommandLists` calls.
    fn parts_in_one(
        &self,
        lists: Vec<Option<ID3D12CommandList>>,
        at: &[usize],
        barriers_out: &mut PooledPreludes,
    ) -> Result<Vec<Option<ID3D12CommandList>>, Vec<Option<ID3D12CommandList>>> {
        if !place::enhanced_barriers(self) {
            return Err(lists);
        }
        let mut barrier_lists = Vec::with_capacity(at.len());
        let rollback = |out: &mut PooledPreludes| give_preludes(std::mem::take(out));
        for _ in at {
            let Some((mut prelude, mut made)) = take_prelude(self) else {
                rollback(barriers_out);
                return Err(lists);
            };
            if prelude.1.cast::<ID3D12GraphicsCommandList7>().is_err() {
                barriers_out.push((prelude, made));
                rollback(barriers_out);
                return Err(lists);
            }
            let fresh = allocator_refresh(&mut prelude.0, &mut made, &ALLOCATOR_TRIMS[1]);
            // SAFETY: a pooled list the card is done with; its allocator is reset or fresh.
            let recorded = unsafe {
                (if fresh { Ok(()) } else { prelude.0.Reset() }).and_then(|()| {
                    prelude.1.Reset(&prelude.0, None)?;
                    place::wait_for_all(self, &prelude.1);
                    prelude.1.Close()
                })
            };
            let list = prelude.1.cast::<ID3D12CommandList>().ok();
            match (recorded, list) {
                (Ok(()), Some(list)) => {
                    barriers_out.push((prelude, made));
                    barrier_lists.push(list);
                }
                (Err(e), _) => {
                    drop(prelude);
                    PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
                    PRELUDES_GONE.fetch_add(1, Ordering::Relaxed);
                    rollback(barriers_out);
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = %e,
                            "a barrier between joined parts did not record: they go in calls of their own"
                        );
                    });
                    return Err(lists);
                }
                (Ok(()), None) => {
                    barriers_out.push((prelude, made));
                    rollback(barriers_out);
                    return Err(lists);
                }
            }
        }
        let mut iter = barrier_lists.into_iter();
        Ok(with_barriers(lists, at, || iter.next()))
    }

    pub(super) fn prepare_part_barriers(
        &self,
        lists: Vec<Option<ID3D12CommandList>>,
        cuts: &[usize],
        barriers: &mut PooledPreludes,
    ) -> (
        Result<Vec<Option<ID3D12CommandList>>, Vec<Option<ID3D12CommandList>>>,
        usize,
    ) {
        let inside = barriers_at(lists.len(), cuts);
        let inside_len = inside.len();
        PART_CALLS[CALLS_CUTS].fetch_add(inside_len as u64, Ordering::Relaxed);
        let prepared = if !inside.is_empty() && parts_in_one_call() {
            self.parts_in_one(lists, &inside, barriers)
        } else {
            Err(lists)
        };
        (prepared, inside_len)
    }

    /// Executes `prepared` either in one `ExecuteCommandLists` call (`Ok`, with
    /// global barriers separating joined parts) or one call per cut (`Err`).
    ///
    /// # Safety
    /// All command lists in `prepared` must be closed and valid for `self.queue`.
    pub(super) unsafe fn execute_part_lists(
        &self,
        prepared: &Result<Vec<Option<ID3D12CommandList>>, Vec<Option<ID3D12CommandList>>>,
        cuts: &[usize],
        inside_len: usize,
    ) {
        // SAFETY: caller guarantees closed command lists on `self.queue`.
        unsafe {
            match prepared {
                Ok(one) => {
                    PART_CALLS[CALLS_MADE].fetch_add(1, Ordering::Relaxed);
                    PART_CALLS[CALLS_BEHIND].fetch_add(inside_len as u64, Ordering::Relaxed);
                    before_send(&self.queue);
                    self.queue.ExecuteCommandLists(one);
                }
                Err(lists) => {
                    let mut from = 0;
                    for to in cuts.iter().copied().chain([lists.len()]) {
                        PART_CALLS[CALLS_MADE].fetch_add(1, Ordering::Relaxed);
                        before_send(&self.queue);
                        self.queue.ExecuteCommandLists(&lists[from..to]);
                        from = to;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod part_call_tests {
    use super::{barriers_at, with_barriers};

    #[test]
    fn barriers_go_between_parts_only() {
        assert_eq!(barriers_at(10, &[3, 7]), [3, 7]);
        assert_eq!(barriers_at(10, &[0, 3, 3, 10]), [3]);
        assert_eq!(barriers_at(10, &[]), [] as [usize; 0]);
        assert_eq!(barriers_at(0, &[0]), [] as [usize; 0]);
        assert_eq!(barriers_at(4, &[2, 1]), [1, 2]);
    }

    #[test]
    fn barriers_stand_in_front_of_each_part() {
        let lists: Vec<String> = (0..6).map(|i| i.to_string()).collect();
        let mut made = 0;
        let out = with_barriers(lists.clone(), &barriers_at(6, &[2, 5, 5]), || {
            made += 1;
            format!("b{made}")
        });
        assert_eq!(out, ["0", "1", "b1", "2", "3", "4", "b2", "5"]);
        assert_eq!(with_barriers(lists.clone(), &[], || unreachable!()), lists);
        let calls: Vec<String> = out.into_iter().filter(|l| !l.starts_with('b')).collect();
        assert_eq!(calls, lists);
    }

    #[cfg(windows)]
    #[test]
    fn parts_in_one_call_run_in_order_on_the_card() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
        use windows::core::Interface;
        let Some(host) = super::host() else {
            return;
        };
        if !super::place::enhanced_barriers(host) {
            return;
        }
        let _ = host.log_messages();
        const BYTES: usize = 1 << 20;
        let made: Option<Vec<_>> = (0..4).map(|_| host.shared_buffer(BYTES as u64)).collect();
        let Some(buffers) = made else {
            return;
        };
        let pattern: Vec<u8> = (0..BYTES).map(|i| (i * 7 + i / 4096) as u8).collect();
        // SAFETY: mapped host buffers of `BYTES` each.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), buffers[0].1, BYTES);
            for (_, at) in &buffers[1..] {
                std::ptr::write_bytes(*at, 0, BYTES);
            }
        }
        let made: windows::core::Result<Vec<_>> = (0..3).map(|_| host.new_list()).collect();
        let Ok(parts) = made else {
            return;
        };
        for (i, part) in parts.iter().enumerate() {
            // SAFETY: open lists; buffers of `BYTES` each, common, promoted for copies.
            unsafe {
                part.list
                    .CopyBufferRegion(&buffers[i + 1].0, 0, &buffers[i].0, 0, BYTES as u64);
            }
            part.close();
        }
        let lists: Vec<Option<ID3D12CommandList>> = parts.iter().map(|p| p.list.cast().ok()).collect();
        let mut barriers = super::PooledPreludes::default();
        let at = super::barriers_at(lists.len(), &[1, 2]);
        let Ok(one) = host.parts_in_one(lists, &at, &mut barriers) else {
            panic!("no barrier lists were made");
        };
        assert_eq!((one.len(), barriers.0.len()), (5, 2));
        // SAFETY: closed lists; a fence and an event of our own.
        unsafe {
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            host.queue.ExecuteCommandLists(&one);
            host.queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            WaitForSingleObject(event, INFINITE);
            let _ = windows::Win32::Foundation::CloseHandle(event);
            assert!(host.device.GetDeviceRemovedReason().is_ok());
            let out = std::slice::from_raw_parts(buffers[3].1, BYTES);
            assert!(out == &pattern[..], "the last part saw what the first wrote");
        }
        assert_eq!(host.log_messages(), None, "D3D12 debug layer clean");
        super::give_preludes(barriers);
        parts.iter().for_each(|p| p.reset());
    }
}
