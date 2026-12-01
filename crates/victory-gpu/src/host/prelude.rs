//! Per-submission prelude command allocator, pooled closed prelude command
//! lists, and reusable recording scratch buffers.
//!
//! Previously each [`super::HostList`] kept its own prelude `(allocator, list)`
//! and reset both serially on the submitting thread (~177/frame), allocating
//! temporary vectors and hash maps per list. Sharing one allocator per
//! submission reduces allocator resets from ~177/frame to ~18/frame while
//! keeping preludes pooled across completed submissions
//! (`VICTORY_PRELUDE_POOL=0` disables pooling).

use super::*;
use std::hash::BuildHasherDefault;

/// Allocators and lists kept in pools across submissions.
const ALLOCATOR_CAP: usize = 64;
const LIST_CAP: usize = 256;

/// Pooled `(allocator, created_at_ms)` ready to be reset once per submission.
static ALLOCATORS: Mutex<Vec<(ID3D12CommandAllocator, u64)>> = Mutex::new(Vec::new());

/// Pooled closed command lists ready to be reset onto any submission's prelude allocator.
static LISTS: Mutex<Vec<ID3D12GraphicsCommandList>> = Mutex::new(Vec::new());

/// Live prelude allocators (pooled + in-flight), reported on the memory line.
pub(crate) static PRELUDES_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_POOL").is_none_or(|v| v != "0"))
}

/// Reusable scratch buffers kept on [`super::Batch`] so per-list prelude
/// construction does not heap-allocate four vectors and a hash map per list.
#[derive(Default)]
pub(super) struct PreludeScratch {
    pub(super) syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    pub(super) to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) barriers: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) copying: std::collections::HashMap<usize, u32, BuildHasherDefault<AddressHash>>,
}

impl PreludeScratch {
    pub(super) fn clear(&mut self) {
        self.syncs.clear();
        self.to_copy.clear();
        self.barriers.clear();
        self.aliasing.clear();
        self.copying.clear();
    }

    pub(super) fn clamp(&mut self) {
        self.clear();
        if self.syncs.capacity() > 64 {
            self.syncs.shrink_to(16);
        }
        if self.to_copy.capacity() > 256 {
            self.to_copy.shrink_to(64);
        }
        if self.barriers.capacity() > 512 {
            self.barriers.shrink_to(128);
        }
        if self.aliasing.capacity() > 256 {
            self.aliasing.shrink_to(64);
        }
        if self.copying.capacity() > 512 {
            self.copying.shrink_to(128);
        }
    }
}

/// One prelude `ID3D12CommandAllocator` shared across all prelude command lists
/// recorded for a single GPU submission, returned to pools once the submission's
/// fence completes.
#[derive(Default)]
pub(super) struct SubmissionPreludes {
    // Dropped before `allocator` if ever dropped without pooling.
    lists: Vec<ID3D12GraphicsCommandList>,
    allocator: Option<(ID3D12CommandAllocator, u64)>,
}

// SAFETY: D3D12 command allocators and closed command lists are free-threaded;
// `SubmissionPreludes` is owned solely by one submission and then its `Flight`.
unsafe impl Send for SubmissionPreludes {}

impl SubmissionPreludes {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.lists.is_empty() && self.allocator.is_none()
    }

    /// Records a closed prelude command list onto this submission's shared
    /// prelude allocator using the barriers/copies staged in `scratch`.
    pub(super) fn record(
        &mut self,
        device: &ID3D12Device,
        scratch: &PreludeScratch,
        uploads: &[(crate::texture::PreludeUpload, bool)],
    ) -> Option<ID3D12CommandList> {
        if self.allocator.is_none() {
            let popped = if pool_enabled() {
                ALLOCATORS.lock().unwrap_or_else(|e| e.into_inner()).pop()
            } else {
                None
            };
            self.allocator = Some(match popped {
                Some((mut allocator, mut made)) => {
                    let fresh = super::allocator_refresh(&mut allocator, &mut made, &super::ALLOCATOR_TRIMS[1]);
                    if !fresh {
                        // SAFETY: pulled from completed-submissions pool or freshly swapped.
                        if let Err(e) = unsafe { allocator.Reset() } {
                            fail(format_args!("a submission prelude allocator did not reset ({e})"));
                        }
                    }
                    (allocator, made)
                }
                None => {
                    // SAFETY: plain D3D12 command allocator creation.
                    let made: windows::core::Result<ID3D12CommandAllocator> =
                        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) };
                    super::LISTS[1].fetch_add(1, Ordering::Relaxed);
                    match made {
                        Ok(allocator) => {
                            PRELUDES_ALIVE.fetch_add(1, Ordering::Relaxed);
                            (allocator, now_ms())
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "no host allocator for a prelude");
                            fail(format_args!("no host list for a state prelude"));
                        }
                    }
                }
            });
        }
        let allocator = &self.allocator.as_ref()?.0;
        let pooled_list = if pool_enabled() {
            LISTS.lock().unwrap_or_else(|e| e.into_inner()).pop()
        } else {
            None
        };
        let list: ID3D12GraphicsCommandList = match pooled_list {
            Some(list) => {
                // SAFETY: closed list from completed-submissions pool; `allocator` is reset/fresh.
                if let Err(e) = unsafe { list.Reset(allocator, None) } {
                    fail(format_args!("a host state prelude did not reset ({e})"));
                }
                list
            }
            None => {
                // SAFETY: creates an already-open command list bound to `allocator`.
                let created: windows::core::Result<ID3D12GraphicsCommandList> =
                    unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, None) };
                match created {
                    Ok(list) => list,
                    Err(e) => fail(format_args!("no host list for a state prelude ({e})")),
                }
            }
        };
        // SAFETY: `list` is open; all barriers, twins, and uploads are kept live across submission.
        let recorded = unsafe {
            if !scratch.aliasing.is_empty() {
                list.ResourceBarrier(&scratch.aliasing);
            }
            if !scratch.to_copy.is_empty() {
                list.ResourceBarrier(&scratch.to_copy);
            }
            for (depth, twin, colour) in &scratch.syncs {
                super::record_twin_copy(&list, &depth.texture, twin, *colour);
            }
            for (upload, _) in uploads {
                upload.record(&list);
            }
            if !scratch.barriers.is_empty() {
                list.ResourceBarrier(&scratch.barriers);
            }
            list.Close()
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        let cast = list.cast().ok();
        self.lists.push(list);
        cast
    }
}

impl Drop for SubmissionPreludes {
    fn drop(&mut self) {
        if pool_enabled() {
            if !self.lists.is_empty() {
                let mut pool = LISTS.lock().unwrap_or_else(|e| e.into_inner());
                let room = LIST_CAP.saturating_sub(pool.len());
                pool.extend(self.lists.drain(..room.min(self.lists.len())));
            }
            self.lists.clear();
            if let Some(allocator) = self.allocator.take() {
                let mut pool = ALLOCATORS.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() < ALLOCATOR_CAP {
                    pool.push(allocator);
                } else {
                    drop(pool);
                    PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
                }
            }
        } else {
            self.lists.clear();
            if self.allocator.take().is_some() {
                PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_submission_prelude_records_multiple_lists_and_recycles_cleanly() {
        let Some(host) = super::host() else {
            return;
        };
        let _ = host.log_messages();
        let (Some(tex_a), Some(tex_b)) = (host.uav_buffer(256), host.uav_buffer(256)) else {
            return;
        };

        let mut scratch = PreludeScratch::default();
        let mut sub = SubmissionPreludes::new();

        scratch.barriers.push(super::transition(
            &tex_a,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ));
        let cmd1 = sub.record(&host.device, &scratch, &[]).expect("first prelude list");
        scratch.clear();

        scratch.barriers.push(super::transition(
            &tex_b,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ));
        let cmd2 = sub.record(&host.device, &scratch, &[]).expect("second prelude list");
        scratch.clamp();
        assert_eq!(sub.lists.len(), 2);

        // Execute both prelude lists together on the direct queue and wait cleanly.
        let fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let event = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        unsafe {
            host.queue.ExecuteCommandLists(&[Some(cmd1), Some(cmd2)]);
            host.queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE(event as _)).unwrap();
            windows_sys::Win32::System::Threading::WaitForSingleObject(event, 10_000);
            windows_sys::Win32::Foundation::CloseHandle(event as _);
        }
        drop(sub);

        // Next submission reuses the pooled allocator and closed command lists.
        let mut sub2 = SubmissionPreludes::new();
        scratch.barriers.push(super::transition(
            &tex_a,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COMMON,
        ));
        let cmd3 = sub2.record(&host.device, &scratch, &[]).expect("reused prelude list");
        unsafe {
            host.queue.ExecuteCommandLists(&[Some(cmd3)]);
            let e2 = windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            host.queue.Signal(&fence, 2).unwrap();
            fence.SetEventOnCompletion(2, windows::Win32::Foundation::HANDLE(e2 as _)).unwrap();
            windows_sys::Win32::System::Threading::WaitForSingleObject(e2, 10_000);
            windows_sys::Win32::Foundation::CloseHandle(e2 as _);
        }
        drop(sub2);
        assert_eq!(host.log_messages(), None);
    }
}
