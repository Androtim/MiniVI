//! Reserved (tiled) raw-UAV buffer allocation and incremental 64 KiB tile
//! mapping for unified BVH arena pools (`VICTORY_BVH_ONE_ARENA`).

use std::sync::Mutex;
use std::sync::atomic::Ordering;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::{Host, MADE, not_resident, resident};

impl Host {
    /// Creates a reserved (tiled) raw-UAV buffer of `size` bytes (multiple of
    /// 64 KiB) whose tiles are backed incrementally via [`Host::map_buffer_tiles`].
    pub(crate) fn reserved_uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query on a live device.
        let ok = unsafe {
            self.device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut opts).cast(), std::mem::size_of_val(&opts) as u32)
                .is_ok()
        };
        if !ok || opts.TiledResourcesTier == D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 65536,
            Width: size.max(65536),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain reserved buffer creation on a live device.
        match unsafe { self.device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) } {
            Ok(()) => {
                #[cfg(feature = "diagnostics")]
                if let Some(b) = &buffer {
                    crate::book::made(b, || "a reserved unordered access buffer".into());
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no reserved unordered-access buffer");
                None
            }
        }
    }

    /// Allocates a `size`-byte default buffer heap, makes it resident, maps it
    /// into `[offset, offset + size)` of the reserved buffer `buffer`, and
    /// waits on a fence so every queue sees the tile mapping immediately.
    pub(crate) fn map_buffer_tiles(&self, buffer: &ID3D12Resource, offset: u64, size: u64) -> Option<ID3D12Heap> {
        const TILE: u64 = 65536;
        debug_assert!(offset.is_multiple_of(TILE) && size.is_multiple_of(TILE) && size > 0);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: TILE,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation on a live device.
        if let Err(e) = unsafe { self.device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, size, "no heap for reserved arena tiles");
            return None;
        }
        let heap = heap?;
        if let Err(e) = resident(&self.device, &heap) {
            tracing::warn!(error = %e, size, "reserved arena tile heap not resident");
            return None;
        }
        // Dedicated copy queue for tile mapping updates so we never contend or
        // race with `self.queue` (direct) or upload copy queues.
        static TILE_QUEUE: Mutex<Option<(ID3D12CommandQueue, ID3D12Fence, u64)>> = Mutex::new(None);
        let tiles = (size / TILE) as u32;
        let coord = D3D12_TILED_RESOURCE_COORDINATE {
            X: (offset / TILE) as u32,
            Y: 0,
            Z: 0,
            Subresource: 0,
        };
        let region = D3D12_TILE_REGION_SIZE {
            NumTiles: tiles,
            UseBox: false.into(),
            Width: 0,
            Height: 0,
            Depth: 0,
        };
        let flags = D3D12_TILE_RANGE_FLAG_NONE;
        let heap_offset = 0u32;
        let unmap_and_retire = |slot: &Mutex<Option<(ID3D12CommandQueue, ID3D12Fence, u64)>>, heap: ID3D12Heap| {
            let unmap_flags = D3D12_TILE_RANGE_FLAG_NULL;
            let fence_val = {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((queue, fence, value)) = guard.as_mut() {
                    // SAFETY: live reserved resource; NULL range unmaps the previously bound tiles cleanly.
                    unsafe {
                        queue.UpdateTileMappings(
                            buffer,
                            1,
                            Some(&coord),
                            Some(&region),
                            None,
                            1,
                            Some(&unmap_flags),
                            None,
                            Some(&tiles),
                            D3D12_TILE_MAPPING_FLAG_NONE,
                        );
                    }
                    *value += 1;
                    // SAFETY: live queue and fence.
                    unsafe { queue.Signal(&*fence, *value) }.ok().map(|()| (fence.clone(), *value))
                } else {
                    None
                }
            };
            if let Some((fence, wait_val)) = fence_val {
                // SAFETY: live fence; wait best-effort for NULL unmap before retiring heap.
                let _ = unsafe {
                    if fence.GetCompletedValue() < wait_val {
                        fence.SetEventOnCompletion(wait_val, windows::Win32::Foundation::HANDLE::default())
                    } else {
                        Ok(())
                    }
                };
            }
            // Defer dropping `heap` until in-flight GPU work completes even if TILE_QUEUE fence failed.
            crate::host::retire(heap);
        };
        let (fence, value) = {
            let mut slot = TILE_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                // SAFETY: plain copy queue & fence creation on a live device.
                let made = unsafe {
                    (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence, u64)> {
                        let q: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COPY,
                            ..Default::default()
                        })?;
                        let f: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                        Ok((q, f, 0))
                    })()
                };
                match made {
                    Ok(q) => *slot = Some(q),
                    Err(e) => {
                        tracing::warn!(error = %e, "no queue for reserved arena tile mappings");
                        return None;
                    }
                }
            }
            let (queue, fence, value) = slot.as_mut()?;
            // SAFETY: live reserved resource, resident heap, in-bounds tile range.
            unsafe {
                queue.UpdateTileMappings(
                    buffer,
                    1,
                    Some(&coord),
                    Some(&region),
                    Some(&heap),
                    1,
                    Some(&flags),
                    Some(&heap_offset),
                    Some(&tiles),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            *value += 1;
            // SAFETY: live queue and fence.
            if let Err(e) = unsafe { queue.Signal(&*fence, *value) } {
                tracing::warn!(error = %e, "tile mapping fence signal failed");
                drop(slot);
                unmap_and_retire(&TILE_QUEUE, heap);
                return None;
            }
            (fence.clone(), *value)
        };
        // SAFETY: live fence; null event blocks until `UpdateTileMappings` completes.
        if let Err(e) = unsafe {
            if fence.GetCompletedValue() < value {
                fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
            } else {
                Ok(())
            }
        } {
            tracing::warn!(error = %e, "tile mapping fence wait failed");
            unmap_and_retire(&TILE_QUEUE, heap);
            return None;
        }
        Some(heap)
    }
}
