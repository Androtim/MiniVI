//! Fallback from card detiling (`crate::detile`) to CPU staging buffers on
//! the software adapter: a child module of `crate::texture`.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64};
use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

fn warp() -> Option<ID3D12Device> {
    // SAFETY: plain DXGI queries and device creation on the software adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
        device
    }
}

/// A mapped upload buffer for `bytes` on `device`.
fn upload(device: &ID3D12Device, bytes: u64) -> Option<CpuStaging> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let width = bytes.max(64 << 10).next_power_of_two();
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: plain creation and mapping.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut buffer,
            )
            .ok()?;
        buffer.as_ref()?.Map(0, None, Some(&mut data)).ok()?;
    }
    Some(CpuStaging::new(buffer?, 0, None, data.cast(), 0))
}

/// A 2D layout of `w` x `h` texels, `mips` levels and `slices` array slices:
/// BC7 (`bc`) or four bytes a texel.
fn layout(w: u32, h: u32, mips: u32, slices: u32, bc: bool, swizzle: Swizzle) -> Layout {
    Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: w,
        height: h,
        depth: slices,
        mips,
        element_bytes: if bc { 16 } else { 4 },
        block: if bc { 4 } else { 1 },
        samples: 1,
        swizzle,
    })
    .unwrap()
}

/// A staging state for the texture `layout` describes at `title`, laid out by
/// the device as the host texture is (every level of every slice); with a
/// staging buffer from `device`, or none.
fn staging(device: &ID3D12Device, title: &[u8], layout: &Layout, cpu: bool) -> Staging {
    let desc = &layout.desc;
    let d = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(desc.width),
        Height: desc.height,
        DepthOrArraySize: desc.depth as u16,
        MipLevels: desc.mips as u16,
        Format: if desc.block == 4 {
            DXGI_FORMAT_BC7_UNORM
        } else {
            DXGI_FORMAT_R8G8B8A8_UNORM
        },
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let count = desc.mips * desc.depth;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        device.GetCopyableFootprints(
            &d,
            0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    let side = if cpu {
        Some(Arc::new(upload(device, total).expect("an upload buffer")))
    } else {
        None
    };
    Staging {
        cpu: Mutex::new(side),
        pending_uploads: std::sync::atomic::AtomicU32::new(0),
        resource: 0,
        #[cfg(feature = "diagnostics")]
        size: total,
        footprints,
        rows,
        layout: layout.clone(),
        mips: desc.mips,
        first: 0,
        level0: 0,
        read: layout.size as usize,
        serial: 0,
        holds: Arc::default(),
        once: AtomicBool::new(false),
        bytes: total,
        memory: title.as_ptr(),
        last: Mutex::default(),
        dirty: AtomicBool::new(false),
        uploaded: AtomicBool::new(false),
        used: AtomicU64::new(0),
        expected: AtomicU64::new(0),
        on_demand: false,
        detiled: AtomicU32::new(0),
        judged: [const { AtomicU64::new(0) }; 2],
        waiting: AtomicU64::new(0),
        exact: AtomicBool::new(false),
        written_mips: AtomicU32::new(0),
    }
}

/// The staging buffer as the CPU's detile of `title` lays it out.
fn expected(s: &Staging, title: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; s.bytes as usize];
    for (i, (f, &rows)) in s.footprints.iter().zip(&s.rows).enumerate() {
        let (mip, slice) = s.part(i);
        let pitch = f.Footprint.RowPitch as usize;
        let at = f.Offset as usize;
        let len = (pitch * rows as usize).min(out.len() - at);
        s.layout
            .detile(title, mip, slice, &mut out[at..at + len], pitch, pitch * rows as usize)
            .unwrap();
    }
    out
}

fn held(s: &Staging) -> Vec<u8> {
    let cpu = s.current_cpu().expect("a staging buffer");
    // SAFETY: the mapping holds `bytes` bytes, written by the refresh on this thread.
    unsafe { std::slice::from_raw_parts(cpu.data as *const u8, s.bytes as usize).to_vec() }
}

/// A texture whose staging buffer was let go comes back detiled on the card,
/// and finds the rings full: the upload goes the CPU's way at once, with a
/// staging buffer made for it, and the refresh detiles into that buffer
/// although the memory did not change since the texture was last looked at.
#[test]
fn warp_a_full_ring_after_the_staging_buffer_went_detiles_on_the_cpu() {
    use crate::detile::{Arena, GRAIN, Why, take_slices};
    use std::sync::atomic::Ordering::Relaxed;
    let Some(device) = warp() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let layout = layout(256, 256, 9, 1, true, Swizzle::SW_64KB_S);
    let title: Vec<u8> = (0..layout.size)
        .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
        .collect();

    // 1. Detiled on the CPU into a staging buffer of its own, which then goes.
    let first = Arc::new(staging(&device, &title, &layout, true));
    first.refresh();
    let want = expected(&first, &title);
    assert!(want.iter().any(|&b| b != 0));
    assert!(held(&first) == want, "the CPU's way, before");
    drop(first);

    // 2. The same texture, staged anew with the card's detile on: no staging buffer.
    let again = Arc::new(staging(&device, &title, &layout, false));
    assert!(!again.has_cpu());
    again.refresh();
    assert!(
        again.last.lock().unwrap().hash.is_some(),
        "the check took the memory's hash"
    );
    again.dirty.store(false, Relaxed);

    // 3. The raw ring full: the card's way is refused at once, nothing stays reserved.
    let (mut raw, mut out) = (Arena::new(GRAIN), Arena::new(1 << 20));
    assert!(raw.alloc(1).is_some(), "fill the raw ring");
    let (raw_used, out_used) = (raw.used(), out.used());
    let routed = route(
        &again,
        || {
            take_slices(&mut raw, &mut out, again.read as u64, again.bytes)
                .map(|_| unreachable!("the ring is full"))
        },
        || upload(&device, again.bytes),
    );
    assert!(matches!(routed, Route::Cpu), "the CPU's way");
    assert_eq!((raw.used(), out.used()), (raw_used, out_used), "no slice half taken");
    assert!(again.has_cpu(), "a staging buffer made for it");
    assert!(again.dirty.load(Relaxed), "to be uploaded");
    assert!(
        again.last.lock().unwrap().hash.is_none(),
        "what it was detiled from is forgotten"
    );

    // 4. The submission's refresh: the memory unchanged, and detiled all the same.
    again.refresh();
    assert!(held(&again) == want, "the CPU's way, after the fallback");

    // 5. From now on the CPU's way, without asking the card or making another buffer.
    let routed = route(&again, || unreachable!("not asked again"), || unreachable!("made once"));
    assert!(matches!(routed, Route::Cpu));

    // 6. No memory for a staging buffer either: nothing recorded, and asked again later.
    let bare = staging(&device, &title, &layout, false);
    let routed = route(&bare, || Err(Why::OutFull), || None);
    assert!(matches!(routed, Route::Nothing));
    assert!(!bare.has_cpu());

    // 7. The card's ring full with the raw one free: refused the same way, the raw slice
    // given back.
    let (mut raw, mut out) = (Arena::new(1 << 20), Arena::new(GRAIN));
    assert!(out.alloc(1).is_some());
    assert_eq!(
        take_slices(&mut raw, &mut out, 1000, 1000).map(|_| ()),
        Err(Why::OutFull)
    );
    assert_eq!(raw.used(), 0, "the raw slice given back");
}

/// What `crate::detile::reserve` checks of each part, with the device's own
/// footprints: every level of every slice passes, and a slice's table is
/// slice 0's moved by whole slices.
#[test]
fn warp_every_part_of_a_staging_layout_fits_its_slices() {
    use crate::detile::{check_part, pack, table_slice};
    let Some(device) = warp() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    for l in [
        layout(256, 256, 9, 1, true, Swizzle::SW_64KB_S),
        layout(1024, 512, 11, 1, true, Swizzle::SW_64KB_D),
        layout(512, 512, 10, 6, true, Swizzle::SW_4KB_S),
        layout(300, 200, 9, 3, false, Swizzle::SW_64KB_S),
    ] {
        let title = vec![0u8; l.size as usize];
        let s = staging(&device, &title, &l, false);
        let subs = s.subs();
        assert_eq!(subs.len(), (l.desc.mips * l.desc.depth) as usize);
        for (i, sub) in subs.iter().enumerate() {
            let (keyed, shift) = table_slice(&l, sub.slice);
            assert_eq!(keyed, 0, "one table for every slice");
            let depth_pitch = sub.row_pitch as usize * sub.rows as usize;
            let packed = pack(&l.copy_table(sub.mip, keyed, sub.row_pitch as usize, depth_pitch).unwrap())
                .unwrap();
            let bytes = check_part(sub, &packed, shift, s.read as u64, s.bytes)
                .unwrap_or_else(|why| panic!("{:?} part {i}: {why:?}", l.desc));
            assert!(sub.offset + bytes <= s.bytes);
            if i + 1 == subs.len() {
                assert!(
                    bytes < sub.row_pitch * u64::from(sub.rows),
                    "the last part ends inside its last row's pitch"
                );
            }
            let own = pack(
                &l.copy_table(sub.mip, sub.slice, sub.row_pitch as usize, depth_pitch)
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(own.tiled_end, packed.tiled_end + shift);
        }
    }
}

#[test]
fn cpu_staging_is_held_until_last_upload_guard_drops_and_reacquired_lazily() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(device) = warp() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let l = layout(256, 256, 4, 1, false, Swizzle::SW_64KB_S);
    let title = vec![0x3Cu8; l.size as usize];
    let staging = Arc::new(staging(&device, &title, &l, true));
    let bytes = staging.bytes;

    let (g1, m1) = staging.acquire_upload(|| upload(&device, bytes)).expect("guard 1");
    let (g2, m2) = staging.acquire_upload(|| upload(&device, bytes)).expect("guard 2");
    assert!(!m1 && !m2);
    assert!(staging.has_cpu());

    // Dropping the first guard while another upload is still in flight keeps CpuStaging alive.
    staging.uploaded.store(true, Relaxed);
    staging.dirty.store(false, Relaxed);
    drop(g1);
    assert!(staging.has_cpu());

    // Dropping the last guard once uploaded && !dirty releases CpuStaging immediately.
    drop(g2);
    assert!(!staging.has_cpu());

    // If title bytes become dirty again, CpuStaging is re-acquired lazily and released once done.
    staging.dirty.store(true, Relaxed);
    let (g3, m3) = staging.acquire_upload(|| upload(&device, bytes)).expect("guard 3");
    assert!(m3);
    assert!(staging.has_cpu());
    staging.dirty.store(false, Relaxed);
    drop(g3);
    assert!(!staging.has_cpu());
}

fn cpu_bytes(cpu: &CpuStaging, len: u64) -> Vec<u8> {
    // SAFETY: `cpu.data` points to a mapped upload buffer of at least `len` bytes.
    unsafe { std::slice::from_raw_parts(cpu.data as *const u8, len as usize).to_vec() }
}

/// Regression for `[P0]`: concurrent `acquire_upload` + `PreludeUpload::finish_refresh`
/// or concurrent `refresh` callers must never skip detiling or emit an un-detiled
/// all-zero `CpuStaging` even if the creator thread never called `forget()` and
/// `last.hash` already matched the new title bytes.
#[test]
fn p0_concurrent_acquire_and_prelude_refresh_never_emit_zero_cpu_staging() {
    use std::sync::Barrier;
    use std::sync::atomic::Ordering::{Acquire, Release};
    let Some(device) = warp() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let l = layout(256, 256, 4, 1, true, Swizzle::SW_64KB_S);
    let title: Vec<u8> = (0..l.size)
        .map(|i| ((i.wrapping_mul(0x9e37_79b9) >> 24) as u8) | 1)
        .collect();
    let reference = staging(&device, &title, &l, true);
    let want = expected(&reference, &title);
    assert!(want.iter().any(|&b| b != 0));
    drop(reference);

    // Part A: `Step::Texture` updated `last.hash` while `cpu == None`, then a
    // concurrent `upload_from` acquired a fresh zeroed `CpuStaging` (`newly_made = true`)
    // without calling `forget()`. `prepare_prelude_upload` gets `newly_made = false`
    // and must still refresh and populate the buffer before claiming the upload.
    {
        let st = Arc::new(staging(&device, &title, &l, false));
        st.uploaded.store(true, Release);
        st.dirty.store(false, Release);
        st.refresh();
        assert!(!st.has_cpu());
        assert_eq!(st.last.lock().unwrap().hash, Some(digest(&title)));
        assert!(st.dirty.load(Acquire));

        let (bake_guard, newly_made) = st
            .acquire_upload(|| upload(&device, st.bytes))
            .expect("bake guard");
        assert!(newly_made);
        assert!(!bake_guard.cpu().is_populated());

        let (prelude_guard, first_upload) = st
            .prepare_prelude_upload(|| unreachable!("cpu already installed by concurrent acquire"))
            .expect("prelude upload should be claimed");
        assert!(!first_upload);
        assert!(prelude_guard.cpu().is_populated());
        assert_eq!(cpu_bytes(prelude_guard.cpu(), st.bytes), want);
        drop(prelude_guard);
        drop(bake_guard);
        assert!(!st.has_cpu());
    }

    // Part B: Concurrent `acquire_upload` + `refresh` + `prepare_prelude_upload` +
    // `release_cpu_if_idle` stress test with pre-seeded matching `last.hash`.
    for round in 0..32usize {
        let st = Arc::new(staging(&device, &title, &l, false));
        let bytes = st.bytes;
        st.uploaded.store(true, Release);
        st.dirty.store(true, Release);
        st.last.lock().unwrap().hash = Some(digest(&title));

        let barrier = Arc::new(Barrier::new(4));
        std::thread::scope(|s| {
            let h1 = {
                let (st, barrier, dev, want) = (&st, &barrier, &device, &want);
                s.spawn(move || {
                    barrier.wait();
                    let (g, _) = st.acquire_upload(|| upload(dev, bytes)).expect("guard A");
                    // Intentionally omit `st.forget()` to simulate preemption before out-of-lock forget.
                    st.refresh();
                    assert!(g.cpu().is_populated(), "round {round}: thread A cpu not populated");
                    assert_eq!(cpu_bytes(g.cpu(), bytes), *want, "round {round}: thread A saw zeros");
                })
            };
            let h2 = {
                let (st, barrier, dev, want) = (&st, &barrier, &device, &want);
                s.spawn(move || {
                    barrier.wait();
                    let (g, _) = st.acquire_upload(|| upload(dev, bytes)).expect("guard B");
                    st.refresh();
                    assert!(g.cpu().is_populated(), "round {round}: thread B cpu not populated");
                    assert_eq!(cpu_bytes(g.cpu(), bytes), *want, "round {round}: thread B saw zeros");
                })
            };
            let h3 = {
                let (st, barrier, dev, want) = (&st, &barrier, &device, &want);
                s.spawn(move || {
                    barrier.wait();
                    if let Some((g, first)) = st.prepare_prelude_upload(|| upload(dev, bytes)) {
                        assert!(!first);
                        assert!(g.cpu().is_populated(), "round {round}: prelude cpu not populated");
                        assert_eq!(cpu_bytes(g.cpu(), bytes), *want, "round {round}: prelude saw zeros");
                    }
                })
            };
            let h4 = {
                let (st, barrier) = (&st, &barrier);
                s.spawn(move || {
                    barrier.wait();
                    for _ in 0..16 {
                        st.release_cpu_if_idle();
                        std::thread::yield_now();
                    }
                })
            };
            h1.join().unwrap();
            h2.join().unwrap();
            h3.join().unwrap();
            h4.join().unwrap();
        });
    }
}

/// Regression for `[P0]` (`Staging::ensure_cpu` lock gap): a concurrent
/// `release_cpu_if_idle` must never drop the freshly installed `CpuStaging`
/// before `dirty` is visible and `last` is reset.
#[test]
fn p0_ensure_cpu_is_never_dropped_by_concurrent_release_cpu_if_idle() {
    use std::sync::Barrier;
    use std::sync::atomic::Ordering::{Acquire, Release};
    let Some(device) = warp() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let l = layout(256, 256, 4, 1, true, Swizzle::SW_64KB_S);
    let title: Vec<u8> = (0..l.size)
        .map(|i| ((i.wrapping_mul(0x9e37_79b9) >> 24) as u8) | 1)
        .collect();
    let reference = staging(&device, &title, &l, true);
    let want = expected(&reference, &title);
    drop(reference);

    for round in 0..64usize {
        let st = Arc::new(staging(&device, &title, &l, false));
        let bytes = st.bytes;
        st.uploaded.store(true, Release);
        st.dirty.store(false, Release);
        st.last.lock().unwrap().hash = Some(digest(&title));

        let barrier = Arc::new(Barrier::new(2));
        let stop = Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            let releaser = {
                let (st, barrier, stop) = (&st, &barrier, &stop);
                s.spawn(move || {
                    barrier.wait();
                    while !stop.load(Acquire) {
                        st.release_cpu_if_idle();
                    }
                })
            };
            barrier.wait();
            assert!(st.ensure_cpu(|| upload(&device, bytes)));
            assert!(st.has_cpu(), "round {round}: cpu dropped immediately after ensure_cpu");
            assert!(st.dirty.load(Acquire), "round {round}: dirty must be set");
            assert!(
                st.last.lock().unwrap().hash.is_none(),
                "round {round}: last.hash must be cleared before release"
            );
            stop.store(true, Release);
            releaser.join().unwrap();
        });
        st.refresh();
        assert_eq!(held(&st), want, "round {round}: ensure_cpu buffer not detiled");
    }
}

/// Regression for `[P1]`: re-acquiring a zeroed `CpuStaging` for an already-uploaded
/// texture must abort the upload without clearing `dirty` when partial reads yield
/// all zeros or `refresh_unlocked` fails, and succeed once pages become readable.
#[test]
fn p1_reacquired_zero_staging_aborts_when_unpopulated_and_recovers_later() {
    use std::sync::atomic::Ordering::{Acquire, Release};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    struct ReservedMemory(*mut u8);
    impl Drop for ReservedMemory {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: owned `MEM_RESERVE` allocation.
                unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
            }
        }
    }

    let Some(device) = warp() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let l = layout(256, 256, 4, 1, true, Swizzle::SW_64KB_S);
    let size = l.size as usize;
    assert!(size > 4096);
    // SAFETY: reserving a private region with only the first 4 KiB page committed (zeroed).
    let base = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>() };
    assert!(!base.is_null());
    let _mem = ReservedMemory(base);
    // SAFETY: first 4 KiB lies inside the reserved `size` bytes.
    assert!(!unsafe { VirtualAlloc(base.cast(), 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());

    // SAFETY: `base` spans `size` bytes for the lifetime of `_mem`.
    let title_view = unsafe { std::slice::from_raw_parts(base, size) };
    let st = Arc::new(staging(&device, title_view, &l, false));
    let bytes = st.bytes;

    // Texture was previously uploaded (`uploaded = true`), its CpuStaging was released,
    // and now a dirty condition (`on_demand` waiting retry / judgement change) triggers re-upload.
    st.uploaded.store(true, Release);
    st.dirty.store(true, Release);

    // 1. `refresh_unlocked` on an already-uploaded texture must NOT call `fill()` when
    //    `read_into` fails on missing pages, leaving `cpu` unpopulated.
    {
        let (g, newly_made) = st.acquire_upload(|| upload(&device, bytes)).expect("guard");
        assert!(newly_made);
        {
            let mut last = st.last.lock().unwrap();
            assert_eq!(st.refresh_unlocked(&mut last, size, crate::ds_hold::write_seq()), (0, false));
        }
        assert!(!g.cpu().is_populated());
        assert!(cpu_bytes(g.cpu(), bytes).iter().all(|&b| b == 0));
        drop(g);
        // `dirty` is still true so buffer stays retained or re-acquirable without loss.
        assert!(st.dirty.load(Acquire));
    }

    // 2. Partial read that sees only zeros hits the all-zero early return without calling
    //    `detile`: both `prepare_prelude_upload` and `prepare_direct_upload` must abort
    //    the upload without clearing `dirty`, preserving valid VRAM contents.
    assert!(st.prepare_prelude_upload(|| upload(&device, bytes)).is_none());
    assert!(st.dirty.load(Acquire), "prelude abort must keep dirty=true");
    assert!(st.uploaded.load(Acquire));

    assert!(matches!(
        st.prepare_direct_upload(|| upload(&device, bytes)),
        DirectUpload::Unpopulated
    ));
    assert!(st.dirty.load(Acquire), "direct abort must keep dirty=true");

    // 3. Once the remaining pages are committed and populated with non-zero texels,
    //    the next attempt must NOT be blocked by `last.hash` or `last.partial` throttle.
    // SAFETY: committing the entire reserved `size` bytes.
    assert!(!unsafe { VirtualAlloc(base.cast(), size, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    // SAFETY: full `size` bytes are now committed and writable exclusively here.
    let title_mut = unsafe { std::slice::from_raw_parts_mut(base, size) };
    for (i, b) in title_mut.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(0x9e37_79b9) >> 24) as u8) | 1;
    }
    let want = expected(&st, title_mut);
    assert!(want.iter().any(|&b| b != 0));

    let (g_prelude, first_upload) = st
        .prepare_prelude_upload(|| upload(&device, bytes))
        .expect("prelude upload succeeds once pages are readable");
    assert!(!first_upload);
    assert!(g_prelude.cpu().is_populated());
    assert_eq!(cpu_bytes(g_prelude.cpu(), bytes), want);
    assert!(!st.dirty.load(Acquire));
    drop(g_prelude);
    assert!(!st.has_cpu(), "post-upload idle buffer is released");

    // Also verify direct upload path recovers after releasing and becoming dirty again.
    st.dirty.store(true, Release);
    let g_direct = match st.prepare_direct_upload(|| upload(&device, bytes)) {
        DirectUpload::Ready(g) => g,
        _ => panic!("direct upload should succeed once pages are readable"),
    };
    assert!(g_direct.cpu().is_populated());
    assert_eq!(cpu_bytes(g_direct.cpu(), bytes), want);
    st.dirty.store(false, Release);
    drop(g_direct);
    assert!(!st.has_cpu());
}

#[test]
fn first_upload_prelude_aborts_when_coming_write_defers_refresh() {
    use std::sync::atomic::Ordering::{Acquire, Release};

    let Some(device) = warp() else {
        eprintln!("no software adapter: skipped");
        return;
    };
    let l = layout(64, 64, 4, 1, true, Swizzle::SW_64KB_S);
    let size = l.size as usize;
    let mut title_mem = vec![0u8; size];
    for (i, b) in title_mem.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(0x9e37_79b9) >> 24) as u8) | 1;
    }
    let st = Arc::new(staging(&device, &title_mem, &l, false));
    let bytes = st.bytes;
    let want = expected(&st, &title_mem);
    st.dirty.store(true, Release);
    assert!(!st.uploaded.load(Acquire));
    assert!(st.dirty.load(Acquire));

    // Register an active overlapping streaming write so `VICTORY_COMING_WAITS` defers refresh.
    let start = title_mem.as_ptr() as usize;
    let hold = crate::ds_hold::register(&[(start, size)]).expect("ds_hold enabled by default");

    // 1. First-upload `prepare_prelude_upload` must abort without claiming upload or clearing dirty.
    assert!(st.prepare_prelude_upload(|| upload(&device, bytes)).is_none());
    assert!(!st.uploaded.load(Acquire), "must not mark uploaded when staging is unpopulated");
    assert!(st.dirty.load(Acquire), "must keep dirty=true after deferred first upload");

    // 2. `refresh_exact_unlocked` returns `Raced` and `refresh_timed` returns `(0, true)`.
    {
        let (g, _) = st.acquire_upload(|| upload(&device, bytes)).expect("guard");
        {
            let mut last = st.last.lock().unwrap();
            let before = crate::ds_hold::write_seq();
            assert!(matches!(
                st.refresh_exact_unlocked(&mut last, size, before),
                ExactUnlocked::Raced
            ));
        }
        assert_eq!(st.refresh_now(), (0, true));
        assert!(!g.cpu().is_populated());
        drop(g);
    }

    // 3. Once the streaming write completes, first-upload prelude succeeds and populates VRAM.
    drop(hold);
    let (g_prelude, first_upload) = st
        .prepare_prelude_upload(|| upload(&device, bytes))
        .expect("prelude upload succeeds once streaming write finishes");
    assert!(first_upload);
    assert!(g_prelude.cpu().is_populated());
    assert_eq!(cpu_bytes(g_prelude.cpu(), bytes), want);
    assert!(st.uploaded.load(Acquire));
    assert!(!st.dirty.load(Acquire));
    drop(g_prelude);
    st.dirty.store(false, Release);
}
