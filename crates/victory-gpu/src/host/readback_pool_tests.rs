use super::*;

#[test]
fn readback_pool_leases_are_exclusive_until_retired_and_idle_bytes_are_bounded() {
    const CLASS: u64 = 64 << 10;
    let pool = ReadbackPool::new();
    let mut created = 0;
    let mut allocate = |bytes| {
        assert_eq!(bytes, CLASS);
        created += 1;
        Some(created)
    };
    let first = pool.take(32 << 10, CLASS, &mut allocate).unwrap();
    let second = pool.take(32 << 10, CLASS, &mut allocate).unwrap();
    assert_eq!(*first.resource(), 1);
    assert_eq!(*second.resource(), 2);
    // Inspecting the same recording again (as a repeated submission
    // does at landing) cannot make its still-owned buffer available.
    assert_eq!(*first.resource(), 1);
    let stats = first.stats();
    assert_eq!((stats.created, stats.reused, stats.active_buffers), (2, 0, 2));
    assert_eq!((stats.active_bytes, stats.peak_active_bytes, stats.idle_bytes), (2 * CLASS, 2 * CLASS, 0));

    drop(first);
    let reused = pool.take(32 << 10, CLASS, &mut allocate).unwrap();
    assert_eq!(*reused.resource(), 1);
    assert_eq!(*second.resource(), 2);
    drop(reused);
    drop(second);
    let stats = pool.0.lock().unwrap().1;
    assert_eq!((stats.created, stats.reused, stats.active_buffers, stats.active_bytes), (2, 1, 0, 0));
    assert_eq!((stats.idle_bytes, stats.peak_idle_bytes), (CLASS, CLASS));
}

#[test]
fn readback_pool_uses_exact_unshared_allocations_when_disabled_or_over_the_class_limit() {
    let pool = ReadbackPool::new();
    for (size, limit) in [(32 << 10, 0), (32 << 10, 16 << 10), ((16 << 20) + 1, 256 << 20)] {
        let lease = pool.take(size, limit, Some).unwrap();
        assert_eq!(*lease.resource(), size);
    }
    let stats = pool.0.lock().unwrap().1;
    assert_eq!((stats.created, stats.reused, stats.idle_bytes, stats.active_buffers), (3, 0, 0, 0));
}

#[test]
fn readback_pool_tries_original_size_after_a_rounded_allocation_fails() {
    let pool = ReadbackPool::new();
    let mut attempts = Vec::new();
    let lease = pool
        .take(32 << 10, 256 << 20, |size| {
            attempts.push(size);
            (size == (32 << 10)).then_some(size)
        })
        .unwrap();
    assert_eq!(attempts, [64 << 10, 32 << 10]);
    assert_eq!(lease.stats().allocation_failures, 1);
    assert_eq!(*lease.resource(), 32 << 10);
    drop(lease);
    assert!(pool.take(32 << 10, 256 << 20, |_| None).is_none());
    let stats = pool.0.lock().unwrap().1;
    assert_eq!((stats.created, stats.allocation_failures, stats.idle_bytes), (1, 3, 0));
}

#[test]
fn readback_pool_defaults_on_at_64_mib_and_respects_overrides() {
    use std::ffi::OsStr;
    assert_eq!(parse_texture_readback_idle_limit(None, None), 64 << 20);
    assert_eq!(parse_texture_readback_idle_limit(Some(OsStr::new("0")), None), 0);
    assert_eq!(
        parse_texture_readback_idle_limit(Some(OsStr::new("1")), Some("128")),
        128 << 20
    );
    assert_eq!(parse_texture_readback_idle_limit(None, Some("32")), 32 << 20);
    assert_eq!(
        parse_texture_readback_idle_limit(Some(OsStr::new("0")), Some("128")),
        0
    );
}

#[test]
fn readback_pool_trim_releases_idle_buffers_without_disturbing_active_leases() {
    const CLASS: u64 = 64 << 10;
    let pool = ReadbackPool::new();
    let mut next = 0;
    let a = pool
        .take(32 << 10, 2 * CLASS, |bytes| {
            assert_eq!(bytes, CLASS);
            next += 1;
            Some(next)
        })
        .unwrap();
    let b = pool
        .take(32 << 10, 2 * CLASS, |bytes| {
            assert_eq!(bytes, CLASS);
            next += 1;
            Some(next)
        })
        .unwrap();
    drop(a);
    // First trim establishes the low watermark without evicting actively used pools.
    assert_eq!(pool.trim(), 0);
    // Second trim with no reuse across the window frees the unused idle buffer.
    assert_eq!(pool.trim(), CLASS);
    assert_eq!(*b.resource(), 2);
    let stats = b.stats();
    assert_eq!((stats.idle_bytes, stats.active_buffers, stats.active_bytes), (0, 1, CLASS));

    // Cycling a buffer through take/drop resets the low watermark so the next trim keeps it.
    drop(b);
    assert_eq!(pool.trim(), 0);
    let c = pool
        .take(32 << 10, 2 * CLASS, |_| unreachable!("active pool should hit cache"))
        .unwrap();
    assert_eq!(*c.resource(), 2);
    drop(c);
    assert_eq!(pool.trim(), 0);
    let stats = pool.0.lock().unwrap().1;
    assert_eq!((stats.idle_bytes, stats.active_buffers, stats.active_bytes), (CLASS, 0, 0));
}

#[test]
fn readback_pool_keeps_closed_recordings_exclusive_until_reset() {
    const ROW: u64 = 256;
    const CLASS: u64 = 64 << 10;
    let host = host().expect("D3D12 is needed for the readback recording test");
    // SAFETY: a private queue and fence on the same device as the test lists.
    let (queue, fence): (ID3D12CommandQueue, ID3D12Fence) = unsafe {
        (
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            }).unwrap(),
            host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
        )
    };
    let submit = |lists: &[Option<ID3D12CommandList>], target| {
        // SAFETY: lists are closed and their resources are kept through completion.
        let signal = unsafe {
            queue.ExecuteCommandLists(lists);
            queue.Signal(&fence, target)
        };
        if signal.is_err() {
            return false;
        }
        let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            // SAFETY: a plain query of the test's private fence.
            let completed = unsafe { fence.GetCompletedValue() };
            if completed == u64::MAX || std::time::Instant::now() >= end {
                return false;
            }
            if completed >= target {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let take = || -> TextureReadback {
        host.texture_readbacks
            .take(ROW, CLASS, |bytes| host.read_back_buffer(bytes))
            .expect("a pooled readback buffer")
    };
    let record = |source: &ID3D12Resource, lease: TextureReadback, dst: &mut [u8; ROW as usize]| {
        let list = host.new_list().unwrap();
        // SAFETY: a full initialized upload row, an open list, and a
        // live readback resource in COPY_DEST.
        unsafe { list.list.CopyBufferRegion(lease.resource(), 0, source, 0, ROW) };
        list.deferred().texture_backs.push(crate::texback::buffer_back_for_test(lease, dst));
        list.close();
        list
    };
    let upload = |value: u8| {
        let (buffer, data) = host.upload_buffer(ROW).expect("a mapped upload row");
        assert!(!data.is_null());
        // SAFETY: the upload row is mapped and has no GPU users yet.
        unsafe { data.write_bytes(value, ROW as usize) };
        (buffer, data)
    };
    let (source_a, data_a) = upload(0x1a);
    let mut dst_a = [0; ROW as usize];
    let lease_a = take();
    let address_a = lease_a.resource().as_raw();
    let list_a = record(&source_a, lease_a, &mut dst_a);
    if !submit(&[Some(list_a.list.cast().unwrap())], 1) {
        // Keep potential GPU uses alive on the failure path.
        std::mem::forget((list_a, source_a, queue.clone(), fence.clone()));
        panic!("first readback fence did not complete");
    }
    read_backs(&list_a);
    assert_eq!(&dst_a[..4], &[0x1a; 4]);

    // The first fence did not retire the closed recording. A second
    // list must get a different destination before both run together.
    let lease_b = take();
    assert_ne!(lease_b.resource().as_raw(), address_a);
    let (source_b, _) = upload(0x2b);
    let mut dst_b = [0; ROW as usize];
    let list_b = record(&source_b, lease_b, &mut dst_b);
    // SAFETY: the previous GPU read of source_a has finished.
    unsafe { data_a.write_bytes(0x3c, ROW as usize) };
    let lists = [Some(list_a.list.cast().unwrap()), Some(list_b.list.cast().unwrap())];
    if !submit(&lists, 2) {
        std::mem::forget((list_a, list_b, source_a, source_b, queue.clone(), fence.clone()));
        panic!("second readback fence did not complete");
    }
    drop(lists);
    read_backs(&list_a);
    read_backs(&list_b);
    assert_eq!(&dst_a[..4], &[0x3c; 4]);
    assert_eq!(&dst_b[..4], &[0x2b; 4]);

    list_a.reset();
    let reassigned = take();
    assert_eq!(reassigned.resource().as_raw(), address_a);
}
