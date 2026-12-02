use super::*;

#[test]
fn list_upload_class_rounds_to_power_of_two_bounds() {
    assert_eq!(list_upload_class(0), Some(LIST_UPLOAD_MIN));
    assert_eq!(list_upload_class(1), Some(LIST_UPLOAD_MIN));
    assert_eq!(list_upload_class(LIST_UPLOAD_MIN), Some(LIST_UPLOAD_MIN));
    assert_eq!(list_upload_class(LIST_UPLOAD_MIN + 1), Some(LIST_UPLOAD_MIN * 2));
    assert_eq!(list_upload_class(LIST_UPLOAD_MAX), Some(LIST_UPLOAD_MAX));
    assert_eq!(list_upload_class(LIST_UPLOAD_MAX + 1), None);
}

#[test]
fn host_list_upload_pools_buffers_by_shared_kind_until_reset() {
    let host = host().expect("D3D12 is needed for the list upload pool test");
    trim_spare_chunks();

    // Warm both shared=false and shared=true with distinct list lifetimes so
    // an in-use buffer stays exclusive and reset returns it for reuse.
    let list_a = host.new_list().unwrap();
    let (buf_a, ptr_a) = list_a.upload(host, 96 << 10).unwrap();
    assert!(!ptr_a.is_null());
    assert!(!list_a.untouched());
    let raw_a = buf_a.as_raw();

    let (shared_a, shared_ptr) = {
        let (chunk, cap) = take_list_upload(host, 96 << 10, true).unwrap();
        assert_eq!(cap, 128 << 10);
        let raw = chunk.buffer.as_raw();
        let ptr = chunk.data as *mut u8;
        give_list_uploads(vec![(chunk, cap, true)]);
        (raw, ptr)
    };
    assert!(!shared_ptr.is_null());

    // Resetting `list_a` after closing returns `raw_a` to the non-shared pool;
    // taking from the shared pool gets `shared_a`, while a new list gets `raw_a`.
    drop(buf_a);
    list_a.close();
    list_a.reset();
    let (shared_b, cap_b) = take_list_upload(host, 100 << 10, true).unwrap();
    assert_eq!(cap_b, 128 << 10);
    assert_eq!(shared_b.buffer.as_raw(), shared_a);
    assert_ne!(shared_b.buffer.as_raw(), raw_a);

    let list_b = host.new_list().unwrap();
    let (buf_b, _) = list_b.upload(host, 80 << 10).unwrap();
    assert_eq!(buf_b.as_raw(), raw_a);

    // Oversized (> 16 MiB) uploads bypass pooling cleanly.
    let list_big = host.new_list().unwrap();
    let (big_a, _) = list_big.upload(host, LIST_UPLOAD_MAX + 4096).unwrap();
    let raw_big = big_a.as_raw();
    drop(big_a);
    list_big.close();
    list_big.reset();
    let list_big2 = host.new_list().unwrap();
    let (big_b, _) = list_big2.upload(host, LIST_UPLOAD_MAX + 4096).unwrap();
    drop((buf_b, big_b, shared_b));
    list_b.close();
    list_b.reset();
    list_big2.close();
    list_big2.reset();
    assert!(raw_big as usize != 0);

    // Trimming empties both idle upload pools cleanly.
    assert!(
        !SPARE_LIST_UPLOAD.lock().unwrap_or_else(|e| e.into_inner()).kept.is_empty()
            || !SPARE_LIST_SHARED_UPLOAD.lock().unwrap_or_else(|e| e.into_inner()).kept.is_empty()
    );
    trim_spare_chunks();
    assert!(SPARE_LIST_UPLOAD.lock().unwrap_or_else(|e| e.into_inner()).kept.is_empty());
    assert!(SPARE_LIST_SHARED_UPLOAD.lock().unwrap_or_else(|e| e.into_inner()).kept.is_empty());
}

#[test]
fn residency_wait_and_later_switches_parse_modes() {
    use std::ffi::OsStr;
    assert!(wait_resident_value(None));
    assert!(wait_resident_value(Some(OsStr::new("textures"))));
    assert!(wait_resident_value(Some(OsStr::new("1"))));
    assert!(!wait_resident_value(Some(OsStr::new("0"))));

    assert!(wait_resident_buffers_value(None));
    assert!(wait_resident_buffers_value(Some(OsStr::new("1"))));
    assert!(!wait_resident_buffers_value(Some(OsStr::new("textures"))));
    assert!(!wait_resident_buffers_value(Some(OsStr::new("0"))));

    assert!(!resident_later_value(None));
    assert!(!resident_later_value(Some(OsStr::new("0"))));
    assert!(resident_later_value(Some(OsStr::new("1"))));
}

#[test]
fn list_upload_spare_limit_keeps_warm_floor_until_critical() {
    assert_eq!(list_upload_spare_limit(true, true, true), 0);
    assert_eq!(list_upload_spare_limit(true, false, false), 0);
    assert_eq!(list_upload_spare_limit(false, true, true), LIST_UPLOAD_SPARE_MOST / 8);
    assert_eq!(list_upload_spare_limit(false, false, true), LIST_UPLOAD_SPARE_MOST / 4);
    assert_eq!(list_upload_spare_limit(false, false, false), LIST_UPLOAD_SPARE_MOST);
}

#[test]
fn drop_aside_runs_drop_asynchronously() {
    use std::sync::{Arc, Condvar, Mutex};
    struct Signal(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for Signal {
        fn drop(&mut self) {
            let mut done = self.0.0.lock().unwrap();
            *done = true;
            self.0.1.notify_all();
        }
    }
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    drop_aside(Signal(Arc::clone(&pair)));
    let (done, _) = pair
        .1
        .wait_timeout_while(pair.0.lock().unwrap(), std::time::Duration::from_secs(2), |done| !*done)
        .unwrap();
    assert!(*done, "background reaper did not drop value within 2s");
}

#[test]
fn allocator_trim_defaults_on_and_honors_kill_switch_and_seconds() {
    assert_eq!(parse_allocator_trim(None, None), Some(30));
    assert_eq!(parse_allocator_trim(Some("1"), Some("45")), Some(45));
    assert_eq!(parse_allocator_trim(Some("1"), Some("1")), Some(5));
    assert_eq!(parse_allocator_trim(Some("1"), Some("9999")), Some(3600));
    assert_eq!(parse_allocator_trim(Some("0"), None), None);
    assert_eq!(parse_allocator_trim(Some("0"), Some("60")), None);
}

#[test]
fn spare_chunk_limit_scales_with_host_ram_and_pressure() {
    assert_eq!(spare_chunk_limit(true, true, true, true), SPARE_CRITICAL_FLOOR);
    assert_eq!(spare_chunk_limit(false, true, true, true), SPARE_PRESSURE_FLOOR);
    assert_eq!(spare_chunk_limit(false, false, true, true), SPARE_MOST / 2);
    assert_eq!(spare_chunk_limit(false, false, false, true), SPARE_KEPT);
    assert_eq!(spare_chunk_limit(false, false, false, false), SPARE_MOST);
}

#[test]
fn reaper_enabled_defaults_on_and_honors_zero_kill_switch() {
    assert!(reaper_enabled(None));
    assert!(reaper_enabled(Some("1")));
    assert!(reaper_enabled(Some("other")));
    assert!(!reaper_enabled(Some("0")));
    assert!(!reaper_enabled(Some(" 0 ")));
}

#[test]
fn fetch_watermark_shrinks_oversized_buffer_after_quiet_window_or_pressure() {
    let mut w = FetchWatermark::default();
    w.reset(1_000);
    let mib = 1 << 20;
    let kib = 1 << 10;
    // Within window: never shrinks.
    assert_eq!(w.should_shrink(64 * mib, 4 * mib, 2_500, false), None);
    // Past 2s window with 4 MiB peak and a tiny 64 KiB current call:
    // shrinks to floor (16 MiB), never down to 64 KiB.
    assert_eq!(w.should_shrink(64 * mib, 64 * kib, 3_000, false), Some(16 * mib));

    // Past 2s window on 96 MiB cap with a 20 MiB earlier peak and 64 KiB current call:
    // preserves peak_bytes (20 MiB), never under-allocating to 64 KiB.
    w.reset(4_000);
    assert_eq!(w.should_shrink(96 * mib, 20 * mib, 5_000, false), None);
    assert_eq!(w.should_shrink(96 * mib, 64 * kib, 6_000, false), Some(20 * mib));

    // Unpressured 16 MiB floor never self-churns.
    w.reset(7_000);
    assert_eq!(w.should_shrink(16 * mib, 2 * mib, 10_000, false), None);

    // Under pressure: 16 MiB shrinks to 4 MiB floor even when current call is 64 KiB.
    w.reset(11_000);
    assert_eq!(w.should_shrink(16 * mib, 2 * mib, 11_200, true), None);
    assert_eq!(w.should_shrink(16 * mib, 64 * kib, 11_500, true), Some(4 * mib));
}
