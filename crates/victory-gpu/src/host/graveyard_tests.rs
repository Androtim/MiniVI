use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    RETIRED, Retired, bury, graveyard, parse_bury_beside, push_retired, send_grave_or_drop_inline,
};

#[test]
fn bury_beside_defaults_on_and_honors_zero_opt_out() {
    assert!(parse_bury_beside(None));
    assert!(parse_bury_beside(Some("1")));
    assert!(!parse_bury_beside(Some("0")));
    assert!(!parse_bury_beside(Some(" 0 ")));
}

#[test]
fn graveyard_drops_retired_objects_on_normal_priority_worker_thread() {
    struct Notify(std::sync::mpsc::Sender<(std::thread::ThreadId, i32)>);
    impl Drop for Notify {
        fn drop(&mut self) {
            #[cfg(windows)]
            let prio = unsafe {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
                GetThreadPriority(GetCurrentThread())
            };
            #[cfg(not(windows))]
            let prio = 0;
            let _ = self.0.send((std::thread::current().id(), prio));
        }
    }
    let caller = std::thread::current().id();
    let (tx, rx) = std::sync::mpsc::channel();
    graveyard(vec![(0, Retired::Any(Box::new(Notify(tx))))]);
    let (dropped_on, prio) = rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("graveyard worker must drop retired objects promptly");
    assert_ne!(dropped_on, caller);
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL;
        assert_eq!(prio, THREAD_PRIORITY_NORMAL);
    }
}

#[test]
fn graveyard_bounded_send_drops_inline_when_full_or_disconnected() {
    struct Mark(std::sync::Arc<AtomicUsize>);
    impl Drop for Mark {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<(u64, Retired)>>(1);
    let dropped = std::sync::Arc::new(AtomicUsize::new(0));
    send_grave_or_drop_inline(Some(&tx), vec![(1, Retired::Any(Box::new(Mark(dropped.clone()))))]);
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "first batch fits in bounded channel");

    // Second batch sees channel full and must fall back to inline drop without blocking.
    send_grave_or_drop_inline(Some(&tx), vec![(2, Retired::Any(Box::new(Mark(dropped.clone()))))]);
    assert_eq!(dropped.load(Ordering::SeqCst), 1, "full channel drops batch inline");

    // Disconnected receiver drains the queued first batch and falls back to inline drop.
    drop(rx);
    assert_eq!(dropped.load(Ordering::SeqCst), 2, "dropping receiver drops queued batch");
    send_grave_or_drop_inline(Some(&tx), vec![(3, Retired::Any(Box::new(Mark(dropped.clone()))))]);
    assert_eq!(dropped.load(Ordering::SeqCst), 3, "disconnected channel drops batch inline");

    // Missing sender also drops inline.
    send_grave_or_drop_inline(None, vec![(4, Retired::Any(Box::new(Mark(dropped.clone()))))]);
    assert_eq!(dropped.load(Ordering::SeqCst), 4, "None sender drops batch inline");
}

#[test]
fn sharded_retired_queues_drain_across_threads_in_order() {
    struct CountDrop(std::sync::Arc<AtomicUsize>);
    impl Drop for CountDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    // Clear any leftover entries from earlier tests in the same process.
    bury(u64::MAX);
    // Wait briefly for graveyard thread if bury_beside is enabled.
    let dropped = std::sync::Arc::new(AtomicUsize::new(0));
    let base_sub = 1_000_000u64;
    let threads: Vec<_> = (0..4u64)
        .map(|t| {
            let dropped = dropped.clone();
            std::thread::spawn(move || {
                push_retired(base_sub + t * 10, Retired::Any(Box::new(CountDrop(dropped.clone()))));
                push_retired(base_sub + 100 + t * 10, Retired::Any(Box::new(CountDrop(dropped))));
            })
        })
        .collect();
    for th in threads {
        th.join().unwrap();
    }
    // `bury(finished)` subtracts `bury_lag()`; account for `bury_lag()` when choosing cutoffs.
    let lag = super::bury_lag();
    bury(base_sub + 35 + lag);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while dropped.load(Ordering::SeqCst) < 4 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(dropped.load(Ordering::SeqCst), 4, "only entries <= base_sub+35 must drain");

    bury(base_sub + 150 + lag);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while dropped.load(Ordering::SeqCst) < 8 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(dropped.load(Ordering::SeqCst), 8, "remaining entries must drain");
    assert!(RETIRED.iter().all(|s| s.oldest.load(Ordering::Acquire) == u64::MAX));
}
