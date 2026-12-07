use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    PresentWait, Reuse, Spare, format_ram_commit, is_pre_ada_nvidia_adapter, kb_to_bytes, keep_bytes,
    parse_present_wait, sweep_aux_pool, trim_spare_from,
};

#[test]
fn spare_trim_to_evicts_oldest_until_budget() {
    let mut spare = Spare::new();
    assert!(spare.give(1u32, 4 << 20, 128 << 20).is_none());
    assert!(spare.give(2u32, 4 << 20, 128 << 20).is_none());
    assert!(spare.give(3u32, 4 << 20, 128 << 20).is_none());
    let evicted = spare.trim_to(4 << 20);
    assert_eq!(evicted, vec![(1, 4 << 20), (2, 4 << 20)]);
    assert_eq!(spare.bytes, 4 << 20);
    assert_eq!(spare.take(4 << 20), Some(3));
    assert_eq!(spare.bytes, 0);
}

#[test]
fn trim_spare_from_decrements_alive_and_spare_counters() {
    let spare = Mutex::new(Spare::new());
    {
        let mut guard = spare.lock().unwrap();
        assert!(guard.give(1u32, 4 << 20, 128 << 20).is_none());
        assert!(guard.give(2u32, 8 << 20, 128 << 20).is_none());
        assert!(guard.give(3u32, 4 << 20, 128 << 20).is_none());
    }
    // 3 spare chunks (16 MiB) + 1 active non-spare chunk (4 MiB) = 4 live chunks (20 MiB).
    let alive: [AtomicU64; 8] = [
        AtomicU64::new(0),
        AtomicU64::new(4),
        AtomicU64::new(20 << 20),
        AtomicU64::new(3),
        AtomicU64::new(16 << 20),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    let evicted = trim_spare_from(&spare, 4 << 20, &alive);
    assert_eq!(evicted, vec![(1, 4 << 20), (2, 8 << 20)]);
    assert_eq!(alive[1].load(Ordering::Relaxed), 2);
    assert_eq!(alive[2].load(Ordering::Relaxed), 8 << 20);
    assert_eq!(alive[3].load(Ordering::Relaxed), 1);
    assert_eq!(alive[4].load(Ordering::Relaxed), 4 << 20);
}

#[test]
fn sweep_aux_pool_releases_held_and_caps_finished_entries() {
    let mut pool = vec![
        (5u64, Some("lease-5"), "list-5", vec![1u32, 2]),
        (8u64, Some("lease-8"), "list-8", vec![3u32]),
        (12u64, Some("lease-12"), "list-12", vec![4u32]), // in-flight (12 > 10)
        (9u64, Some("lease-9"), "list-9", vec![5u32]),
    ];
    let mut released_held = Vec::new();
    let mut dropped_lists = Vec::new();
    let taken = sweep_aux_pool(
        &mut pool,
        10,
        1,
        true,
        |e| e.0,
        |e| {
            e.1 = None;
            released_held.extend(std::mem::take(&mut e.3));
        },
        |e| e.2,
        &mut dropped_lists,
    );
    assert_eq!(taken, Some("list-5"));
    released_held.sort_unstable();
    assert_eq!(released_held, vec![1, 2, 3, 5]);
    assert_eq!(dropped_lists.len(), 1);
    // Only 1 finished entry remains kept (with lease=None and held cleared) + 1 in-flight entry.
    assert_eq!(pool.len(), 2);
    assert!(pool.iter().any(|e| e.0 == 12 && !e.3.is_empty()));
    assert!(pool.iter().any(|e| e.0 < 10 && e.1.is_none() && e.3.is_empty()));
}

#[test]
fn reuse_drops_oversized_spike_capacity() {
    assert_eq!(kb_to_bytes(64), 64 << 10);
    let bound = keep_bytes();
    let mut spike: Vec<u64> = Vec::with_capacity((bound / 8) + 1024);
    spike.push(42);
    spike.reuse();
    assert!(spike.is_empty());
    assert_eq!(spike.capacity(), 0);
}

#[test]
fn device_removed_data_follows_switch_and_mark() {
    use super::dred_wanted;
    assert!(dred_wanted(Some("1"), false));
    assert!(!dred_wanted(Some("0"), true));
    assert!(!dred_wanted(Some("off"), true));
    assert!(dred_wanted(Some(""), true));
    assert!(dred_wanted(None, true));
    assert!(!dred_wanted(None, false));
}

#[test]
fn format_ram_commit_includes_mb_and_gib() {
    let line = format_ram_commit(4096u64 << 20, 5120u64 << 20);
    assert_eq!(line, "RAM 4096 MB (4.00 GiB), commit 5120 MB (5.00 GiB)");
}

#[test]
fn borderless_height_keeps_full_height_unless_composed_opt_in() {
    assert_eq!(super::borderless_height(1440, false), 1440);
    assert_eq!(super::borderless_height(1080, false), 1080);
    assert_eq!(super::borderless_height(1440, true), 1439);
    assert_eq!(super::borderless_height(0, true), 0);
}

#[test]
fn present_flags_respect_tearing_and_oversized() {
    use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING};
    assert_eq!(super::present_flags_for(true, false), DXGI_PRESENT_ALLOW_TEARING);
    assert_eq!(super::present_flags_for(true, true), DXGI_PRESENT(0));
    assert_eq!(super::present_flags_for(false, false), DXGI_PRESENT(0));
    assert_eq!(super::present_flags_for(false, true), DXGI_PRESENT(0));
}

#[test]
fn parse_present_wait_accepts_opt_in_modes_and_defaults_off() {
    assert_eq!(parse_present_wait(None), PresentWait::Off);
    assert_eq!(parse_present_wait(Some("")), PresentWait::Off);
    assert_eq!(parse_present_wait(Some("0")), PresentWait::Off);
    assert_eq!(parse_present_wait(Some(" 0 ")), PresentWait::Off);
    assert_eq!(parse_present_wait(Some("1")), PresentWait::AtPresent);
    assert_eq!(parse_present_wait(Some(" 1 ")), PresentWait::AtPresent);
    assert_eq!(parse_present_wait(Some("3")), PresentWait::BeforeNextSubmit);
    assert_eq!(parse_present_wait(Some(" 3 ")), PresentWait::BeforeNextSubmit);
    assert_eq!(parse_present_wait(Some("2")), PresentWait::Off);
    assert_eq!(parse_present_wait(Some("on")), PresentWait::Off);
}

#[test]
fn boost_mmcss_games_runs_cleanly_and_drops_guard_on_worker_thread() {
    let joined = std::thread::spawn(|| {
        let guard = super::boost_mmcss_games();
        if !super::on_wine() {
            // On desktop Windows, avrt.dll exports resolve dynamically without static PE imports.
            assert!(super::avrt_fns().is_some());
        }
        drop(guard);
    })
    .join();
    assert!(joined.is_ok());
}

#[test]
fn is_pre_ada_nvidia_adapter_identifies_turing_and_ampere_only() {
    for (device_id, name) in [
        (0x1e04, "NVIDIA GeForce RTX 2080 Ti"),
        (0x1f08, "NVIDIA GeForce RTX 2060"),
        (0x20b0, "NVIDIA A100-SXM4-40GB"),
        (0x20b5, "NVIDIA A100 80GB PCIe"),
        (0x2182, "NVIDIA GeForce GTX 1660 Ti"),
        (0x2208, "NVIDIA GeForce RTX 3080 Ti"),
        (0x2230, "NVIDIA RTX A6000"),
        (0x2420, "NVIDIA GeForce RTX 3080 Ti Laptop GPU"),
        (0x2484, "NVIDIA GeForce RTX 3070"),
        (0x2503, "NVIDIA GeForce RTX 3060"),
    ] {
        assert!(is_pre_ada_nvidia_adapter(0x10de, device_id, name), "{device_id:#x} {name}");
    }

    for (device_id, name) in [
        (0x2684, "NVIDIA GeForce RTX 4090"),
        (0x2704, "NVIDIA GeForce RTX 4080"),
        (0x2782, "NVIDIA GeForce RTX 4070 Ti"),
        (0x2882, "NVIDIA GeForce RTX 4060"),
        (0x2b85, "NVIDIA GeForce RTX 5090"),
        (0x2c05, "NVIDIA GeForce RTX 5070 Ti"),
    ] {
        assert!(!is_pre_ada_nvidia_adapter(0x10de, device_id, name), "{device_id:#x} {name}");
    }

    assert!(!is_pre_ada_nvidia_adapter(0x1002, 0x744c, "AMD Radeon RX 7900 XTX"));
    assert!(!is_pre_ada_nvidia_adapter(0x8086, 0xe20b, "Intel(R) Arc(TM) B580 Graphics"));

    assert!(is_pre_ada_nvidia_adapter(0x10de, 0, "NVIDIA GeForce RTX 3080"));
    assert!(is_pre_ada_nvidia_adapter(0x10de, 0, "NVIDIA GeForce RTX 2070 SUPER"));
    assert!(is_pre_ada_nvidia_adapter(0x10de, 0, "NVIDIA RTX A5000"));
    assert!(!is_pre_ada_nvidia_adapter(0x10de, 0, "NVIDIA GeForce RTX 4080"));
    assert!(!is_pre_ada_nvidia_adapter(0x10de, 0, "NVIDIA GeForce RTX 5080"));
    assert!(!is_pre_ada_nvidia_adapter(0x10de, 0, "NVIDIA RTX 4000 Ada Generation"));
}
