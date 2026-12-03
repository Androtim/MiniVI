use super::Batch;
use std::sync::Arc;

#[test]
fn a_texture_is_checked_once_per_submission() {
    let mut batch = Batch::default();
    let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
    // The first list sampling each texture checks it ...
    assert!(batch.texture_due(&a));
    assert!(batch.texture_due(&b));
    // ... later lists of the same submission do not.
    assert!(!batch.texture_due(&a));
    assert!(!batch.texture_due(&a.clone()));
    assert!(!batch.texture_due(&b));
}

#[test]
fn title_writes_make_textures_due_again() {
    let mut batch = Batch::default();
    let a = Arc::new(1u32);
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A copy into title memory or work that may write it may have
    // changed the texture's memory.
    batch.title_written();
    assert!(batch.texture_due(&a));
    assert!(!batch.texture_due(&a));
    // A fresh submission starts over.
    let mut next = Batch::default();
    assert!(next.texture_due(&a));
}

/// The hashing a submission does for textures in physical-page memory,
/// with every list checking the textures it samples (before) and with
/// each checked once (after). Run with
/// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
#[test]
#[ignore = "benchmark"]
fn texture_checks_per_submission() {
    const TEXTURES: usize = 48;
    const SIZE: usize = 4 << 20;
    const LISTS: usize = 12;
    let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
        .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
        .collect();
    let submit = |dedupe: bool| {
        let mut batch = Batch::default();
        let mut hashed = 0usize;
        let started = std::time::Instant::now();
        for _ in 0..LISTS {
            for t in &textures {
                if !dedupe || batch.texture_due(t) {
                    std::hint::black_box(blake3::hash(t));
                    hashed += 1;
                }
            }
        }
        (started.elapsed(), hashed)
    };
    submit(false); // warm up
    let (before, n_before) = submit(false);
    let (after, n_after) = submit(true);
    assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
    println!(
        "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
         before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
        SIZE >> 20,
        before.as_secs_f64() / after.as_secs_f64()
    );
}

#[test]
fn vram_idle_ms_scales_with_pressure() {
    let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
    let keeps = |memory| super::vram_idle_for(memory, true);
    let gib = 1024 * 1024 * 1024;
    assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
    assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
    assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
    assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
    assert_eq!(keeps(None), 5_000);
    // Normal (< 75%)
    assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
    assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
    // Moderate (75%..85%)
    assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
    assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
    // High (>= 85%, including over-budget)
    assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
    assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
    // Missing or zero budget falls back to normal
    assert_eq!(vram_idle_ms(None), 5_000);
    assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
}

#[test]
fn textures_are_kept_while_the_card_has_room() {
    use super::vram_keep;
    let gib = 1 << 30;
    assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
    // Past it: the longest idle ones, enough to come down to 85 %.
    let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
    assert_eq!((ms, bytes), (5_000, 5 * gib));
    assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
    assert_eq!(vram_keep(0, 7).0, 5_000);
    // Around a line of 93 % instead: kept under 91 %, down to 88 %.
    use super::vram_keep_below;
    assert_eq!(vram_keep_below(100 * gib, 90 * gib, 93 * gib).0, 600_000);
    assert_eq!(vram_keep_below(100 * gib, 92 * gib, 93 * gib), (5_000, 4 * gib));
    assert_eq!(vram_keep_below(100 * gib, 99 * gib, 93 * gib), (1_500, 11 * gib));
}

#[test]
fn ram_idle_ms_scales_with_pressure() {
    let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
    assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
    assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
    assert_eq!(super::ram_idle_for(None, true), 10_000);
    let gib = 1024 * 1024 * 1024;
    // Normal (>= 4 GiB)
    assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
    assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
    // Moderate (2 GiB..4 GiB)
    assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
    assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
    // High (< 2 GiB)
    assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
    assert_eq!(ram_idle_ms(Some(0)), 2_000);
    // Missing falls back to normal
    assert_eq!(ram_idle_ms(None), 10_000);
}

#[test]
fn deferred_clear_reuses_warm_capacity_and_clamps_spikes() {
    let mut d = super::Deferred::default();
    for i in 0..64usize {
        d.bound.insert(i);
        d.textures.insert(i);
    }
    for i in 0..128usize {
        d.refreshed.insert((i, i * 64, 64));
    }
    for i in 0..32usize {
        d.filled.insert((i * 16, 16), i as u64);
    }
    d.budget_zeroed = true;
    d.indirect_readable = 0x1234;
    d.clear();
    assert!(d.bound.is_empty() && d.bound.capacity() >= 64);
    assert!(d.textures.is_empty() && d.textures.capacity() >= 64);
    assert!(d.refreshed.is_empty() && d.refreshed.capacity() >= 128);
    assert!(d.filled.is_empty() && d.filled.capacity() >= 32);
    assert!(!d.budget_zeroed);
    assert_eq!(d.indirect_readable, 0);

    for i in 0..5000usize {
        d.refreshed.insert((i, i * 64, 64));
    }
    d.clear();
    assert!(d.refreshed.is_empty() && d.refreshed.capacity() < 5000);
}

#[test]
fn small_card_planned_budget_reserves_headroom_only_below_threshold() {
    use super::{DEFAULT_SMALL_CARD_HEADROOM_MB, SMALL_CARD_BUDGET, planned_budget};
    const MIB: u64 = 1 << 20;
    let headroom = DEFAULT_SMALL_CARD_HEADROOM_MB * MIB;
    assert_eq!(headroom, 640 * MIB);

    // 8 GB card under 4K DLSS Quality (budget ~6,654 MB): plans 640 MB lower.
    assert_eq!(planned_budget(6654 * MIB, None, headroom), 6014 * MIB);
    // Boundary <= 7500 MB triggers headroom; > 7500 MB (e.g. 12 GB/16 GB) stays untouched.
    assert_eq!(planned_budget(SMALL_CARD_BUDGET, None, headroom), 7500 * MIB - headroom);
    assert_eq!(planned_budget(7501 * MIB, None, headroom), 7501 * MIB);
    assert_eq!(planned_budget(11_000 * MIB, None, headroom), 11_000 * MIB);
    // Explicit user cap overrides automatic headroom; headroom 0 disables; 2 GiB floor applies.
    assert_eq!(planned_budget(6654 * MIB, Some(5120 * MIB), headroom), 5120 * MIB);
    assert_eq!(planned_budget(6654 * MIB, Some(8192 * MIB), headroom), 6654 * MIB);
    assert_eq!(planned_budget(6654 * MIB, None, 0), 6654 * MIB);
    assert_eq!(planned_budget(2300 * MIB, None, headroom), 2048 * MIB);
    assert_eq!(planned_budget(0, None, headroom), 0);
}
