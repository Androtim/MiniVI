use std::cell::RefCell;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};

use super::*;

const PSO: &str = "0123456789abcdef0123456789abcdef";
const A: WindowsIdentity = WindowsIdentity {
    adapter: [0xA1; 32],
    driver: 10,
    pix: false,
};
const BLOB_A: &[u8] = b"driver blob made by A";
const BLOB_B: &[u8] = b"driver blob made by B";

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("larp-pso-test-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Call<T> {
    Accepted(T),
    Rejected(T),
    Compiled,
}

#[derive(Default)]
struct Driver(RefCell<Vec<Call<Vec<u8>>>>);

impl Driver {
    fn request(&self, store: &Store, own: &[u8], warmup: bool) -> bool {
        let (result, skipped) = unless_on_disk(warmup, || {
            pipeline_in(
                Some(store),
                PSO,
                "graphics",
                |cached| {
                    let mut calls = self.0.borrow_mut();
                    match cached {
                        Some(cached) if cached == own => {
                            calls.push(Call::Accepted(cached.to_vec()))
                        }
                        Some(cached) => {
                            calls.push(Call::Rejected(cached.to_vec()));
                            return Err(E_INVALIDARG.into());
                        }
                        None => calls.push(Call::Compiled),
                    }
                    Ok(Arc::<[u8]>::from(own))
                },
                |pso| Ok(pso.clone()),
            )
        });
        if skipped {
            assert_eq!(result.unwrap_err().code(), E_ABORT);
        } else {
            assert_eq!(&*result.unwrap(), own);
        }
        skipped
    }

    fn assert_calls(&self, expected: &[Call<&[u8]>]) {
        let calls = self.0.take();
        let actual: Vec<_> = calls
            .iter()
            .map(|call| match call {
                Call::Accepted(blob) => Call::Accepted(blob.as_slice()),
                Call::Rejected(blob) => Call::Rejected(blob.as_slice()),
                Call::Compiled => Call::Compiled,
            })
            .collect();
        assert_eq!(actual, expected);
    }
}

fn disk(root: &Path, identity: WindowsIdentity) -> Store {
    Store::new(root, Scope::NativeWindows(Some(identity)))
}

fn entry(store: &Store) -> PathBuf {
    path_of(store.entries.as_deref().unwrap(), PSO)
}

fn await_persistence(store: &Store, blob: &[u8]) {
    let path = entry(store);
    let bytes = [header(blob).as_slice(), blob].concat();
    let began = Instant::now();
    loop {
        if fs::read(&path).is_ok_and(|actual| actual == bytes) {
            break;
        }
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "entry did not reach disk: {path:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn a_b_a(identity_b: WindowsIdentity) {
    let scratch = Scratch::new();
    let driver = Driver::default();

    let a = disk(&scratch.0, A);
    assert!(
        !driver.request(&a, BLOB_A, true),
        "A's initial warmup must miss"
    );
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let b = disk(&scratch.0, identity_b);
    assert!(
        !b.on_disk(PSO),
        "A's on-disk blob must not be a warmup hit for B"
    );
    assert!(!driver.request(&b, BLOB_B, true));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&b, BLOB_B);
    drop(b);

    // Reopen with empty in-memory queues. Both entries must survive on disk.
    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    for (store, blob) in [(&a, BLOB_A), (&b, BLOB_B)] {
        assert!(
            driver.request(store, blob, true),
            "warmup must find this configuration's file"
        );
        driver.assert_calls(&[]);
        assert!(!driver.request(store, blob, false));
        driver.assert_calls(&[Call::Accepted(blob)]);
    }
}

#[test]
fn blob_names_are_content_addressed_and_deterministic() {
    let root = b"root-signature-bytes";
    let vs = b"vs-dxil-bytes";
    let ps = b"ps-dxil-bytes";
    let state = "graphics-state-text";

    let a = name("graphics", root, &[vs, ps], state);
    let b = name("graphics", root, &[vs, ps], state);
    assert_eq!(a, b);
    assert_eq!(a.len(), 32);

    // Sensitive to kind, root signature, shader bytecode, and state.
    assert_ne!(a, name("mesh triangles", root, &[vs, ps], state));
    assert_ne!(a, name("graphics", b"other-root", &[vs, ps], state));
    assert_ne!(a, name("graphics", root, &[b"vs-dxil-v2", ps], state));
    assert_ne!(a, name("graphics", root, &[vs, ps], "other-state"));
}

#[test]
fn blob_header_validates_tag_length_and_hash() {
    let blob = b"synthetic-vkd3d-or-d3d12-pso-blob";
    let hdr = header(blob);
    assert_eq!(&hdr[..8], TAG);
    assert_eq!(u64::from_le_bytes(hdr[8..16].try_into().unwrap()), blob.len() as u64);
    assert_eq!(&hdr[16..], &blake3::hash(blob).as_bytes()[..16]);
}

#[test]
fn queue_budget_applies_backpressure_and_allows_single_oversized_entry() {
    let budget = Arc::new(QueueBudget::new(1024));
    // Single entry larger than budget succeeds when queue is empty.
    budget.acquire(2048);
    budget.release(2048);

    // Fill 700 bytes; acquiring another 600 must block until 700 is released.
    budget.acquire(700);
    let acquired = Arc::new(AtomicBool::new(false));
    let b2 = budget.clone();
    let a2 = acquired.clone();
    let handle = std::thread::spawn(move || {
        b2.acquire(600);
        a2.store(true, Ordering::Release);
        b2.release(600);
    });
    std::thread::sleep(Duration::from_millis(30));
    assert!(!acquired.load(Ordering::Acquire));
    budget.release(700);
    handle.join().unwrap();
    assert!(acquired.load(Ordering::Acquire));
    assert_eq!(*budget.used.lock().unwrap(), 0);
}

#[test]
fn adapter_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity {
        adapter: [0xB2; 32],
        ..A
    });
}

#[test]
fn driver_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { driver: 20, ..A });
}

#[test]
fn pix_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { pix: true, ..A });
}

#[test]
fn keep_is_a_noop_when_entries_is_none() {
    let scratch = Scratch::new();
    let store = Store::new(&scratch.0, Scope::NativeWindows(None));
    assert!(store.entries.is_none());

    keep(&store, PSO, Arc::from(BLOB_A), false);

    assert!(store.pending.lock().unwrap().is_empty());
    assert!(!store.on_disk(PSO));
    assert_eq!(fs::read_dir(&scratch.0).unwrap().count(), 0);
}

#[test]
fn legacy_windows_blobs_are_ignored_and_unscoped_identity_skips_cache() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let legacy_blobs = [
        ("blobs", b"legacy default blob".as_slice()),
        ("blobs-pix", b"legacy PIX blob".as_slice()),
    ];
    for (folder, blob) in legacy_blobs {
        write(&scratch.0.join(folder), PSO, blob, false);
    }

    let unscoped = Store::new(&scratch.0, Scope::NativeWindows(None));
    assert!(unscoped.entries.is_none());
    assert!(!driver.request(&unscoped, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    // Without a scoped directory, keep() is a no-op and does not leak into pending.
    assert!(unscoped.pending.lock().unwrap().is_empty());
    assert!(!unscoped.on_disk(PSO));
    assert!(!driver.request(&unscoped, BLOB_B, false));
    driver.assert_calls(&[Call::Compiled]);
    assert_eq!(
        fs::read_dir(&scratch.0).unwrap().count(),
        legacy_blobs.len()
    );

    for pix in [false, true] {
        let store = disk(&scratch.0, WindowsIdentity { pix, ..A });
        assert!(!driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, BLOB_A);
    }
    for (folder, blob) in legacy_blobs {
        assert_eq!(
            fs::read(path_of(&scratch.0.join(folder), PSO)).unwrap(),
            [header(blob).as_slice(), blob].concat()
        );
    }
}

#[test]
fn corrupt_or_refused_blob_is_repaired_once_and_other_scope_stays_warm() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let identity_b = WindowsIdentity { driver: 20, ..A };
    for (identity, blob) in [(A, BLOB_A), (identity_b, BLOB_B)] {
        let store = disk(&scratch.0, identity);
        driver.request(&store, blob, false);
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, blob);
    }

    let a = disk(&scratch.0, A);
    let path = entry(&a);
    let mut broken = fs::read(&path).unwrap();
    broken[HEADER] ^= 1;
    fs::write(&path, broken).unwrap();
    assert!(
        a.on_disk(PSO),
        "prewarm stat still sees a file of the expected size"
    );
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Compiled]); // The failed checksum stopped the driver call.
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);

    let incompatible = b"intact blob the test driver will reject";
    write(a.entries.as_deref().unwrap(), PSO, incompatible, true);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Rejected(incompatible), Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    driver.request(&a, BLOB_A, false);
    driver.request(&b, BLOB_B, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A), Call::Accepted(BLOB_B)]);
}

#[test]
fn truncated_or_empty_blob_is_not_indexed_and_gets_replaced_by_writer() {
    for invalid in [&[][..], &vec![0u8; HEADER][..]] {
        let scratch = Scratch::new();
        let driver = Driver::default();
        let probe = disk(&scratch.0, A);
        let path = entry(&probe);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, invalid).unwrap();
        drop(probe);

        let store = disk(&scratch.0, A);
        assert!(
            !store.on_disk(PSO),
            "scan_known_on_disk must ignore empty or header-only blob files (len={})",
            invalid.len()
        );
        assert!(!driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, BLOB_A);
        assert!(store.on_disk(PSO));

        let reopened = disk(&scratch.0, A);
        assert!(reopened.on_disk(PSO));
        assert!(!driver.request(&reopened, BLOB_A, false));
        driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    }
}

#[test]
fn scan_on_disk_ignores_malformed_bucket_names() {
    let scratch = Scratch::new();
    let probe = disk(&scratch.0, A);
    let dir = probe.entries.as_deref().unwrap().to_path_buf();
    drop(probe);

    let payload = [header(BLOB_A).as_slice(), BLOB_A].concat();
    let bad_cases = [
        ("0", "123456789abcdef0123456789abcdef"),
        ("zz", "23456789abcdef0123456789abcdef"),
        ("AB", "23456789abcdef0123456789abcdef"),
    ];
    for (bucket, file) in bad_cases {
        let bdir = dir.join(bucket);
        fs::create_dir_all(&bdir).unwrap();
        fs::write(bdir.join(file), &payload).unwrap();
    }

    let store = disk(&scratch.0, A);
    assert!(!store.on_disk(PSO));
    assert!(!store.on_disk("zz23456789abcdef0123456789abcdef"));
    assert!(!store.on_disk("AB23456789abcdef0123456789abcdef"));

    write(&dir, PSO, BLOB_A, false);
    let reopened = disk(&scratch.0, A);
    assert!(reopened.on_disk(PSO));
}

#[test]
fn wine_preserves_existing_blob_paths_and_reads() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let build = "0123456789abcdef";
    for (pix, vkd3d, folder) in [
        (false, None, "blobs"),
        (false, Some(build), "blobs-0123456789abcdef"),
        (true, Some(build), "blobs-pix"),
    ] {
        let legacy = scratch.0.join(folder);
        write(&legacy, PSO, BLOB_A, false);
        let store = Store::new(&scratch.0, Scope::Wine { pix, vkd3d });
        assert_eq!(store.entries.as_deref(), Some(legacy.as_path()));
        assert!(driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[]);
        driver.request(&store, BLOB_A, false);
        driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    }
}

/// The only user of [`in_play`] among the tests, so no other test writes
/// these counters.
#[test]
fn in_play_splits_creations_from_their_blob_and_compiled() {
    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    let driver = Driver::default();
    let (before_from_blob, before_compiled) = in_play_counts();

    // No entry yet: compiled without one, its blob kept for the next.
    in_play(|| driver.request(&store, BLOB_A, false));
    // The kept blob: created from it.
    in_play(|| driver.request(&store, BLOB_A, false));
    driver.assert_calls(&[Call::Compiled, Call::Accepted(BLOB_A)]);

    let (from_blob, compiled) = in_play_counts();
    assert_eq!(compiled.n, before_compiled.n + 1);
    assert_eq!(from_blob.n, before_from_blob.n + 1);
    assert!(compiled.total_ms >= before_compiled.total_ms);
    assert!(from_blob.total_ms >= before_from_blob.total_ms);

    // Outside `in_play` a creation is not counted.
    driver.request(&store, BLOB_A, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    assert_eq!(in_play_counts(), (from_blob, compiled));
}

#[test]
fn unless_on_disk_resets_warming_state_if_make_panics() {
    let scratch = Scratch::new();
    let probe = disk(&scratch.0, A);
    write(probe.entries.as_deref().unwrap(), PSO, BLOB_A, false);
    drop(probe);

    let store = disk(&scratch.0, A);
    assert!(store.on_disk(PSO));

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        unless_on_disk(true, || -> () {
            WARMING.set((true, true));
            panic!("boom during host pipeline creation");
        });
    }));
    assert!(panicked.is_err());
    assert_eq!(WARMING.get(), (false, false));
    assert!(!passed_over());

    // A subsequent direct host() / pipeline_in() call without unless_on_disk
    // (such as a Warm::Skip concurrent-ask remake) must NOT be treated as warming.
    let direct = pipeline_in(
        Some(&store),
        PSO,
        "graphics",
        |cached| {
            assert_eq!(cached, Some(BLOB_A));
            Ok(Arc::<[u8]>::from(BLOB_A))
        },
        |pso| Ok(pso.clone()),
    );
    assert_eq!(&*direct.unwrap(), BLOB_A);
    assert!(!passed_over());
    assert_eq!(WARMING.get(), (false, false));
}

#[test]
fn raw_blob_bytes_handles_null_empty_oversize_and_valid_slices() {
    let payload = b"vkd3d-cached-pso";
    // SAFETY: null, zero and oversize inputs return `&[]` without dereferencing `ptr`; the
    // last call reads `payload`, a static of `payload.len()` bytes.
    unsafe {
        assert!(raw_blob_bytes(std::ptr::null(), 0).is_empty());
        assert!(raw_blob_bytes(std::ptr::null(), 64).is_empty());
        assert!(raw_blob_bytes(payload.as_ptr(), 0).is_empty());
        assert!(raw_blob_bytes(payload.as_ptr(), usize::MAX).is_empty());
        // The first length over the bound: the bound is `isize::MAX`, not anything above it.
        assert!(raw_blob_bytes(payload.as_ptr(), isize::MAX as usize + 1).is_empty());
        assert_eq!(raw_blob_bytes(payload.as_ptr(), payload.len()), payload);
    }
}
