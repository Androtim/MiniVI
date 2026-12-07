use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use super::*;

static LOCK: Mutex<()> = Mutex::new(());

struct StateGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    started: u64,
    finished: u64,
    registering: u64,
    retired_contiguous: u64,
}

impl StateGuard {
    fn clear_thread_hooks() {
        ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
            let _ = slot.take();
        });
        RETIRE_ENTRY_HOOK.with(|slot| {
            let _ = slot.take();
        });
        RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
            let _ = slot.take();
        });
    }

    fn enter(started: u64, finished: u64) -> Self {
        let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        Self::clear_thread_hooks();
        let prev_started = STARTED.swap(started, Ordering::SeqCst);
        let prev_finished = FINISHED.swap(finished, Ordering::SeqCst);
        let prev_registering = REGISTERING.swap(0, Ordering::SeqCst);
        let retired_contiguous = {
            let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            let prev = win.retired_contiguous;
            win.retired_contiguous = 0;
            win.retired_out_of_order.clear();
            win.active.clear();
            win.pending_retired.clear();
            win.pending_release.clear();
            prev
        };
        {
            let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            let mut release = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
            retired.clear();
            release.clear();
            RETIRED_QUEUED.store(0, Ordering::SeqCst);
        }
        Self {
            _lock: lock,
            started: prev_started,
            finished: prev_finished,
            registering: prev_registering,
            retired_contiguous,
        }
    }
}

impl Drop for StateGuard {
    fn drop(&mut self) {
        Self::clear_thread_hooks();
        {
            let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            let mut release = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
            retired.clear();
            release.clear();
            RETIRED_QUEUED.store(0, Ordering::SeqCst);
        }
        {
            let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            win.active.clear();
            win.retired_out_of_order.clear();
            win.pending_retired.clear();
            win.pending_release.clear();
            win.retired_contiguous = self.retired_contiguous;
        }
        REGISTERING.store(self.registering, Ordering::SeqCst);
        STARTED.store(self.started, Ordering::SeqCst);
        FINISHED.store(self.finished, Ordering::SeqCst);
    }
}

struct FlagOnDrop(Arc<AtomicBool>);
impl Drop for FlagOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn wait_for_flag(flag: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !flag.load(Ordering::SeqCst) {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::yield_now();
    }
    true
}

#[test]
fn execute_own_active_guard_defers_retire_until_submission_finishes() {
    let _state = StateGuard::enter(10, 10);

    // Idle: immediate drop when no submit/execute_own is active and STARTED <= FINISHED.
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
    let idle = Arc::new(AtomicBool::new(false));
    retire(FlagOnDrop(idle.clone()));
    assert!(idle.load(Ordering::SeqCst));

    // Simulate `execute_own` active before `STARTED` advances (`started == finished == 10`).
    let retired = Arc::new(AtomicBool::new(false));
    let retired_release = Arc::new(AtomicBool::new(false));
    let guard = enter_submit_guard();
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);

    retire(FlagOnDrop(retired.clone()));
    retire_release(64, FlagOnDrop(retired_release.clone()));
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));

    // Advancing `STARTED` to 11 drains pending items and stamps them 11.
    assert_eq!(guard.advance_started(), 11);
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

    // `bury(10)` must keep items stamped for submission 11; `bury(11)` drops them.
    bury(10);
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));

    FINISHED.store(11, Ordering::SeqCst);
    bury(11);
    assert!(retired.load(Ordering::SeqCst));
    assert!(wait_for_flag(&retired_release));

    // Unwind inside guarded scope releases pending items without stranding when idle.
    let unwound = Arc::new(AtomicBool::new(false));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = enter_submit_guard();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
        retire(FlagOnDrop(unwound.clone()));
        panic!("simulated unwind before STARTED");
    }));
    assert!(panicked.is_err());
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
    assert!(unwound.load(Ordering::SeqCst));
}

#[test]
fn execute_own_active_guard_concurrent_retire_in_pre_started_window() {
    let _state = StateGuard::enter(20, 20);
    let entered_window = Arc::new(Barrier::new(2));
    let retired_queued = Arc::new(Barrier::new(2));
    let retired = Arc::new(AtomicBool::new(false));
    let retired_release = Arc::new(AtomicBool::new(false));

    let submitter = {
        let entered_window = Arc::clone(&entered_window);
        let retired_queued = Arc::clone(&retired_queued);
        std::thread::spawn(move || {
            let guard = enter_submit_guard();
            entered_window.wait();
            retired_queued.wait();
            assert_eq!(guard.advance_started(), 21);
        })
    };

    entered_window.wait();
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
    retire(FlagOnDrop(retired.clone()));
    retire_release(128, FlagOnDrop(retired_release.clone()));
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));
    retired_queued.wait();
    submitter.join().unwrap();

    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
    assert_eq!(STARTED.load(Ordering::SeqCst), 21);

    bury(20);
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));

    FINISHED.store(21, Ordering::SeqCst);
    bury(21);
    assert!(retired.load(Ordering::SeqCst));
    assert!(wait_for_flag(&retired_release));
}

#[test]
fn execute_own_active_guard_covers_multiple_concurrent_submitters_and_barging() {
    let _state = StateGuard::enter(30, 30);
    let both_entered = Arc::new(Barrier::new(3));
    let release_t1 = Arc::new(Barrier::new(2));
    let release_t2 = Arc::new(Barrier::new(2));
    let retired = Arc::new(AtomicBool::new(false));
    let retired_release = Arc::new(AtomicBool::new(false));

    let t1 = {
        let both_entered = Arc::clone(&both_entered);
        let release_t1 = Arc::clone(&release_t1);
        std::thread::spawn(move || {
            let g1 = enter_submit_guard();
            both_entered.wait();
            release_t1.wait();
            assert_eq!(g1.advance_started(), 32);
        })
    };
    let t2 = {
        let both_entered = Arc::clone(&both_entered);
        let release_t2 = Arc::clone(&release_t2);
        std::thread::spawn(move || {
            let g2 = enter_submit_guard();
            both_entered.wait();
            release_t2.wait();
            assert_eq!(g2.advance_started(), 33);
        })
    };

    both_entered.wait();
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 2);
    retire(FlagOnDrop(retired.clone()));
    retire_release(128, FlagOnDrop(retired_release.clone()));
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));

    // Third submitter enters AFTER retire and barges ahead to claim submission 31 first.
    let barger = enter_submit_guard();
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 3);
    assert_eq!(barger.advance_started(), 31);
    FINISHED.store(31, Ordering::SeqCst);
    bury(31);
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));

    // T1 advances to 32 while T2 is still pre-STARTED; objects remain protected through 32.
    release_t1.wait();
    t1.join().unwrap();
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
    FINISHED.store(32, Ordering::SeqCst);
    bury(32);
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));

    // T2 finally claims 33; pending items stamp at 33 and survive until 33 completes.
    release_t2.wait();
    t2.join().unwrap();
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
    assert_eq!(STARTED.load(Ordering::SeqCst), 33);
    bury(32);
    assert!(!retired.load(Ordering::SeqCst));
    assert!(!retired_release.load(Ordering::SeqCst));

    FINISHED.store(33, Ordering::SeqCst);
    bury(33);
    assert!(retired.load(Ordering::SeqCst));
    assert!(wait_for_flag(&retired_release));
}

#[test]
fn execute_own_retire_synchronizes_with_mid_registration_guard_entry() {
    fn check_mid_registration_window(
        base: u64,
        stage: GuardHookStage,
        do_retire: impl FnOnce(FlagOnDrop),
    ) {
        let _state = StateGuard::enter(base, base);
        let guard_paused = Arc::new(Barrier::new(2));
        let retire_entered = Arc::new(Barrier::new(2));
        let guard_ready = Arc::new(Barrier::new(2));
        let before_advance = Arc::new(Barrier::new(2));
        let dropped = Arc::new(AtomicBool::new(false));

        let submitter = {
            let guard_paused = Arc::clone(&guard_paused);
            let retire_entered = Arc::clone(&retire_entered);
            let guard_ready = Arc::clone(&guard_ready);
            let before_advance = Arc::clone(&before_advance);
            std::thread::spawn(move || {
                ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                    slot.set(Some((
                        stage,
                        Box::new(move || {
                            assert_eq!(registering_count(), 1);
                            if stage == GuardHookStage::BeforeLock {
                                assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
                            }
                            guard_paused.wait();
                            retire_entered.wait();
                            for _ in 0..64 {
                                std::thread::yield_now();
                            }
                        }),
                    )));
                });
                let guard = enter_submit_guard();
                guard_ready.wait();
                before_advance.wait();
                assert_eq!(guard.advance_started(), base + 1);
            })
        };

        guard_paused.wait();
        assert!(try_enter_idle_retire_gate().is_none());
        RETIRE_ENTRY_HOOK.with(|slot| {
            slot.set(Some(Box::new(move || {
                assert!(try_enter_idle_retire_gate().is_none());
                retire_entered.wait();
            })));
        });

        do_retire(FlagOnDrop(Arc::clone(&dropped)));
        assert!(!dropped.load(Ordering::SeqCst));
        guard_ready.wait();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
        assert_eq!(retired_waiting(), 1);

        before_advance.wait();
        submitter.join().unwrap();

        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
        bury(base);
        assert!(!dropped.load(Ordering::SeqCst));

        FINISHED.store(base + 1, Ordering::SeqCst);
        bury(base + 1);
        assert!(wait_for_flag(&dropped));
        assert_eq!(retired_waiting(), 0);
    }

    for (i, stage) in [
        GuardHookStage::BeforeLock,
        GuardHookStage::AfterLock,
        GuardHookStage::AfterActivePush,
    ]
    .into_iter()
    .enumerate()
    {
        let base = 40 + (i as u64) * 20;
        check_mid_registration_window(base, stage, retire);
        check_mid_registration_window(base + 10, stage, |item| retire_release(128, item));
    }
}

#[test]
fn idle_fast_path_is_genuinely_lock_free_when_mutexes_are_held() {
    let _state = StateGuard::enter(120, 120);
    {
        let gate = try_enter_idle_retire_gate();
        assert!(gate.is_some());
        assert_eq!(retire_gate_depth(), 1);
    }
    assert_eq!(retire_gate_depth(), 0);
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

    let all_locked = Arc::new(Barrier::new(2));
    let release_all_locks = Arc::new(Barrier::new(2));

    let holder = {
        let all_locked = Arc::clone(&all_locked);
        let release_all_locks = Arc::clone(&release_all_locks);
        std::thread::spawn(move || {
            let win = SUBMIT_WINDOW.lock().unwrap();
            let retired = RETIRED.lock().unwrap();
            let release = RETIRED_RELEASE.lock().unwrap();
            all_locked.wait();
            release_all_locks.wait();
            drop((release, retired, win));
        })
    };

    all_locked.wait();

    // `retire`, `retire_release`, and `retired_waiting` must all complete
    // without locking `SUBMIT_WINDOW`, `RETIRED`, or `RETIRED_RELEASE` when
    // truly idle (all three mutexes are currently held by `holder`).
    let dropped_retired = Arc::new(AtomicBool::new(false));
    let dropped_release = Arc::new(AtomicBool::new(false));
    retire(FlagOnDrop(Arc::clone(&dropped_retired)));
    retire_release(64, FlagOnDrop(Arc::clone(&dropped_release)));
    assert!(dropped_retired.load(Ordering::SeqCst));
    assert!(dropped_release.load(Ordering::SeqCst));
    assert_eq!(retire_gate_depth(), 0);
    assert_eq!(retired_waiting(), 0);
    {
        // Holding an idle retire gate must not cause `retired_waiting()` to
        // fall back to locking `SUBMIT_WINDOW` / `RETIRED` / `RETIRED_RELEASE`.
        let _gate = try_enter_idle_retire_gate().expect("idle gate should enter");
        assert_eq!(retire_gate_depth(), 1);
        assert_eq!(retired_waiting(), 0);
    }
    assert_eq!(retire_gate_depth(), 0);

    release_all_locks.wait();
    holder.join().unwrap();

    // When an item IS queued in `RETIRED` (not truly idle) while no submitter
    // is registering, `retired_waiting` must NOT falsely return `0` and must
    // still avoid locking `SUBMIT_WINDOW`.
    STARTED.store(121, Ordering::SeqCst);
    let queued = Arc::new(AtomicBool::new(false));
    retire(FlagOnDrop(Arc::clone(&queued)));
    assert!(!queued.load(Ordering::SeqCst));

    let win_locked = Arc::new(Barrier::new(2));
    let release_win = Arc::new(Barrier::new(2));
    let win_holder = {
        let win_locked = Arc::clone(&win_locked);
        let release_win = Arc::clone(&release_win);
        std::thread::spawn(move || {
            let _win = SUBMIT_WINDOW.lock().unwrap();
            win_locked.wait();
            release_win.wait();
        })
    };
    win_locked.wait();
    assert_eq!(retired_waiting(), 1);
    release_win.wait();
    win_holder.join().unwrap();

    FINISHED.store(121, Ordering::SeqCst);
    bury(121);
    assert!(queued.load(Ordering::SeqCst));
    assert_eq!(retired_waiting(), 0);
}

#[test]
fn concurrent_submit_registration_and_retire_stress_never_drops_early() {
    const MAX_RETIRES: usize = 6000;

    struct DropClearsAlive {
        idx: usize,
        alive: Arc<Vec<AtomicBool>>,
    }
    impl Drop for DropClearsAlive {
        fn drop(&mut self) {
            self.alive[self.idx].store(false, Ordering::SeqCst);
        }
    }

    let _state = StateGuard::enter(200, 200);
    let premature = Arc::new(AtomicBool::new(false));
    let alive = Arc::new(
        (0..=MAX_RETIRES)
            .map(|_| AtomicBool::new(true))
            .collect::<Vec<_>>(),
    );
    let current_slot = Arc::new(AtomicUsize::new(0));
    let start = Arc::new(Barrier::new(4));
    let done = Arc::new(AtomicBool::new(false));
    let completions = Arc::new(Mutex::new((200u64, BTreeSet::<u64>::new())));

    let mut handles = Vec::new();
    for s in 0..2usize {
        let start = Arc::clone(&start);
        let alive = Arc::clone(&alive);
        let current_slot = Arc::clone(&current_slot);
        let premature = Arc::clone(&premature);
        let completions = Arc::clone(&completions);
        handles.push(std::thread::spawn(move || {
            start.wait();
            for step in 0..1200u32 {
                let early_observed = Arc::new(AtomicUsize::new(MAX_RETIRES));
                let mode = (step as usize + s) & 3;
                if mode == 1 || mode == 2 {
                    let stage = if mode == 1 {
                        GuardHookStage::BeforeLock
                    } else {
                        GuardHookStage::AfterLock
                    };
                    let current_slot = Arc::clone(&current_slot);
                    let early_observed = Arc::clone(&early_observed);
                    ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                        slot.set(Some((
                            stage,
                            Box::new(move || {
                                early_observed
                                    .store(current_slot.load(Ordering::SeqCst), Ordering::SeqCst);
                                std::thread::yield_now();
                            }),
                        )));
                    });
                }

                let guard = enter_submit_guard();
                let early_idx = early_observed.load(Ordering::SeqCst);
                let pre_started_idx = current_slot.load(Ordering::SeqCst);
                if !alive[early_idx].load(Ordering::SeqCst)
                    || !alive[pre_started_idx].load(Ordering::SeqCst)
                {
                    premature.store(true, Ordering::SeqCst);
                }
                if step & 7 == 0 {
                    std::thread::yield_now();
                }
                if !alive[early_idx].load(Ordering::SeqCst)
                    || !alive[pre_started_idx].load(Ordering::SeqCst)
                {
                    premature.store(true, Ordering::SeqCst);
                }

                let number = guard.advance_started();
                if step & 3 == 0 {
                    std::thread::yield_now();
                }

                {
                    let mut comp = completions.lock().unwrap();
                    // `number` has not been marked completed yet, so `FINISHED < number`
                    // holds strictly here; neither `early_idx` nor `pre_started_idx`
                    // may have been dropped yet.
                    assert!(FINISHED.load(Ordering::SeqCst) < number);
                    if !alive[early_idx].load(Ordering::SeqCst)
                        || !alive[pre_started_idx].load(Ordering::SeqCst)
                    {
                        premature.store(true, Ordering::SeqCst);
                    }
                    let (settled, pending_set) = &mut *comp;
                    pending_set.insert(number);
                    loop {
                        let next = *settled + 1;
                        if !pending_set.remove(&next) {
                            break;
                        }
                        *settled = next;
                        FINISHED.store(next, Ordering::SeqCst);
                        bury(next);
                    }
                }

                // Periodically pause briefly when caught up so `try_enter_idle_retire_gate`
                // and `retired_waiting` exercise the idle lock-free path under contention.
                if step & 15 == 0 {
                    std::thread::yield_now();
                }
            }
        }));
    }

    for r in 0..2usize {
        let start = Arc::clone(&start);
        let done = Arc::clone(&done);
        let alive = Arc::clone(&alive);
        let current_slot = Arc::clone(&current_slot);
        handles.push(std::thread::spawn(move || {
            start.wait();
            let mut iter = 0u64;
            loop {
                let claimed =
                    current_slot.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                        if cur < MAX_RETIRES && (!done.load(Ordering::Relaxed) || cur < 400) {
                            Some(cur + 1)
                        } else {
                            None
                        }
                    });
                let Ok(idx) = claimed else {
                    if done.load(Ordering::Relaxed) || current_slot.load(Ordering::Relaxed) >= MAX_RETIRES {
                        break;
                    }
                    std::thread::yield_now();
                    continue;
                };
                let item = DropClearsAlive {
                    idx,
                    alive: Arc::clone(&alive),
                };
                if (iter + r as u64) & 1 == 0 {
                    retire(item);
                } else {
                    retire_release(32, item);
                }
                if iter & 15 == 0 {
                    let _ = retired_waiting();
                }
                iter += 1;
            }
        }));
    }

    for h in handles.drain(..2) {
        h.join().unwrap();
    }
    done.store(true, Ordering::SeqCst);
    for h in handles {
        h.join().unwrap();
    }

    let final_started = STARTED.load(Ordering::SeqCst);
    FINISHED.store(final_started, Ordering::SeqCst);
    bury(final_started);

    let retired_total = current_slot.load(Ordering::SeqCst);
    assert!(retired_total >= 400);
    for flag in alive.iter().take(retired_total) {
        assert!(wait_for_cleared(flag), "retired object remained stranded after final bury");
    }
    assert!(alive[MAX_RETIRES].load(Ordering::SeqCst));

    assert!(
        !premature.load(Ordering::SeqCst),
        "retired object dropped before concurrent submission finished"
    );
    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
    assert_eq!(registering_count(), 0);
    assert_eq!(retire_gate_depth(), 0);
    assert_eq!(retired_waiting(), 0);
}

#[test]
fn retire_defers_when_submitter_enters_after_zero_registering_observation() {
    fn check_after_zero_reg_race(
        base: u64,
        do_retire: impl FnOnce(FlagOnDrop) + Send + 'static,
    ) {
        let _state = StateGuard::enter(base, base);
        let zero_reg_observed = Arc::new(Barrier::new(2));
        let submitter_registered = Arc::new(Barrier::new(2));
        let before_advance = Arc::new(Barrier::new(2));
        let dropped = Arc::new(AtomicBool::new(false));

        let retirer = {
            let zero_reg_observed = Arc::clone(&zero_reg_observed);
            let submitter_registered = Arc::clone(&submitter_registered);
            let dropped = Arc::clone(&dropped);
            std::thread::spawn(move || {
                RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                    slot.set(Some(Box::new(move || {
                        assert_eq!(registering_count(), 0);
                        assert_eq!(retire_gate_depth(), 0);
                        zero_reg_observed.wait();
                        submitter_registered.wait();
                    })));
                });
                do_retire(FlagOnDrop(dropped));
            })
        };

        // Pause retiring thread strictly after observing `reg_count == 0` and before its CAS.
        zero_reg_observed.wait();

        let submitter = {
            let submitter_registered = Arc::clone(&submitter_registered);
            let before_advance = Arc::clone(&before_advance);
            std::thread::spawn(move || {
                let guard = enter_submit_guard();
                assert_eq!(registering_count(), 1);
                assert_eq!(retire_gate_depth(), 0);
                submitter_registered.wait();
                before_advance.wait();
                assert_eq!(guard.advance_started(), base + 1);
            })
        };

        // Retirer resumes, loses its gate CAS against the new submitter, and defers.
        retirer.join().unwrap();
        assert!(!dropped.load(Ordering::SeqCst));
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(registering_count(), 1);
        assert_eq!(STARTED.load(Ordering::SeqCst), base);
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
        assert_eq!(retired_waiting(), 1);

        before_advance.wait();
        submitter.join().unwrap();

        assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
        assert_eq!(registering_count(), 0);
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

        bury(base);
        assert!(!dropped.load(Ordering::SeqCst));
        assert_eq!(retired_waiting(), 1);

        FINISHED.store(base + 1, Ordering::SeqCst);
        bury(base + 1);
        assert!(wait_for_flag(&dropped));
        assert_eq!(retired_waiting(), 0);
    }

    check_after_zero_reg_race(300, retire);
    check_after_zero_reg_race(310, |item| retire_release(128, item));

    // Also cover the case where the racing submitter completes `advance_started()`
    // (`reg_count` returns to 0 while `STARTED > FINISHED`) before the paused
    // retirer retries its gate CAS: the post-CAS `STARTED <= FINISHED` check must
    // roll back `IdleRetireGateGuard` and defer until `FINISHED` catches up.
    fn check_after_zero_reg_completed_submit_race(
        base: u64,
        do_retire: impl FnOnce(FlagOnDrop) + Send + 'static,
    ) {
        let _state = StateGuard::enter(base, base);
        let zero_reg_observed = Arc::new(Barrier::new(2));
        let submit_started = Arc::new(Barrier::new(2));
        let dropped = Arc::new(AtomicBool::new(false));

        let retirer = {
            let zero_reg_observed = Arc::clone(&zero_reg_observed);
            let submit_started = Arc::clone(&submit_started);
            let dropped = Arc::clone(&dropped);
            std::thread::spawn(move || {
                RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                    slot.set(Some(Box::new(move || {
                        assert_eq!(registering_count(), 0);
                        assert_eq!(retire_gate_depth(), 0);
                        zero_reg_observed.wait();
                        submit_started.wait();
                    })));
                });
                do_retire(FlagOnDrop(dropped));
            })
        };

        zero_reg_observed.wait();

        let guard = enter_submit_guard();
        assert_eq!(guard.advance_started(), base + 1);
        assert_eq!(registering_count(), 0);
        assert_eq!(FINISHED.load(Ordering::SeqCst), base);

        submit_started.wait();
        retirer.join().unwrap();

        assert!(!dropped.load(Ordering::SeqCst));
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(registering_count(), 0);
        assert_eq!(retired_waiting(), 1);

        bury(base);
        assert!(!dropped.load(Ordering::SeqCst));

        FINISHED.store(base + 1, Ordering::SeqCst);
        bury(base + 1);
        assert!(wait_for_flag(&dropped));
        assert_eq!(retired_waiting(), 0);
    }

    check_after_zero_reg_completed_submit_race(312, retire);
    check_after_zero_reg_completed_submit_race(316, |item| retire_release(128, item));
}

#[test]
fn submitter_honors_retire_gate_until_idle_drop_completes() {
    struct PauseInDrop {
        in_drop: Arc<Barrier>,
        release_drop: Arc<Barrier>,
        drop_done: Arc<AtomicBool>,
    }

    impl Drop for PauseInDrop {
        fn drop(&mut self) {
            assert_eq!(retire_gate_depth(), 1);
            self.in_drop.wait();
            self.release_drop.wait();
            self.drop_done.store(true, Ordering::SeqCst);
        }
    }

    fn check_gate_blocks_submitter(
        base: u64,
        do_retire: impl FnOnce(PauseInDrop) + Send + 'static,
    ) {
        let _state = StateGuard::enter(base, base);
        let in_drop = Arc::new(Barrier::new(2));
        let release_drop = Arc::new(Barrier::new(2));
        let blocked_on_gate = Arc::new(AtomicBool::new(false));
        let drop_done = Arc::new(AtomicBool::new(false));
        let submit_entered = Arc::new(AtomicBool::new(false));

        let retirer = {
            let in_drop = Arc::clone(&in_drop);
            let release_drop = Arc::clone(&release_drop);
            let drop_done = Arc::clone(&drop_done);
            std::thread::spawn(move || {
                do_retire(PauseInDrop {
                    in_drop,
                    release_drop,
                    drop_done,
                });
            })
        };

        in_drop.wait();
        assert_eq!(retire_gate_depth(), 1);
        assert!(!drop_done.load(Ordering::SeqCst));

        let submitter = {
            let blocked_on_gate = Arc::clone(&blocked_on_gate);
            let drop_done = Arc::clone(&drop_done);
            let submit_entered = Arc::clone(&submit_entered);
            std::thread::spawn(move || {
                ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                    slot.set(Some((
                        GuardHookStage::BlockedOnRetireGate,
                        Box::new(move || {
                            blocked_on_gate.store(true, Ordering::SeqCst);
                        }),
                    )));
                });
                let guard = enter_submit_guard();
                let saw_drop_done = drop_done.load(Ordering::SeqCst);
                submit_entered.store(true, Ordering::SeqCst);
                assert!(
                    saw_drop_done,
                    "enter_submit_guard returned before idle drop completed"
                );
                assert_eq!(retire_gate_depth(), 0);
                assert_eq!(guard.advance_started(), base + 1);
            })
        };

        let deadline = Instant::now() + Duration::from_secs(2);
        while !blocked_on_gate.load(Ordering::SeqCst)
            && !submit_entered.load(Ordering::SeqCst)
        {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for submitter to reach retire gate"
            );
            std::thread::yield_now();
        }
        for _ in 0..128 {
            std::thread::yield_now();
        }
        let saw_blocked = blocked_on_gate.load(Ordering::SeqCst);
        let entered_early = submit_entered.load(Ordering::SeqCst);
        let drop_finished_early = drop_done.load(Ordering::SeqCst);
        let mid_reg_count = registering_count();
        let mid_gate_depth = retire_gate_depth();

        release_drop.wait();
        retirer.join().unwrap();
        submitter.join().unwrap();

        assert!(saw_blocked, "submitter did not observe active retire gate");
        assert!(!entered_early, "submitter entered while retire gate was held");
        assert!(!drop_finished_early);
        assert_eq!(mid_reg_count, 0);
        assert_eq!(mid_gate_depth, 1);

        assert!(drop_done.load(Ordering::SeqCst));
        assert!(submit_entered.load(Ordering::SeqCst));
        assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
        assert_eq!(registering_count(), 0);
        assert_eq!(retire_gate_depth(), 0);

        FINISHED.store(base + 1, Ordering::SeqCst);
        bury(base + 1);
        assert_eq!(retired_waiting(), 0);
    }

    check_gate_blocks_submitter(320, retire);
    check_gate_blocks_submitter(330, |item| retire_release(128, item));
}

#[test]
fn reentrant_idle_retire_inside_drop_does_not_deadlock() {
    struct Leaf {
        expected_depth: usize,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for Leaf {
        fn drop(&mut self) {
            assert_eq!(retire_gate_depth(), self.expected_depth);
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    struct InnerRetiresLeaf {
        inner_dropped: Arc<AtomicBool>,
        leaf_dropped: Arc<AtomicBool>,
    }

    impl Drop for InnerRetiresLeaf {
        fn drop(&mut self) {
            assert_eq!(retire_gate_depth(), 2);
            retire(Leaf {
                expected_depth: 3,
                dropped: Arc::clone(&self.leaf_dropped),
            });
            assert!(self.leaf_dropped.load(Ordering::SeqCst));
            assert_eq!(retire_gate_depth(), 2);
            self.inner_dropped.store(true, Ordering::SeqCst);
        }
    }

    struct OuterRetiresInner {
        outer_dropped: Arc<AtomicBool>,
        inner_dropped: Arc<AtomicBool>,
        leaf_dropped: Arc<AtomicBool>,
        release_leaf_dropped: Arc<AtomicBool>,
    }

    impl Drop for OuterRetiresInner {
        fn drop(&mut self) {
            assert_eq!(retire_gate_depth(), 1);
            retire(InnerRetiresLeaf {
                inner_dropped: Arc::clone(&self.inner_dropped),
                leaf_dropped: Arc::clone(&self.leaf_dropped),
            });
            assert!(self.inner_dropped.load(Ordering::SeqCst));
            assert_eq!(retire_gate_depth(), 1);

            retire_release(
                64,
                Leaf {
                    expected_depth: 2,
                    dropped: Arc::clone(&self.release_leaf_dropped),
                },
            );
            assert!(self.release_leaf_dropped.load(Ordering::SeqCst));
            assert_eq!(retire_gate_depth(), 1);
            self.outer_dropped.store(true, Ordering::SeqCst);
        }
    }

    let _state = StateGuard::enter(340, 340);
    let all_locked = Arc::new(Barrier::new(2));
    let release_all_locks = Arc::new(Barrier::new(2));
    let holder = {
        let all_locked = Arc::clone(&all_locked);
        let release_all_locks = Arc::clone(&release_all_locks);
        std::thread::spawn(move || {
            let win = SUBMIT_WINDOW.lock().unwrap();
            let retired = RETIRED.lock().unwrap();
            let release = RETIRED_RELEASE.lock().unwrap();
            all_locked.wait();
            release_all_locks.wait();
            drop((release, retired, win));
        })
    };
    all_locked.wait();

    let outer_dropped = Arc::new(AtomicBool::new(false));
    let inner_dropped = Arc::new(AtomicBool::new(false));
    let leaf_dropped = Arc::new(AtomicBool::new(false));
    let release_leaf_dropped = Arc::new(AtomicBool::new(false));

    retire(OuterRetiresInner {
        outer_dropped: Arc::clone(&outer_dropped),
        inner_dropped: Arc::clone(&inner_dropped),
        leaf_dropped: Arc::clone(&leaf_dropped),
        release_leaf_dropped: Arc::clone(&release_leaf_dropped),
    });

    assert!(outer_dropped.load(Ordering::SeqCst));
    assert!(inner_dropped.load(Ordering::SeqCst));
    assert!(leaf_dropped.load(Ordering::SeqCst));
    assert!(release_leaf_dropped.load(Ordering::SeqCst));
    assert_eq!(retire_gate_depth(), 0);
    assert_eq!(registering_count(), 0);
    assert_eq!(retired_waiting(), 0);

    release_all_locks.wait();
    holder.join().unwrap();

    // Panic inside an idle `Drop::drop` must still unwind `IdleRetireGateGuard`
    // so `retire_gate_depth` returns to 0 and subsequent submitters do not hang.
    struct PanicInDrop;
    impl Drop for PanicInDrop {
        fn drop(&mut self) {
            assert_eq!(retire_gate_depth(), 1);
            panic!("simulated panic in idle drop");
        }
    }
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        retire(PanicInDrop);
    }));
    assert!(unwound.is_err());
    assert_eq!(retire_gate_depth(), 0);

    let guard = enter_submit_guard();
    assert_eq!(guard.advance_started(), 341);
    FINISHED.store(341, Ordering::SeqCst);
    bury(341);
    assert_eq!(retire_gate_depth(), 0);
    assert_eq!(registering_count(), 0);
}

fn wait_for_cleared(flag: &AtomicBool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(2);
    while flag.load(Ordering::SeqCst) {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::yield_now();
    }
    true
}

#[test]
fn execute_own_texture_chain_and_sweep_cadence() {
    let shown_key = 0x1000usize;
    let empty_over: [usize; 0] = [];
    let single: Vec<usize> = std::iter::once(shown_key)
        .chain(empty_over.iter().copied())
        .collect();
    assert_eq!(single, vec![0x1000]);

    let multi_over = [0x2000usize, 0x3000usize];
    let chained: Vec<usize> = std::iter::once(shown_key)
        .chain(multi_over.iter().copied())
        .collect();
    assert_eq!(chained, vec![0x1000, 0x2000, 0x3000]);

    // Present-only or drained frames (`behind == false`) always sweep;
    // frames behind active flights sweep only after `SWEEP_SETTLE_MS`.
    assert!(should_sweep_before_submit(false, 100, 100));
    assert!(!should_sweep_before_submit(true, 100 + SWEEP_SETTLE_MS, 100));
    assert!(should_sweep_before_submit(true, 100 + SWEEP_SETTLE_MS + 1, 100));
}

#[test]
fn stamp_ready_retirements_drops_immediately_when_finished_already_caught_up() {
    let _state = StateGuard::enter(80, 80);
    let dropped_retired = Arc::new(AtomicBool::new(false));
    let dropped_release = Arc::new(AtomicBool::new(false));

    // Simulate `FINISHED` having already caught up to (and buried) `stamp`
    // before a preempted thread reaches `stamp_ready_retirements`.
    stamp_ready_retirements(
        80,
        vec![Retired(Box::new(FlagOnDrop(Arc::clone(&dropped_retired))))],
        vec![(0, 64, Box::new(FlagOnDrop(Arc::clone(&dropped_release))))],
    );

    assert!(dropped_retired.load(Ordering::SeqCst));
    assert!(dropped_release.load(Ordering::SeqCst));
    assert_eq!(retired_waiting(), 0);
}
