use super::*;

#[test]
fn held_is_static_and_dropping_default_deferred_keeps_counters_intact() {
    fn assert_static<T: 'static>() {}
    assert_static::<Held>();
    let before_count = ALIVE[6].load(Ordering::Relaxed);
    let before_bytes = ALIVE[7].load(Ordering::Relaxed);
    let held = Held {
        _deferred: Deferred::default(),
        _states: States::default(),
        _twins: std::collections::HashMap::new(),
        _coming: None,
        _indirect_run: None,
    };
    drop(held);
    assert_eq!(ALIVE[6].load(Ordering::Relaxed), before_count);
    assert_eq!(ALIVE[7].load(Ordering::Relaxed), before_bytes);
}
