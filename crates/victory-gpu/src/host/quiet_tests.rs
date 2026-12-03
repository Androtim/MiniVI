use super::{
    Batch, CardPlan, CardRange, Late, WHY_READ, blocked_by, finish_card_back_ranges,
    gather_card_back_pieces, host, join_ranges, late_met_known, line,
};

#[test]
fn non_carded_and_unmuted_gpu_writes_populate_line_written_for_value_wait_and_blocked_by() {
    let Some(host) = host() else {
        return;
    };
    let mut title = vec![0u32; 4096];
    let mut host_buf = vec![0u8; title.len() * 4];
    let mut dst_buf = vec![0u8; 64];
    let addr = title.as_mut_ptr() as usize;
    let len = title.len() * 4;

    let non_carded = crate::shadow::Shadow::unbacked(addr as u64, host_buf.as_mut_ptr(), len as u64, false);
    for _ in 0..crate::quiet::QUIET_AFTER + 5 {
        non_carded.writing(addr, 64);
        assert_eq!(non_carded.copy_back_with(addr, 64, None), 0);
        non_carded.copy_back_done(&[(addr, addr + 64)]);
        non_carded.note_quiet_compared_address(addr, addr + 64, 0);
    }

    let write_list = host.new_list().unwrap();
    let copy_list = host.new_list().unwrap();
    non_carded.gpu_writes(&write_list, addr as u64, 64);
    copy_list.defer_copy(dst_buf.as_mut_ptr(), addr as *const u8, 64);

    let mut batch = Batch::default();
    write_list.run_deferred(&mut batch, &[], |_| false);
    let declared = batch.take_declared();
    assert_eq!(declared.len(), 1);
    assert_eq!(declared[0].1, vec![(addr, addr + 64)]);
    assert!(non_carded.writes_pending_in(addr, addr + 64));

    let mut written = Vec::new();
    join_ranges(&mut written, declared.iter().flat_map(|(_, r)| r.iter().copied()));
    assert_eq!(blocked_by(&written, &[&copy_list], false), Some(WHY_READ));

    struct LineRestore(Vec<Late>, Vec<(usize, usize)>);
    impl Drop for LineRestore {
        fn drop(&mut self) {
            let mut line = line();
            line.line = std::mem::take(&mut self.0);
            line.written = std::mem::take(&mut self.1);
        }
    }
    let _restore = {
        let mut line = line();
        let prev_line = std::mem::replace(&mut line.line, vec![Late::Signal(0, 0)]);
        let prev_written = std::mem::replace(&mut line.written, written.clone());
        LineRestore(prev_line, prev_written)
    };
    let wait = crate::list::ValueWait::for_test(addr as u64, 3, 1, u32::MAX as u64, false);
    assert_eq!(
        late_met_known(&wait),
        None,
        "late_met_known must see line.written and require settling instead of returning Some(false)"
    );
    non_carded.copy_back_done(&[(addr, addr + 64)]);

    // Also verify gpu_writes_always on a quiet-muted carded shadow populates declared/written.
    let mut card_side = vec![0u8; len];
    let carded = crate::shadow::Shadow::unbacked(addr as u64, card_side.as_mut_ptr(), len as u64, true);
    for _ in 0..crate::quiet::QUIET_AFTER {
        carded.note_quiet_compared(0, 64, 0);
    }
    let explicit_list = host.new_list().unwrap();
    carded.gpu_writes_always(&explicit_list, addr as u64, 64);
    batch.give_back();
    let mut batch2 = Batch::default();
    explicit_list.run_deferred(&mut batch2, &[], |_| false);
    let declared2 = batch2.take_declared();
    assert_eq!(declared2.len(), 1);
    assert_eq!(declared2[0].1, vec![(addr, addr + 64)]);
    carded.copy_back_done(&[(addr, addr + 64)]);
    batch2.give_back();
}

#[test]
fn relay_back_merge_and_card_back_use_gpu_change_not_written_bytes() {
    const PAGE: usize = 64 << 10;
    // Part A: RelayBack::merge with unmapped title address (`written == 0` while `found` is non-empty)
    // must never advance or arm Quiet on non-carded shadows.
    let mut host_buf = vec![0u8; PAGE];
    let unmapped_addr = 0x1000usize;
    let non_carded = crate::shadow::Shadow::unbacked(unmapped_addr as u64, host_buf.as_mut_ptr(), PAGE as u64, false);
    for _ in 0..crate::quiet::QUIET_AFTER {
        non_carded.writing(unmapped_addr, PAGE);
        host_buf[0..4].copy_from_slice(&[1, 2, 3, 4]);
        let relay = super::RelayBack {
            work: vec![(non_carded.clone(), unmapped_addr, unmapped_addr + PAGE)],
            found: Some(vec![vec![(0, PAGE)]]),
        };
        relay.merge();
        non_carded.copy_back_done(&[(unmapped_addr, unmapped_addr + PAGE)]);
    }
    assert_eq!(non_carded.copy_back_with(unmapped_addr, PAGE, None), 0);
    let mut list_ok = true;
    if let Some(host) = host()
        && let Ok(list) = host.new_list()
    {
        non_carded.gpu_writes(&list, unmapped_addr as u64, PAGE as u64);
        list_ok = list.has_recorded_work();
    }
    assert!(list_ok);

    // Part B: card_back helper must wake a quieted carded shadow when `differs` flags a piece
    // even if `written == 0` (concurrent CPU equality or unmapped title memory).
    let mut card_side = vec![0u8; 2 * PAGE];
    let start = 0x2_0000_0000usize;
    let carded = crate::shadow::Shadow::unbacked(start as u64, card_side.as_mut_ptr(), (2 * PAGE) as u64, true);
    let span = carded.card_span(start, start + 2 * PAGE).unwrap();
    for _ in 0..crate::quiet::QUIET_AFTER {
        carded.note_quiet_compared(span.from as usize, span.to as usize, 0);
    }
    let plan = CardPlan {
        ranges: vec![CardRange {
            shadow: carded.clone(),
            declared: (start, start + 2 * PAGE),
            span,
            at: 0,
            compared: true,
            picked: false,
            lazy: false,
        }],
        check: None,
        _synced: Vec::new(),
        lists: Vec::new(),
        sent_as: 1,
        looks: None,
        sends: None,
    };
    let differs = vec![1u32; span.pieces as usize];
    let mut seen = std::collections::HashSet::new();
    let (pieces, total, changed) = gather_card_back_pieces(&plan, &differs, &mut seen);
    assert!(!pieces.is_empty());
    assert!(total > 0);
    assert_eq!(changed, vec![true]);

    finish_card_back_ranges(&plan.ranges, &[0], &changed);
    if crate::quiet::on() && let Some(host) = host() && let Ok(list) = host.new_list() {
        carded.gpu_writes(&list, start as u64, (2 * PAGE) as u64);
        assert!(
            list.has_recorded_work(),
            "card_back must wake Quiet when GPU compare flagged a change even with written == 0"
        );
    }
}
