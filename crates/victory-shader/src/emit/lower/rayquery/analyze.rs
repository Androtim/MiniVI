use super::attrs::{
    collect_dead_preloop_bvh32_sites, collect_dead_preloop_sites, find_attr_loads,
    find_merged_attr_loads, strip_const_byte_offset,
};
use super::*;

// Main Analysis Entry Point
// ---------------------------------------------------------------------------

/// Analyzes `parts` and builds a [`Plan`] lifting every fully-verified BVH
/// traversal loop into DXIL `RayQuery`.
pub(in crate::emit) fn analyze(parts: &Parts<'_>) -> Plan {
    let mut plan = Plan::default();
    if !super::super::super::hw_rt()
        || parts.native.stage != HwStage::Cs
        || parts.res.bvh.is_empty()
    {
        return plan;
    }

    let ir = IrIndex::build(parts.p);
    let why = why_enabled();

    // Collect all `image_bvh64_intersect_ray` and `image_bvh_intersect_ray` sites.
    let mut bvh64_sites: Vec<Site> = Vec::new();
    let mut bvh32_sites: Vec<Site> = Vec::new();
    for (b, block) in parts.p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            match inst.name() {
                "image_bvh64_intersect_ray" => bvh64_sites.push((b, i)),
                "image_bvh_intersect_ray" => bvh32_sites.push((b, i)),
                _ => {}
            }
        }
    }

    plan.found[0] = u16::try_from(bvh64_sites.len()).unwrap_or(u16::MAX);

    // Phase 1: Run structural analysis (Steps 1..7) on every `bvh64` site AND
    // every outer `bvh32` loop pair to collect all non-overlapping candidate loops!
    let mut candidates: Vec<LoopCandidate> = Vec::new();
    let mut claimed_blocks: HashSet<usize> = HashSet::new();
    for bvh_site in bvh64_sites {
        match analyze_bvh64_structure(parts, &ir, bvh_site, &claimed_blocks) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                plan.skipped("bvh64", &reason);
                if why {
                    let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP bvh64 at B{}:{} ({off:#x}): {reason}",
                        bvh_site.0, bvh_site.1
                    );
                }
            }
        }
    }

    // For Template B (`image_bvh_intersect_ray`), first process every outer loop
    // (whose innermost natural loop contains exactly 2 `image_bvh_intersect_ray` sites).
    let mut bvh32_outer_candidates: Vec<(Site, usize, HashSet<usize>)> = Vec::new();
    let mut bvh32_other: Vec<Site> = Vec::new();
    for bvh_site in bvh32_sites {
        if let Some((h, body)) = ir.innermost_loop_containing(bvh_site.0) {
            let cnt = body
                .iter()
                .flat_map(|&b| parts.p.blocks[b].insts.iter())
                .filter(|i| i.name().starts_with("image_bvh"))
                .count();
            if cnt == 2 {
                bvh32_outer_candidates.push((bvh_site, h, body));
                continue;
            }
        }
        bvh32_other.push(bvh_site);
    }
    plan.found[1] = u16::try_from(bvh32_outer_candidates.len()).unwrap_or(u16::MAX);
    for (outer_bvh, outer_header, outer_blocks) in bvh32_outer_candidates {
        match analyze_bvh32_structure(
            parts,
            &ir,
            outer_bvh,
            outer_header,
            outer_blocks,
            &claimed_blocks,
        ) {
            Ok(cand) => {
                claimed_blocks.extend(cand.loop_blocks.iter().copied());
                candidates.push(cand);
            }
            Err(reason) => {
                plan.skipped("bvh32", &reason);
                if why {
                    let off = parts.p.blocks[outer_bvh.0].insts[outer_bvh.1].machine.offset;
                    eprintln!(
                        "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): {reason}",
                        outer_bvh.0, outer_bvh.1
                    );
                }
            }
        }
    }
    for bvh_site in bvh32_other {
        if !claimed_blocks.contains(&bvh_site.0) {
            plan.found[1] = plan.found[1].saturating_add(1);
            plan.skipped("bvh32", "orphan inner/unpaired bvh32");
            if why {
                let off = parts.p.blocks[bvh_site.0].insts[bvh_site.1].machine.offset;
                eprintln!(
                    "HWRT-SKIP bvh32 at B{}:{} ({off:#x}): orphan inner/unpaired bvh32",
                    bvh_site.0, bvh_site.1
                );
            }
        }
    }

    // `VICTORY_HW_RT_LIFT=0` (`hw_rt_lift`): the loops found stay counted, none
    // is lifted, so every one keeps the software walk, whose node test misses
    // with hardware ray tracing (`intersect::bvh_miss`).
    if !super::super::super::hw_rt_lift() {
        plan.first_skip = Some("VICTORY_HW_RT_LIFT=0: no loop lifted".to_owned());
        return plan;
    }

    // Phase 2: Fixed-point live-out & attribute verification (Steps 8..9) across
    // all active candidates simultaneously!
    // Analyzing sequentially when Q0 feeds into Q1's software loop caused Q1's
    // own dead `kind != 4` merge PHIs to falsely flag scratch VGPRs as live out
    // of Q0. By ignoring OTHER active candidates' non-callback loop blocks
    // (while still seeding their actual lifted inputs!) and dropping any
    // candidate that fails verification until fixed-point, we stay 100% sound
    // AND lift multi-query shaders completely!
    let mut active: Vec<bool> = vec![true; candidates.len()];
    let mut final_results: Vec<Option<FinalizedCandidate>> = (0..candidates.len()).map(|_| None).collect();
    let mut skip_reasons: Vec<Option<String>> = vec![None; candidates.len()];

    loop {
        let mut dropped_any = false;
        for idx in 0..candidates.len() {
            if !active[idx] {
                continue;
            }
            // Build `other_skipped`, `other_dead_sites`, and `other_seeds` from all OTHER active candidates.
            let mut other_skipped: HashSet<usize> = HashSet::new();
            let mut other_dead_sites: HashSet<Site> = HashSet::new();
            let mut other_seeds: Vec<(Value, usize)> = Vec::new();
            let mut all_active_blocks: HashSet<usize> = HashSet::new();
            for (j, other) in candidates.iter().enumerate() {
                if active[j] {
                    all_active_blocks.extend(other.loop_blocks.iter().copied());
                }
            }
            for (j, other) in candidates.iter().enumerate() {
                if j == idx || !active[j] {
                    continue;
                }
                let cb_blocks: HashSet<usize> = match &other.tri_info.callback {
                    Some(cb) => match &cb.kind {
                        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
                        CallbackKind::Inline { .. } => HashSet::new(),
                    },
                    None => HashSet::new(),
                };
                for &b in &other.loop_blocks {
                    if !cb_blocks.contains(&b) {
                        other_skipped.insert(b);
                    }
                }
                // Include other active candidates' dead pre-loop `v_writelane_b32` stack-init sites
                // (so Q1's `v_writelane_b32 v_stack, 0, 12/13/14` doesn't falsely mark Q0's stack VGPR live!).
                for &ds in &other.bvh32_preloop_dead {
                    other_dead_sites.insert(ds);
                }
                // Seed every entry input `other` actually reads when lifted!
                let seed_input = |other_seeds: &mut Vec<(Value, usize)>, v: Value| {
                    if ir.def_phi.get(&v).is_some_and(|&(b, _)| b == other.header) {
                        if let Some(ev) = ir.header_phi_entry_val(v, &other.loop_blocks) {
                            other_seeds.push((ev, other.header));
                        } else {
                            for &ep in &other.entry_preds {
                                if let Some(pos) = parts.p.blocks[other.header].preds.iter().position(|&x| x == ep)
                                    && let Some(&(_, pi)) = ir.def_phi.get(&v)
                                {
                                    other_seeds.push((parts.p.blocks[other.header].phis[pi].args[pos], ep));
                                }
                            }
                        }
                    } else {
                        other_seeds.push((v, other.header));
                    }
                };
                for c in 0..3 {
                    seed_input(&mut other_seeds, other.origin_vals[c]);
                    seed_input(&mut other_seeds, other.dir_vals[c]);
                }
                seed_input(&mut other_seeds, other.tmax_val);
                if let TMin::Value(v) = other.tri_info.tmin {
                    other_seeds.push((v, other.header));
                }
                match other.inst_block_info.mask {
                    InstanceMask::Const(_) => {}
                    InstanceMask::Value(v) | InstanceMask::ValueShr24(v) => {
                        other_seeds.push((v, other.header));
                    }
                }
                if let Some(df) = other.inst_block_info.dyn_ray_flags {
                    other_seeds.push((df, other.header));
                }
                if let TlasKind::Heap {
                    dynamic, dynamic2, ..
                } = other.tlas_info.kind
                {
                    for v in [dynamic, dynamic2].into_iter().flatten() {
                        other_seeds.push((v, other.header));
                    }
                }
                // Also seed all header PHIs explicitly read inside `other`'s callback (user accumulators or invariants)!
                if let Some(cb) = &other.tri_info.callback {
                    let cb_sites_set: HashSet<Site> = callback_sites(parts.p, cb).into_iter().collect();
                    for phi in &parts.p.blocks[other.header].phis {
                        if matches!(phi.reg, Reg::V(_))
                            && other.tri_info.flags_phi != Some(phi.value)
                        {
                            let expanded = expand_forward_in_loop(&ir, phi.value, other.header, &other.loop_blocks);
                            let explicitly_read_in_cb = expanded.iter().any(|&v| {
                                ir.inst_uses.get(&v).is_some_and(|us| {
                                    us.iter().any(|&u| {
                                        cb_sites_set.contains(&u)
                                            && ir.inst(u).reads.iter().any(|&(reg, rv)| {
                                                rv == v && is_explicit_read(ir.inst(u), reg)
                                            })
                                    })
                                })
                            });
                            if explicitly_read_in_cb {
                                seed_input(&mut other_seeds, phi.value);
                            }
                        }
                    }
                    for &(_, src_v) in &cb.forwarded_in_loop_vals {
                        seed_input(&mut other_seeds, src_v);
                    }
                }
                // Also seed pre-loop initial values for active_mask inactive-lane preservation!
                if other.active_mask.is_some() {
                    for hp in [
                        other.tri_info.hit_tri_phi,
                        other.tri_info.hit_inst_phi,
                        other.tri_info.hit_u_phi,
                        other.tri_info.hit_v_phi,
                        other.tri_info.hit_ff_phi,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        seed_input(&mut other_seeds, hp);
                    }
                }
            }
            let _ = &all_active_blocks;

            match finalize_candidate(
                parts,
                &ir,
                &candidates[idx],
                &other_skipped,
                &other_dead_sites,
                &other_seeds,
            ) {
                Ok(fin) => {
                    final_results[idx] = Some(fin);
                }
                Err(reason) => {
                    active[idx] = false;
                    final_results[idx] = None;
                    skip_reasons[idx] = Some(reason);
                    dropped_any = true;
                }
            }
        }
        if !dropped_any {
            break;
        }
    }

    // Phase 3: Assign TLAS root SRV slots & populate `Plan` for all surviving candidates.
    let mut tlas_slot_map: BTreeMap<(u8, u32), u8> = BTreeMap::new();
    let mut next_tlas_slot = SLOT_TLAS_BASE;
    let mut all_lifted_blocks: HashSet<usize> = HashSet::new();
    let mut heap_tlas_loads: Vec<Site> = Vec::new();
    let mut surviving_bvh32: Vec<(usize, Option<Site>, Vec<Value>)> = Vec::new();
    let mut surviving_meta: Vec<SurvivingMeta> = Vec::new();

    for (idx, cand) in candidates.into_iter().enumerate() {
        let tag = if cand.is_bvh32 { "bvh32" } else { "bvh64" };
        let Some(fin) = final_results[idx].take() else {
            plan.skipped(tag, skip_reasons[idx].as_deref().unwrap_or("skipped"));
            if why {
                let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1].machine.offset;
                let reason = skip_reasons[idx].as_deref().unwrap_or("skipped");
                eprintln!(
                    "HWRT-SKIP {tag} at B{}:{} ({off:#x}): {reason}",
                    cand.bvh_site.0, cand.bvh_site.1
                );
            }
            continue;
        };

        let tlas = match cand.tlas_info.kind {
            TlasKind::Table(table) => {
                let tlas_slot = if let Some(&slot) = tlas_slot_map.get(&table) {
                    slot
                } else {
                    if next_tlas_slot > SLOT_TLAS_MAX {
                        plan.skipped(tag, "more than 12 TLAS root SRV slots");
                        if why {
                            let off = parts.p.blocks[cand.bvh_site.0].insts[cand.bvh_site.1].machine.offset;
                            eprintln!(
                                "HWRT-SKIP {tag} at B{}:{} ({off:#x}): exceeded maximum TLAS root SRV slots (12)",
                                cand.bvh_site.0, cand.bvh_site.1
                            );
                        }
                        continue;
                    }
                    let slot = next_tlas_slot;
                    next_tlas_slot += 1;
                    tlas_slot_map.insert(table, slot);
                    slot
                };
                TlasSource::RootTable { tlas_slot }
            }
            TlasKind::Heap {
                const_off,
                dynamic,
                dynamic2,
                nonuniform,
            } => {
                heap_tlas_loads.push(cand.tlas_info.load_site);
                TlasSource::Heap {
                    const_off,
                    dynamic,
                    dynamic2,
                    nonuniform,
                }
            }
        };

        let qidx = plan.query_list.len();
        let kind = usize::from(cand.is_bvh32);
        plan.lifted[kind] = plan.lifted[kind].saturating_add(1);
        all_lifted_blocks.extend(cand.loop_blocks.iter().copied());
        if cand.is_bvh32 {
            surviving_bvh32.push((cand.header, cand.tlas_root_load, cand.bvh32_preloop_regs));
        }

        let query = Query {
            header: cand.header,
            latch: cand.latch,
            exit: cand.exit,
            loop_blocks: cand.loop_blocks,
            entry_preds: cand.entry_preds,
            tlas,
            origin_vals: cand.origin_vals,
            dir_vals: cand.dir_vals,
            tmax_val: cand.tmax_val,
            active_mask: cand.active_mask,
            tmin: cand.tri_info.tmin,
            instance_mask: cand.inst_block_info.mask,
            const_ray_flags: cand.const_ray_flags,
            dyn_ray_flags: cand.inst_block_info.dyn_ray_flags,
            callback: cand.tri_info.callback,
            accumulators: fin.accumulators,
            live_outs: fin.live_outs,
        };

        if why {
            eprintln!(
                "HWRT-LIFT {tag} Q{qidx}: header=B{} latch=B{} exit=B{} tlas={:?} flags={:#x} mask={:?} active={} cb={} live_outs={} attrs={} dead={}",
                query.header,
                query.latch,
                query.exit,
                query.tlas,
                query.const_ray_flags,
                query.instance_mask,
                query.active_mask.is_some(),
                query.callback.is_some(),
                query.live_outs.len(),
                fin.attr_loads.len(),
                fin.dead_sites.len(),
            );
        }

        plan.by_header.insert(query.header, qidx);
        for &b in &query.loop_blocks {
            if b != query.header {
                plan.skipped_blocks.insert(b);
            }
        }
        if let Some(cb) = &query.callback {
            match &cb.kind {
                CallbackKind::Blocks { blocks, .. } => {
                    plan.callback_blocks.extend(blocks.iter().copied());
                }
                CallbackKind::Inline { block, start, end } => {
                    plan.inline_callbacks
                        .entry(*block)
                        .or_default()
                        .push((*start, *end));
                }
            }
        }
        for (site, val) in fin.dead_sites {
            plan.dead_sites.insert(site, val);
        }
        for (site, mut al) in fin.attr_loads {
            al.source = AttrSource::Single(qidx);
            plan.attr_loads.insert(site, al);
        }
        surviving_meta.push(SurvivingMeta {
            tlas_shr8_lo_vals: cand.tlas_info.tlas_shr8_lo_vals,
            tlas_lo_vals: cand.tlas_info.tlas_lo_vals,
            committed_inst_vals: fin.committed_inst_vals,
            committed_tri_vals: fin.committed_tri_vals,
        });
        plan.query_list.push(query);
    }

    // Only kill heap TLAS `s_load` sites when none of their written dwords
    // (including sibling descriptors from coalesced `s_load_dwordx8/x16`) are
    // used outside lifted loops.
    for load_site in heap_tlas_loads {
        let inst = ir.inst(load_site);
        let no_external_uses = inst.writes.iter().all(|&(_, w)| {
            ir.inst_uses
                .get(&w)
                .is_none_or(|us| us.iter().all(|&u| plan.is_eliminated(u.0, u.1)))
                && ir.phi_uses.get(&w).is_none_or(|ps| {
                    ps.iter()
                        .all(|&(pb, _)| plan.skipped_blocks.contains(&pb) && !plan.callback_blocks.contains(&pb))
                })
        });
        if no_external_uses {
            plan.dead_sites.insert(load_site, 0);
        }
    }

    // Phase 4: Cross-query merged post-loop committed attribute loads
    // (e.g. Near + Far TLAS queries converging at a shared merge block `B_merge`).
    if plan.query_list.len() >= 2 {
        find_merged_attr_loads(parts, &ir, &surviving_meta, &mut plan, why);
    }

    // Final cross-query pre-loop cleanup for Template B (`s_load_dword [TLAS+48]` -> 1,
    // plus pre-loop `v_writelane_b32` and `v_mbcnt` shared across multiple lifted queries!).
    for (_hdr, root_load, preloop_regs) in surviving_bvh32 {
        if let Some(rl) = root_load {
            plan.dead_sites.insert(rl, 1);
        }
        collect_dead_preloop_bvh32_sites(&ir, &preloop_regs, &all_lifted_blocks, &mut plan.dead_sites);
    }

    plan.tlas_bindings = tlas_slot_map
        .into_iter()
        .map(|((table_slot, table_dword), tlas_slot)| (tlas_slot, table_slot, table_dword))
        .collect();
    plan.tlas_bindings.sort_unstable();
    plan
}

pub(super) struct SurvivingMeta {
    pub(super) tlas_shr8_lo_vals: HashSet<Value>,
    pub(super) tlas_lo_vals: HashSet<Value>,
    pub(super) committed_inst_vals: HashSet<Value>,
    pub(super) committed_tri_vals: HashSet<Value>,
}

struct LoopCandidate {
    is_bvh32: bool,
    bvh_site: Site,
    header: usize,
    latch: usize,
    exit: usize,
    loop_blocks: HashSet<usize>,
    entry_preds: Vec<usize>,
    origin_vals: [Value; 3],
    dir_vals: [Value; 3],
    tmax_val: Value,
    tmax_phi: Option<Value>,
    active_mask: Option<Value>,
    tlas_info: TlasInfo,
    inst_block_info: InstanceBlockInfo,
    tri_info: TriHitInfo,
    const_ray_flags: u32,
    tlas_root_load: Option<Site>,
    bvh32_preloop_regs: Vec<Value>,
    bvh32_preloop_dead: Vec<Site>,
}

struct FinalizedCandidate {
    live_outs: Vec<(Value, LiveOutKind, Option<Value>)>,
    accumulators: Vec<Accumulator>,
    attr_loads: Vec<(Site, AttrLoad)>,
    dead_sites: Vec<(Site, u32)>,
    committed_inst_vals: HashSet<Value>,
    committed_tri_vals: HashSet<Value>,
}

/// Steps 1..7: Structurally analyzes a single Template A (`image_bvh64_intersect_ray`)
/// traversal loop without touching live-outs yet.
fn analyze_bvh64_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    bvh_site: Site,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Find innermost natural loop containing `bvh_site.0`.
    let (header, loop_blocks) = ir
        .innermost_loop_containing(bvh_site.0)
        .ok_or_else(|| "not inside a natural loop".to_owned())?;
    if loop_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    // Verify no second `image_bvh*_intersect_ray` inside this same loop.
    let bvh_count = loop_blocks
        .iter()
        .flat_map(|&b| p.blocks[b].insts.iter())
        .filter(|i| i.name().starts_with("image_bvh"))
        .count();
    if bvh_count != 1 {
        return Err(format!("loop contains {bvh_count} image_bvh instructions"));
    }

    // 2. Find loop entry preds and single exit edge `(latch -> exit)` in `st.exits`.
    let entry_preds: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .copied()
        .filter(|q| !loop_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &loop_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !loop_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch { taken, not_taken, .. } => {
                if !loop_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !loop_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!("block B{b} exits function directly inside BVH loop"));
            }
            _ => {}
        }
    }
    if exit_edges.len() != 1 {
        return Err(format!("expected 1 loop exit edge, found {exit_edges:?}"));
    }
    let (latch, exit) = exit_edges[0];
    // Verify `latch` branches both to `exit` and back inside `loop_blocks`
    // (GFX10 BVH loops branch to a 1-inst `s_and_b32/64 exec` back-edge block
    // that falls through to `header`!).
    let latch_succs = match st.exits[latch] {
        LaneExit::Branch { taken, not_taken, .. } => [taken, not_taken],
        _ => return Err("latch is not a conditional branch".to_owned()),
    };
    if !latch_succs.iter().any(|s| loop_blocks.contains(s)) {
        return Err("exit latch does not stay in loop".to_owned());
    }

    // 3. Extract `image_bvh64_intersect_ray` operands & results.
    let bvh_inst = ir.inst(bvh_site);
    let Fields::Image { data, addr, .. } = &bvh_inst.fields else {
        return Err("not an image instruction".to_owned());
    };
    let mut addr_regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            addr_regs.extend((0..dwords).map(|k| reg + u16::from(k)));
        }
    }
    if addr_regs.len() != 12 {
        return Err(format!("expected 12 addr VGPRs, got {}", addr_regs.len()));
    }
    let Operand::Vector { reg: bvh_dst_reg, .. } = *data else {
        return Err("bvh result is not vector".to_owned());
    };
    let bvh_addr: Vec<Value> = addr_regs
        .iter()
        .map(|&r| bvh_inst.read(Reg::V(r)).ok_or_else(|| format!("missing v{r} read")))
        .collect::<Result<_, _>>()?;
    let bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| bvh_inst.write(Reg::V(bvh_dst_reg + k)).ok_or("missing bvh dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // Trace `tmax`, `origin`, `dir` back to `header` PHIs (or pre-loop invariants).
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(bvh_addr[2], header, &loop_blocks)
        .ok_or_else(|| "cannot trace tmax to header PHI".to_owned())?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(bvh_addr[3 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace origin[{c}] to header PHI"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(bvh_addr[6 + c], header, &loop_blocks)
            .ok_or_else(|| format!("cannot trace dir[{c}] to header PHI"))?
            .0;
    }

    // 4. Trace TLAS table descriptor `(table_root_slot, table_dword)` & `(s_tlas_lo, s_tlas_hi)`.
    let tlas_info = trace_tlas_source(parts, ir, bvh_addr[0], header, &loop_blocks)?;

    // 5. Find leaf/instance-fetch block (`global_load_dwordx4` right after `bvh_inst`)
    //    to identify `v_inst48`, `cur_inst`, `cur_tri`.
    let leaf_info = find_leaf_fetch_info(ir, parts.st, bvh_site, header, &loop_blocks)?;

    // 6. Find instance block (`kind == 6`): extract `instance_mask` & `cull/opacity flags`.
    let inst_block_info = find_instance_block_info(ir, parts.st, &leaf_info, &loop_blocks)?;

    // 7. Find triangle-hit block (`v_rcp_f32` of `bvh_res[1]`): extract `tmin`,
    //    `accept_first_hit`, committed hit PHIs, and optional non-opaque `Callback`.
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        header,
        latch,
        &loop_blocks,
        bvh_res,
        tmax_val,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags (never force opaque when dynamic ray flags exist).
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else if inst_block_info.dyn_ray_flags.is_none() {
            ray_flag::FORCE_OPAQUE
        } else {
            ray_flag::NONE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: false,
        bvh_site,
        header,
        latch,
        exit,
        loop_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask: None,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        tlas_root_load: None,
        bvh32_preloop_regs: Vec::new(),
        bvh32_preloop_dead: Vec::new(),
    })
}

/// Steps 1..7 for Template B (`image_bvh_intersect_ray`): wave-shared outer TLAS
/// loop (`outer_header`, `outer_blocks`) wrapping a per-lane inner BLAS loop
/// (`inner_header`, `inner_blocks`).
fn analyze_bvh32_structure(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    outer_bvh: Site,
    outer_header: usize,
    outer_blocks: HashSet<usize>,
    claimed_blocks: &HashSet<usize>,
) -> Result<LoopCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 1. Verify no overlap with previously claimed loops and find the unique
    //    inner `image_bvh_intersect_ray` loop nested strictly inside `outer_blocks`.
    if outer_blocks.iter().any(|b| claimed_blocks.contains(b)) {
        return Err("overlaps an already-lifted loop".to_owned());
    }
    let mut inner_bvh_opt = None;
    for &b in &outer_blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "image_bvh_intersect_ray" && (b, i) != outer_bvh {
                inner_bvh_opt = Some((b, i));
            }
        }
    }
    let inner_bvh = inner_bvh_opt.ok_or("cannot find inner image_bvh_intersect_ray")?;
    let (inner_header, inner_blocks) = ir
        .innermost_loop_containing(inner_bvh.0)
        .ok_or("inner image_bvh_intersect_ray not inside a natural loop")?;
    if !inner_blocks.is_subset(&outer_blocks) || inner_blocks.len() >= outer_blocks.len() {
        return Err("inner bvh32 loop is not strictly nested inside outer loop".to_owned());
    }

    // 2. Entry preds and single exit target block (Template B loops may have 1..3
    //    exit latches — box-node exit & post-BLAS pop-stack exits — often via
    //    1-instruction `s_branch label_exit` trampoline blocks, all jumping to
    //    the SAME single `exit` block!).
    let mut outer_blocks = outer_blocks;
    loop {
        let mut to_add = Vec::new();
        for &b in &outer_blocks {
            let succs: Vec<usize> = match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                _ => vec![],
            };
            for t in succs {
                if outer_blocks.contains(&t) || claimed_blocks.contains(&t) {
                    continue;
                }
                if let LaneExit::Jump(next) = st.exits[t]
                    && next != t
                    && !outer_blocks.contains(&next)
                    && p.blocks[t].preds.iter().all(|pr| outer_blocks.contains(pr))
                    && p.blocks[t]
                        .insts
                        .iter()
                        .all(|inst| matches!(inst.name(), "s_branch" | "s_nop"))
                {
                    to_add.push(t);
                }
            }
        }
        if to_add.is_empty() {
            break;
        }
        for t in to_add {
            outer_blocks.insert(t);
        }
    }

    let entry_preds: Vec<usize> = p.blocks[outer_header]
        .preds
        .iter()
        .copied()
        .filter(|q| !outer_blocks.contains(q) && ir.rpo[*q] != usize::MAX)
        .collect();
    if entry_preds.is_empty() {
        return Err("no reachable entry predecessor outside outer loop".to_owned());
    }

    let mut exit_edges: Vec<(usize, usize)> = Vec::new();
    for &b in &outer_blocks {
        match st.exits[b] {
            LaneExit::Jump(t) if !outer_blocks.contains(&t) => exit_edges.push((b, t)),
            LaneExit::Branch { taken, not_taken, .. } => {
                if !outer_blocks.contains(&taken) {
                    exit_edges.push((b, taken));
                }
                if !outer_blocks.contains(&not_taken) {
                    exit_edges.push((b, not_taken));
                }
            }
            LaneExit::End | LaneExit::Indirect => {
                return Err(format!("block B{b} exits function directly inside bvh32 loop"));
            }
            _ => {}
        }
    }
    if exit_edges.is_empty() {
        return Err("outer bvh32 loop has no exit edge".to_owned());
    }
    let exit = exit_edges[0].1;
    if !exit_edges.iter().all(|&(_, t)| t == exit) {
        return Err(format!("outer bvh32 loop exits to multiple targets: {exit_edges:?}"));
    }
    let mut exit_preds: Vec<usize> = Vec::new();
    for &(b, _) in &exit_edges {
        if !exit_preds.contains(&b) {
            exit_preds.push(b);
        }
    }
    let latch = select_bvh32_exit_latch(ir, parts.st, exit, &exit_preds, &outer_blocks)?;

    // 3. Extract outer (11 addr VGPRs + 4 rsrc SGPRs) and inner `image_bvh_intersect_ray` operands.
    let outer_inst = ir.inst(outer_bvh);
    let Fields::Image { addr: outer_addr_ops, rsrc: outer_rsrc, .. } = &outer_inst.fields else {
        return Err("outer bvh32 not an image instruction".to_owned());
    };
    let mut outer_addr_regs = Vec::new();
    for a in outer_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            outer_addr_regs.extend((0..dwords).map(|k| reg + u16::from(k)));
        }
    }
    if outer_addr_regs.len() != 11 {
        return Err(format!("expected 11 outer bvh32 addr VGPRs, got {}", outer_addr_regs.len()));
    }
    let outer_addr: Vec<Value> = outer_addr_regs
        .iter()
        .map(|&r| outer_inst.read(Reg::V(r)).ok_or_else(|| format!("missing outer v{r} read")))
        .collect::<Result<_, _>>()?;
    let outer_rsrc_lo = read_op_word(outer_inst, outer_rsrc, 0)
        .ok_or("missing outer bvh32 rsrc word 0")?;

    let inner_inst = ir.inst(inner_bvh);
    let Fields::Image { data: inner_data, addr: inner_addr_ops, .. } = &inner_inst.fields else {
        return Err("inner bvh32 not an image instruction".to_owned());
    };
    let Operand::Vector { reg: inner_dst_reg, .. } = *inner_data else {
        return Err("inner bvh32 result is not vector".to_owned());
    };
    let inner_bvh_res: [Value; 4] = [0, 1, 2, 3]
        .map(|k| inner_inst.write(Reg::V(inner_dst_reg + k)).ok_or("missing inner bvh32 dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();
    let mut inner_addr_regs = Vec::new();
    for a in inner_addr_ops {
        if let Operand::Vector { reg, dwords } = *a {
            inner_addr_regs.extend((0..dwords).map(|k| reg + u16::from(k)));
        }
    }
    if inner_addr_regs.len() != 11 {
        return Err(format!("expected 11 inner bvh32 addr VGPRs, got {}", inner_addr_regs.len()));
    }
    let inner_v_node = inner_inst
        .read(Reg::V(inner_addr_regs[0]))
        .ok_or("missing inner v_node read")?;

    // Trace `tmax`, `origin`, `dir` from outer `image_bvh_intersect_ray`!
    // Layout: `[v_node, v_tmax, orig_x, orig_y, orig_z, dir_x, dir_y, dir_z, inv_dx, inv_dy, inv_dz]`.
    let (tmax_val, tmax_is_phi) = ir
        .trace_ray_input(outer_addr[1], outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 tmax")?;
    let tmax_phi = tmax_is_phi.then_some(tmax_val);
    let mut origin_vals = [Value(0); 3];
    let mut dir_vals = [Value(0); 3];
    for c in 0..3 {
        origin_vals[c] = ir
            .trace_ray_input(outer_addr[2 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 origin[{c}]"))?
            .0;
        dir_vals[c] = ir
            .trace_ray_input(outer_addr[5 + c], outer_header, &outer_blocks)
            .ok_or_else(|| format!("cannot trace outer bvh32 dir[{c}]"))?
            .0;
    }

    // Extract scalar `cur_inst` (`s_node` feeding `v_mov_b32 v_node, s_node` -> `outer_addr[0]`)!
    let s_node_raw = strip_plain_mov(ir, st, outer_addr[0]);
    let s_node_phi = ir
        .trace_to_header_phi(s_node_raw, outer_header, &outer_blocks)
        .ok_or("cannot trace outer bvh32 s_node to outer_header PHI")?;

    // Find per-lane active mask (`v_and_b32 v_tmp, s_active, v_lshlrev_b32(v_mbcnt, 1)`) in `outer_header`!
    let (active_mask, mut bvh32_preloop_regs) =
        find_bvh32_active_mask_and_preloop(ir, st, outer_header, &outer_blocks);

    // 4. Trace TLAS source & pre-loop `s_load_dword s_root, [TLAS + 48]`!
    let (tlas_info, tlas_root_load) =
        trace_tlas_source_bvh32(parts, ir, outer_rsrc_lo, s_node_phi, outer_header, &outer_blocks)?;

    // Also record pre-loop `v_writelane_b32 v_stack, 0, 12/13/14` stack VGPR (and its chain
    // of `v_writelane_b32` sites feeding only `outer_blocks`) for dead pre-loop cleanup AND
    // cross-query liveness pruning!
    let mut bvh32_preloop_dead: Vec<Site> = Vec::new();
    let mut wl_seen: HashSet<Site> = HashSet::new();
    for phi in &p.blocks[outer_header].phis {
        if matches!(phi.reg, Reg::V(_))
            && let Some(ev) = ir.header_phi_entry_val(phi.value, &outer_blocks)
        {
            bvh32_preloop_regs.push(ev);
            let mut wl_work = vec![ev];
            while let Some(v) = wl_work.pop() {
                if let Some(&s) = ir.def_inst.get(&v)
                    && !outer_blocks.contains(&s.0)
                    && ir.inst(s).name() == "v_writelane_b32"
                    && wl_seen.insert(s)
                {
                    let only_chain = ir.inst_uses.get(&v).is_none_or(|us| {
                        us.iter().all(|&u| {
                            outer_blocks.contains(&u.0)
                                || wl_seen.contains(&u)
                                || ir.inst(u).name() == "v_writelane_b32"
                        })
                    }) && ir.phi_uses.get(&v).is_none_or(|ps| {
                        ps.iter().all(|&(pb, _)| outer_blocks.contains(&pb))
                    });
                    if only_chain {
                        bvh32_preloop_dead.push(s);
                        for &(_, rv) in &ir.inst(s).reads {
                            wl_work.push(rv);
                        }
                    }
                }
            }
        }
    }

    // 5. Collect outer instance `dw0_vals`, scalar `cur_inst_vals`, and inner `cur_tri_vals`!
    let leaf_info = find_leaf_fetch_info_bvh32(
        ir,
        parts.st,
        inner_bvh,
        inner_v_node,
        s_node_phi,
        outer_header,
        &outer_blocks,
        inner_header,
        &inner_blocks,
    )?;

    // 6. Extract scalar instance mask (in `outer_blocks \ inner_blocks`) & `v_bfi_b32 ..., 60, ...` flags!
    let inst_block_info =
        find_instance_block_info_bvh32(ir, parts.st, &leaf_info, &outer_blocks, &inner_blocks)?;

    // 7. Find triangle-hit block & optional non-opaque callback inside `inner_blocks`
    //    (tracing PHIs all the way back to `outer_header`!).
    let tri_info = find_triangle_hit_info(
        parts,
        ir,
        outer_header,
        latch,
        &outer_blocks,
        inner_bvh_res,
        tmax_val,
        tmax_phi,
        &leaf_info,
        &inst_block_info,
    )?;

    // Combine constant ray flags (never force opaque when dynamic ray flags exist).
    let mut const_ray_flags = inst_block_info.cull_flags;
    if tri_info.callback.is_none() {
        const_ray_flags |= if tri_info.cull_non_opaque {
            ray_flag::CULL_NON_OPAQUE
        } else if tri_info.cull_opaque {
            ray_flag::CULL_OPAQUE
        } else if inst_block_info.dyn_ray_flags.is_none() {
            ray_flag::FORCE_OPAQUE
        } else {
            ray_flag::NONE
        };
    } else {
        const_ray_flags |= inst_block_info.opacity_flags;
    }
    if tri_info.accept_first_hit {
        const_ray_flags |= ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    Ok(LoopCandidate {
        is_bvh32: true,
        bvh_site: outer_bvh,
        header: outer_header,
        latch,
        exit,
        loop_blocks: outer_blocks,
        entry_preds,
        origin_vals,
        dir_vals,
        tmax_val,
        tmax_phi,
        active_mask,
        tlas_info,
        inst_block_info,
        tri_info,
        const_ray_flags,
        tlas_root_load,
        bvh32_preloop_regs,
        bvh32_preloop_dead,
    })
}

/// Strips only unguarded, modifier-free `v_mov_b32` / `s_mov_b32` copies.
fn strip_plain_mov(ir: &IrIndex<'_>, st: &crate::structure::Structured, mut v: Value) -> Value {
    for _ in 0..16 {
        let Some(&site) = ir.def_inst.get(&v) else {
            break;
        };
        if st.guards[site.0][site.1].is_some() {
            break;
        }
        let inst = ir.inst(site);
        let next = match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 && is_plain_valu(val) => {
                read_op(inst, &val.src[0])
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => read_op(inst, &src[0]),
            _ => None,
        };
        let Some(n) = next else { break };
        if n == v {
            break;
        }
        v = n;
    }
    v
}

/// Resolves a 32-bit constant only through modifier-free `v_mov_b32` / `s_mov_b32`
/// copies (or scalar constant producers) whose guard satisfies `guard_ok`.
fn plain_const_val_with(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    mut v: Value,
    guard_ok: impl Fn(Site, Option<crate::structure::Bool>) -> bool,
) -> Option<u32> {
    for _ in 0..16 {
        let &site = ir.def_inst.get(&v)?;
        if !guard_ok(site, st.guards[site.0][site.1]) {
            return None;
        }
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 && is_plain_valu(val) => {
                if let Some(c) = const_u32(&val.src[0]) {
                    return Some(c);
                }
                let n = read_op(inst, &val.src[0])?;
                if n == v {
                    return None;
                }
                v = n;
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(c) = const_u32(&src[0]) {
                    return Some(c);
                }
                let n = read_op(inst, &src[0])?;
                if n == v {
                    return None;
                }
                v = n;
            }
            ("s_movk_i32", Fields::Sop { imm: Some(imm), .. }) => {
                return Some((*imm as i16 as i32) as u32);
            }
            ("s_brev_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                return const_u32(&src[0]).map(u32::reverse_bits);
            }
            _ => return None,
        }
    }
    None
}

/// Resolves a 32-bit constant only through unguarded, modifier-free `v_mov_b32` / `s_mov_b32`
/// copies (or unguarded scalar constant producers).
fn plain_const_val(ir: &IrIndex<'_>, st: &crate::structure::Structured, v: Value) -> Option<u32> {
    plain_const_val_with(ir, st, v, |_, g| g.is_none())
}

/// Returns true iff `v` has no source/destination modifiers (neg/abs/clamp/omod/sdwa/dpp).
fn is_plain_valu(v: &crate::gfx10::Valu) -> bool {
    v.neg == 0 && v.abs == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none()
}

/// Returns true iff `inst` at `site` unconditionally overwrites its full 32-bit destination
/// VGPR(s) across all active lanes (no EXEC guard, no DPP, no partial-half/byte preserve,
/// no cross-lane partial write, no RMW/M0-relative write, and no sub-32-bit/atomic memory op).
/// Returns true iff `inst` itself is an unguarded-shape full 32-bit VGPR overwrite
/// (disregarding `st.guards`), rejecting partial 16-bit writes, DPP/SDWA partial writes,
/// cross-lane/M0-relative moves, RMW accumulators, DS/scalar/export ops, and sub-32-bit/atomic loads.
fn unconditionally_overwrites_vgpr_32_shape(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(val) => {
            if val.dpp.is_some() || val.sdwa.is_some_and(|s| s.dst_unused == 2 || s.dst_sel > 6) {
                return false;
            }
            if matches!(
                name,
                "v_swap_b32"
                    | "v_writelane_b32"
                    | "v_permlane16_b32"
                    | "v_permlanex16_b32"
                    | "v_movrels_b32"
                    | "v_movreld_b32"
                    | "v_movrelsd_b32"
                    | "v_movrelsd_2_b32"
                    | "v_swaprel_b32"
                    | "v_fmac_f32"
                    | "v_mac_f32"
                    | "v_mac_legacy_f32"
                    | "v_fmac_f16"
                    | "v_mac_f16"
                    | "v_pk_fmac_f16"
                    | "v_dot2c_f32_f16"
                    | "v_dot4c_i32_i8"
            ) {
                return false;
            }
            if name.ends_with("_f16")
                || name.ends_with("_u16")
                || name.ends_with("_i16")
                || name.ends_with("_b16")
                || name.contains("_f16_")
                || name.starts_with("v_fma_mixlo_")
                || name.starts_with("v_fma_mixhi_")
                || name.starts_with("v_interp_p2")
            {
                return false;
            }
            true
        }
        Fields::Vintrp { .. } => !name.starts_with("v_interp_p2") && !name.ends_with("_f16"),
        Fields::Flat { .. } => {
            name.contains("_load_")
                && (name.ends_with("_dword")
                    || name.ends_with("_dwordx2")
                    || name.ends_with("_dwordx3")
                    || name.ends_with("_dwordx4"))
        }
        Fields::Buffer { tfe, .. } => {
            !*tfe
                && name.contains("_load_")
                && !name.contains("atomic")
                && !name.contains("d16")
                && !name.contains("ubyte")
                && !name.contains("sbyte")
                && !name.contains("ushort")
                && !name.contains("sshort")
        }
        Fields::Image { d16, tfe, lwe, .. } => {
            !*d16
                && !*tfe
                && !*lwe
                && !name.contains("atomic")
                && !name.contains("store")
        }
        Fields::Ds { .. }
        | Fields::Sop { .. }
        | Fields::Sopp { .. }
        | Fields::Smem { .. }
        | Fields::Exp { .. } => false,
    }
}

fn unconditionally_overwrites_vgpr_32(
    inst: &Inst,
    st: &crate::structure::Structured,
    site: Site,
) -> bool {
    st.guards[site.0][site.1].is_none() && unconditionally_overwrites_vgpr_32_shape(inst)
}

/// Returns true iff `site` executes inside a self-contained waterfall `s_andn2_wrexec`
/// loop block that visits every active lane matching `v_cmpx_*` before restoring `EXEC`.
fn is_waterfall_exec_loop_overwrite(p: &Program, site: Site) -> bool {
    let blk = &p.blocks[site.0];
    let crate::ir::Exit::Branch { taken, not_taken } = blk.exit else {
        return false;
    };
    if taken != site.0
        || not_taken == site.0
        || blk.insts.last().map(Inst::name) != Some("s_cbranch_execnz")
    {
        return false;
    }
    let has_wrexec_after = blk.insts[site.1 + 1..]
        .iter()
        .any(|i| matches!(i.name(), "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64"));
    if !has_wrexec_after {
        return false;
    }
    let exec_writes_before = blk.insts[..=site.1]
        .iter()
        .filter(|i| i.writes.iter().any(|&(r, _)| r == Reg::S(EXEC)))
        .collect::<Vec<_>>();
    if exec_writes_before.len() != 1 || !exec_writes_before[0].name().starts_with("v_cmpx_") {
        return false;
    }
    p.blocks[not_taken].insts.first().is_some_and(|i| {
        matches!(i.name(), "s_mov_b32" | "s_mov_b64")
            && i.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
    })
}

/// Returns true iff guarded instruction `start` only reads `start_val` as an implicit
/// `old_dst` of one 32-bit `Reg::V` register, unconditionally overwrites that 32-bit register
/// when its guard holds, and is followed in the same basic block by a straight-line single-use
/// chain of implicit-only full-32-bit overwrites whose guards cover every active lane reaching
/// `start.0` (`st.bools.meet(&conds) == false`).
fn guarded_vgpr_overwrite_closes_in_block(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Site,
    start_val: Value,
) -> bool {
    let b = start.0;
    let mut conds = Vec::new();
    let mut site = start;
    let mut val = start_val;
    for _ in 0..32 {
        let ui = ir.inst(site);
        if !unconditionally_overwrites_vgpr_32_shape(ui) {
            return false;
        }
        let mut reg_opt = None;
        for &(r, rv) in &ui.reads {
            if rv == val {
                if !matches!(r, Reg::V(_)) || is_explicit_read(ui, r) || reg_opt.is_some() {
                    return false;
                }
                reg_opt = Some(r);
            }
        }
        let Some(reg) = reg_opt else {
            return false;
        };
        let Some(next_val) = ui.write(reg) else {
            return false;
        };
        match st.guards[b][site.1] {
            None => return true,
            Some(g) => conds.push((g, false)),
        }
        if !st.bools.meet(&conds) {
            return true;
        }
        if conds.len() > 1 {
            let mut with_reach = Vec::with_capacity(conds.len() + 1);
            with_reach.push((st.reach[b], true));
            with_reach.extend_from_slice(&conds);
            if !st.bools.meet(&with_reach) {
                return true;
            }
        }
        if ir.phi_uses.get(&next_val).is_some_and(|ps| !ps.is_empty()) {
            return false;
        }
        let uses = ir.inst_uses.get(&next_val).map_or(&[][..], Vec::as_slice);
        if uses.len() != 1 {
            return false;
        }
        let next_site = uses[0];
        if next_site.0 != b || next_site.1 <= site.1 {
            return false;
        }
        site = next_site;
        val = next_val;
    }
    false
}

/// Returns true iff `phi` is a `Reg::V(_)` exit PHI whose value is never read
/// explicitly and whose uses are exclusively full-32-bit VGPR overwrites (either
/// unguarded or closing across an exhaustive same-block guard partition).
fn is_dead_vgpr_exit_phi(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    phi: &crate::ir::Phi,
) -> bool {
    if !matches!(phi.reg, Reg::V(_)) {
        return false;
    }
    let mut seen = HashSet::new();
    let mut work = vec![phi.value];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(us) = ir.inst_uses.get(&v) {
            for &u in us {
                let ui = ir.inst(u);
                if ui
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
                {
                    return false;
                }
                if !unconditionally_overwrites_vgpr_32(ui, st, u)
                    && !guarded_vgpr_overwrite_closes_in_block(ir, st, u, v)
                {
                    return false;
                }
            }
        }
        if let Some(ps) = ir.phi_uses.get(&v) {
            for &(pb, pi) in ps {
                let next_phi = &ir.p.blocks[pb].phis[pi];
                if !matches!(next_phi.reg, Reg::V(_)) {
                    return false;
                }
                work.push(next_phi.value);
            }
        }
    }
    true
}

/// Returns true if `pb` is a forward merge block (not a loop header) inside `outer_blocks`.
fn is_forward_merge_in_loop(ir: &IrIndex<'_>, pb: usize, outer_blocks: &HashSet<usize>) -> bool {
    outer_blocks.contains(&pb)
        && ir.rpo[pb] != usize::MAX
        && !ir.p.blocks[pb]
            .preds
            .iter()
            .any(|&pr| ir.rpo[pr] != usize::MAX && ir.rpo[pr] >= ir.rpo[pb])
}

/// Canonicalizes an incoming PHI edge `(pred, arg)` by walking single-predecessor
/// acyclic jump-only pass-through blocks inside `outer_blocks` that do not define `val`.
fn canonicalize_rejoin_edge(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    outer_blocks: &HashSet<usize>,
    pred: usize,
    arg: Value,
) -> (usize, Value) {
    let val = strip_plain_mov(ir, st, arg);
    let mut cur = pred;
    for _ in 0..8 {
        if !outer_blocks.contains(&cur)
            || ir.def_block.get(&arg) == Some(&cur)
            || ir.def_block.get(&val) == Some(&cur)
            || !matches!(ir.p.blocks[cur].exit, crate::ir::Exit::Jump(_))
        {
            break;
        }
        let preds = &ir.p.blocks[cur].preds;
        if preds.len() != 1 {
            break;
        }
        let only_pred = preds[0];
        if ir.rpo[only_pred] == usize::MAX || ir.rpo[only_pred] >= ir.rpo[cur] {
            break;
        }
        cur = only_pred;
    }
    (cur, val)
}

/// Returns true if `a` and `b` represent the same value, either directly or as
/// structurally equivalent forward-merge rejoin PHIs inside `outer_blocks`
/// (e.g. when DXC duplicates a box/stack-pop merge block behind a 1-pred `s_nop`
/// bridge block). Requires every canonical origin block within a PHI to be
/// distinct so swapped conditional-branch arms can never alias.
fn rejoin_vals_equivalent(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    outer_blocks: &HashSet<usize>,
    a: Value,
    b: Value,
    depth: usize,
) -> bool {
    let a = strip_plain_mov(ir, st, a);
    let b = strip_plain_mov(ir, st, b);
    if a == b {
        return true;
    }
    if depth >= 4 {
        return false;
    }
    let (Some(&(pb1, pi1)), Some(&(pb2, pi2))) = (ir.def_phi.get(&a), ir.def_phi.get(&b)) else {
        return false;
    };
    if !is_forward_merge_in_loop(ir, pb1, outer_blocks)
        || !is_forward_merge_in_loop(ir, pb2, outer_blocks)
    {
        return false;
    }
    let preds1 = &ir.p.blocks[pb1].preds;
    let args1 = &ir.p.blocks[pb1].phis[pi1].args;
    let preds2 = &ir.p.blocks[pb2].preds;
    let args2 = &ir.p.blocks[pb2].phis[pi2].args;
    if preds1.len() != args1.len() || preds2.len() != args2.len() || args1.len() != args2.len() || args1.is_empty() {
        return false;
    }
    let mut canon1: Vec<(usize, Value)> = preds1
        .iter()
        .zip(args1)
        .map(|(&pr, &av)| canonicalize_rejoin_edge(ir, st, outer_blocks, pr, av))
        .collect();
    let mut canon2: Vec<(usize, Value)> = preds2
        .iter()
        .zip(args2)
        .map(|(&pr, &av)| canonicalize_rejoin_edge(ir, st, outer_blocks, pr, av))
        .collect();
    canon1.sort_unstable_by_key(|&(pr, _)| pr);
    canon2.sort_unstable_by_key(|&(pr, _)| pr);
    if canon1.windows(2).any(|w| w[0].0 == w[1].0) || canon2.windows(2).any(|w| w[0].0 == w[1].0) {
        return false;
    }
    canon1
        .iter()
        .zip(&canon2)
        .all(|(&(p1, v1), &(p2, v2))| p1 == p2 && rejoin_vals_equivalent(ir, st, outer_blocks, v1, v2, depth + 1))
}

pub(in crate::emit) fn select_bvh32_exit_latch(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    exit: usize,
    exit_preds: &[usize],
    outer_blocks: &HashSet<usize>,
) -> Result<usize, String> {
    let mut cands: Vec<usize> = exit_preds
        .iter()
        .copied()
        .filter(|&p| ir.rpo[p] != usize::MAX && ir.p.blocks[exit].preds.contains(&p))
        .collect();
    if cands.is_empty() {
        return Err("no reachable CFG exit predecessor for bvh32 outer loop".to_owned());
    }
    let backedge = ir.rpo[exit] <= ir.rpo[cands[0]];
    if cands.iter().any(|&p| (ir.rpo[exit] <= ir.rpo[p]) != backedge) {
        return Err("inconsistent back-edge polarity across bvh32 loop exits".to_owned());
    }

    // Check every live non-EXEC PHI at `exit` (ignoring only dead VGPR PHIs whose
    // sole uses are unguarded, non-preserving implicit old-dst VGPR overwrites) so
    // picking one exit predecessor never drops live SGPR/SCC/VGPR traversal state.
    let phi_has_real_live_use = |phi: &crate::ir::Phi| -> bool {
        if !(ir.inst_uses.contains_key(&phi.value) || ir.phi_uses.contains_key(&phi.value)) {
            return false;
        }
        !is_dead_vgpr_exit_phi(ir, st, phi)
    };

    let mut header_opt = None;
    for phi in &ir.p.blocks[exit].phis {
        if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
            continue;
        }
        if !phi_has_real_live_use(phi) {
            continue;
        }
        for &p in &cands {
            if let Some(idx) = ir.p.blocks[exit].preds.iter().position(|&q| q == p) {
                let av = strip_plain_mov(ir, st, phi.args[idx]);
                if let Some(&(hb, _)) = ir.def_phi.get(&av)
                    && outer_blocks.contains(&hb)
                    && ir.rpo[hb] <= ir.rpo[p]
                {
                    header_opt.get_or_insert(hb);
                }
            }
        }
    }

    let is_loop_def = |v: Value| {
        let vs = strip_plain_mov(ir, st, v);
        ir.def_block.get(&vs).is_some_and(|b| outer_blocks.contains(b))
    };

    // Sort candidates so higher `loop_def` count and latest RPO come first.
    cands.sort_by(|&a, &b| {
        let score = |p: usize| -> (usize, usize, usize) {
            let mut loop_defs = 0usize;
            for phi in &ir.p.blocks[exit].phis {
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    continue;
                }
                if !phi_has_real_live_use(phi) {
                    continue;
                }
                if let Some(idx) = ir.p.blocks[exit].preds.iter().position(|&q| q == p)
                    && is_loop_def(phi.args[idx])
                {
                    loop_defs += 1;
                }
            }
            let non_jump = usize::from(!matches!(st.exits[p], LaneExit::Jump(_)));
            (loop_defs, non_jump, ir.rpo[p])
        };
        score(b).cmp(&score(a))
    });

    let chosen = cands[0];
    let chosen_idx = ir.p.blocks[exit]
        .preds
        .iter()
        .position(|&q| q == chosen)
        .ok_or("selected latch not in exit preds")?;

    // Verify all other exit preds agree with `chosen` on every live non-EXEC `exit` PHI
    // (or bring only a matching pre-loop entry value of a `header` PHI on an early exit,
    // or a structurally equivalent forward-merge rejoin PHI inside `outer_blocks`).
    for phi in &ir.p.blocks[exit].phis {
        if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
            continue;
        }
        if !phi_has_real_live_use(phi) {
            continue;
        }
        let chosen_arg = strip_plain_mov(ir, st, phi.args[chosen_idx]);
        let chosen_entry = ir
            .def_phi
            .get(&chosen_arg)
            .filter(|&&(hb, _)| header_opt == Some(hb) || outer_blocks.contains(&hb))
            .and_then(|_| ir.header_phi_entry_val(chosen_arg, outer_blocks))
            .map(|ev| strip_plain_mov(ir, st, ev));
        for &other in &cands[1..] {
            let Some(other_idx) = ir.p.blocks[exit].preds.iter().position(|&q| q == other) else {
                continue;
            };
            let other_arg = strip_plain_mov(ir, st, phi.args[other_idx]);
            if other_arg == chosen_arg {
                continue;
            }
            if chosen_entry == Some(other_arg) && !is_loop_def(other_arg) {
                continue;
            }
            if rejoin_vals_equivalent(ir, st, outer_blocks, chosen_arg, other_arg, 0) {
                continue;
            }
            return Err(format!(
                "bvh32 multi-exit PHI {:?} disagrees across B{chosen} ({chosen_arg:?}) and B{other} ({other_arg:?})",
                phi.value
            ));
        }
    }

    Ok(chosen)
}

/// Steps 8..10: Verifies live-outs, attribute loads, and dead pre-loop setup
/// for `cand`, ignoring `other_skipped` (non-callback blocks of other active
/// candidates) and `other_dead_sites` (their dead pre-loop stack-init chains)
/// while still seeding `other_seeds` (their lifted entry inputs).
fn finalize_candidate(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    cand: &LoopCandidate,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
) -> Result<FinalizedCandidate, String> {
    let p = parts.p;
    let st = parts.st;

    // 8. Identify EVERY genuinely live-out SSA value defined in `loop_blocks` and
    //    used outside `loop_blocks`, and verify every single one is accounted for!
    let (live_outs, accumulators, committed_inst_vals, committed_tri_vals) = classify_live_outs(
        ir,
        st,
        cand.header,
        cand.latch,
        cand.exit,
        &cand.loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
        &cand.origin_vals,
        &cand.dir_vals,
        cand.tmax_val,
        cand.tmax_phi,
        &cand.tri_info,
    )?;

    // 9. Identify ALL `global_load_dword*` attribute loads (both candidate loads
    //    inside `callback` and committed loads outside `loop_blocks`), and verify
    //    there are ZERO unrecognized BVH memory loads (e.g. vertex position fetch
    //    `0x43312210`)!
    let mut attr_loads = Vec::new();
    let mut dead_sites_raw = Vec::new();

    // 9a. Candidate attribute loads inside callback (if any).
    if let Some(cb) = &cand.tri_info.callback {
        let cb_sites = callback_sites(p, cb);
        let cand_inst_set: HashSet<Value> = cb.cand_insts.iter().copied().collect();
        let cand_tri_set: HashSet<Value> = cb.cand_tris.iter().copied().collect();
        find_attr_loads(
            ir,
            st,
            &cb_sites,
            &cand.tlas_info,
            &cand_inst_set,
            &cand_tri_set,
            true,
            &mut attr_loads,
            &mut dead_sites_raw,
        )?;
    }

    // 9b. Committed attribute loads outside `loop_blocks` (ignoring other skipped loops).
    let post_sites: Vec<Site> = (0..p.blocks.len())
        .filter(|b| !cand.loop_blocks.contains(b) && !other_skipped.contains(b))
        .flat_map(|b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .collect();
    find_attr_loads(
        ir,
        st,
        &post_sites,
        &cand.tlas_info,
        &committed_inst_vals,
        &committed_tri_vals,
        false,
        &mut attr_loads,
        &mut dead_sites_raw,
    )?;

    // 10. Find dead pre-loop setup instructions (TLAS+48 root load, LDS stack init `ds_write_b32` + `v_mbcnt`).
    if !cand.is_bvh32 {
        collect_dead_preloop_sites(ir, &cand.tlas_info, cand.header, &cand.loop_blocks, &mut dead_sites_raw);
    }

    let dead_sites = dead_sites_raw.into_iter().map(|s| (s, 0u32)).collect();
    Ok(FinalizedCandidate {
        live_outs,
        accumulators,
        attr_loads,
        dead_sites,
        committed_inst_vals,
        committed_tri_vals,
    })
}

// ---------------------------------------------------------------------------
// Step 4: TLAS Source Tracing
// ---------------------------------------------------------------------------

pub(super) enum TlasKind {
    Table((u8, u32)),
    Heap {
        const_off: u32,
        dynamic: Option<Value>,
        dynamic2: Option<Value>,
        nonuniform: bool,
    },
}

pub(super) struct TlasInfo {
    pub(super) kind: TlasKind,
    pub(super) load_site: Site,
    /// Masked TLAS VA low (`s_and_b32 ..., d0, 0xffffff00`).
    pub(super) tlas_lo_vals: HashSet<Value>,
    /// Shifted TLAS base low (`s_lshr_b64 ..., [d0:d1], 8`) and its direct
    /// non-PHI register copies (used to identify cross-query merge PHIs).
    pub(super) tlas_shr8_lo_vals: HashSet<Value>,
}

fn trace_tlas_source(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    bvh_ptr_lo: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<TlasInfo, String> {
    // `bvh_ptr_lo` is `v_add_co_u32(v_lshlrev_b64(cur_base, 5), cur_node)`.
    let add_site = *ir
        .def_inst
        .get(&bvh_ptr_lo)
        .ok_or("bvh ptr_lo has no def inst")?;
    let add_inst = ir.inst(add_site);
    let Fields::Valu(add_v) = &add_inst.fields else {
        return Err("bvh ptr_lo def is not VALU".to_owned());
    };
    let mut cur_base_val = None;
    for op in &add_v.src {
        if let Some(sv) = read_op(add_inst, op)
            && let Some(&shl_site) = ir.def_inst.get(&sv)
        {
            let shl_inst = ir.inst(shl_site);
            if shl_inst.name() == "v_lshlrev_b64"
                && let Fields::Valu(shl_v) = &shl_inst.fields
                && shl_v.src.len() >= 2
                && const_u32(&shl_v.src[0]) == Some(5)
            {
                cur_base_val = read_op_word(shl_inst, &shl_v.src[1], 0);
            }
        }
    }
    let cur_base_val = cur_base_val.ok_or("cannot find v_lshlrev_b64(..., 5) feeding bvh ptr")?;
    let base_phi = ir
        .trace_to_header_phi(cur_base_val, header, loop_blocks)
        .ok_or("cannot trace cur_base to header PHI")?;
    let entry_base = ir
        .header_phi_entry_val(base_phi, loop_blocks)
        .ok_or("cur_base PHI has no entry value")?;
    let tlas_base_lo = strip_plain_mov(ir, parts.st, entry_base);

    // `tlas_base_lo` comes from `s_lshr_b64 s[base_lo:base_hi], s[d0:d1], 8`.
    let shr_site = *ir
        .def_inst
        .get(&tlas_base_lo)
        .ok_or("tlas_base_lo has no def")?;
    trace_tlas_from_shr(parts, ir, shr_site, loop_blocks)
}

/// Traces a Template B outer `image_bvh_intersect_ray`'s `rsrc[0]` (`tlas_base_lo`)
/// back through copies, `v_readlane_b32`/`v_readfirstlane_b32`, and `outer_header`
/// PHIs to `s_lshr_b64`, and also locates the pre-loop `s_load_dword [TLAS+48]`
/// feeding `s_node_phi`.
fn trace_tlas_source_bvh32(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    rsrc_lo: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> Result<(TlasInfo, Option<Site>), String> {
    let mut cur = rsrc_lo;
    let mut visited = HashSet::new();
    let mut shr_site = None;
    for _ in 0..32 {
        if !visited.insert(cur) {
            break;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&cur) {
            if pb == outer_header {
                if let Some(ev) = ir.header_phi_entry_val(cur, outer_blocks) {
                    cur = ev;
                    continue;
                }
                break;
            }
            let blk = &ir.p.blocks[pb];
            if let Some(&arg) = blk
                .preds
                .iter()
                .zip(&blk.phis[pi].args)
                .find(|&(&pr, _)| ir.rpo[pr] < ir.rpo[pb])
                .map(|(_, a)| a)
            {
                cur = arg;
                continue;
            }
            break;
        }
        let Some(&site) = ir.def_inst.get(&cur) else {
            break;
        };
        let inst = ir.inst(site);
        match (inst.name(), &inst.fields) {
            ("s_lshr_b64", _) => {
                shr_site = Some(site);
                break;
            }
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                if let Some(n) = read_op(inst, &src[0]) {
                    cur = n;
                    continue;
                }
            }
            ("v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32", Fields::Valu(val))
                if !val.src.is_empty() =>
            {
                if let Some(n) = read_op(inst, &val.src[0]) {
                    cur = n;
                    continue;
                }
            }
            _ => {}
        }
        break;
    }
    let shr_site = shr_site.ok_or("cannot trace bvh32 rsrc[0] back to s_lshr_b64")?;
    let tlas_info = trace_tlas_from_shr(parts, ir, shr_site, outer_blocks)?;

    // Locate the pre-loop `s_load_dword s_root, [TLAS + 48]` feeding `s_node_phi`!
    let mut tlas_root_load = None;
    if let Some(entry_node) = ir.header_phi_entry_val(s_node_phi, outer_blocks) {
        let entry_node = strip_plain_mov(ir, parts.st, entry_node);
        if let Some(&ls) = ir.def_inst.get(&entry_node)
            && !outer_blocks.contains(&ls.0)
            && ir.inst(ls).name() == "s_load_dword"
        {
            // Verify every use of `entry_node` outside `outer_blocks` is ONLY `s_cmp_*` against 0!
            let safe = ir.inst_uses.get(&entry_node).is_none_or(|us| {
                us.iter().all(|&u| {
                    if outer_blocks.contains(&u.0) {
                        return true;
                    }
                    let ui = ir.inst(u);
                    matches!(ui.name(), "s_cmp_gt_i32" | "s_cmp_lt_i32" | "s_cmp_le_i32" | "s_cmp_ge_i32")
                        && matches!(&ui.fields, Fields::Sop { src, .. } if src.iter().any(|o| const_u32(o) == Some(0)))
                })
            });
            if safe {
                tlas_root_load = Some(ls);
            }
        }
    }

    Ok((tlas_info, tlas_root_load))
}

/// Returns true if an SSA scalar index/offset value depends on a per-lane VGPR
/// operation (`v_readfirstlane_b32`, `v_readlane_b32`, `v_permlane*`, or any VGPR read).
fn uses_per_lane_source(ir: &IrIndex<'_>, root: Value) -> bool {
    let mut visited = HashSet::new();
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        if !visited.insert(v) || visited.len() > 256 {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            let inst = ir.inst(site);
            let name = inst.name();
            if name.starts_with("v_readfirstlane")
                || name.starts_with("v_readlane")
                || name.starts_with("v_permlane")
            {
                return true;
            }
            for &(r, rv) in &inst.reads {
                if matches!(r, Reg::V(_)) {
                    return true;
                }
                if !matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) && r != Reg::Scc {
                    work.push(rv);
                }
            }
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if matches!(ir.p.blocks[pb].phis[pi].reg, Reg::V(_)) {
                return true;
            }
            for &arg in &ir.p.blocks[pb].phis[pi].args {
                work.push(arg);
            }
        }
    }
    false
}

fn trace_tlas_from_shr(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    shr_site: Site,
    loop_blocks: &HashSet<usize>,
) -> Result<TlasInfo, String> {
    let shr_inst = ir.inst(shr_site);
    if shr_inst.name() != "s_lshr_b64" {
        return Err(format!("expected s_lshr_b64 for tlas_base, got {}", shr_inst.name()));
    }
    let Fields::Sop { src, dst, .. } = &shr_inst.fields else {
        return Err("s_lshr_b64 not Sop".to_owned());
    };
    let d0_raw = read_op_word(shr_inst, &src[0], 0).ok_or("missing s_lshr_b64 src lo")?;
    let d0 = strip_plain_mov(ir, parts.st, d0_raw);

    // `d0` is dword 0 of `s_load_dwordx4` (or `s_load_dwordx2`, or coalesced `x8`/`x16`).
    let load_site = *ir.def_inst.get(&d0).ok_or("tlas d0 has no def")?;
    if loop_blocks.contains(&load_site.0) {
        return Err("TLAS s_load is inside traversal loop".to_owned());
    }
    let load_inst = ir.inst(load_site);
    if !load_inst.name().starts_with("s_load_dword") {
        return Err(format!("expected s_load_dword* for TLAS descriptor, got {}", load_inst.name()));
    }
    let Fields::Smem { data: Some(Operand::Scalar { code: ld_reg, dwords: ld_dw }), .. } =
        load_inst.fields
    else {
        return Err("TLAS s_load has non-scalar data".to_owned());
    };
    if ld_dw < 2 {
        return Err("TLAS s_load < 2 dwords".to_owned());
    }
    let d0_reg = load_inst
        .writes
        .iter()
        .find_map(|&(r, w)| match r {
            Reg::S(sr) if w == d0 => Some(sr),
            _ => None,
        })
        .ok_or("missing d0 reg in TLAS s_load")?;
    if d0_reg < ld_reg {
        return Err("TLAS d0 register precedes s_load base register".to_owned());
    }
    let dword_off = u32::from(d0_reg - ld_reg);
    if dword_off + 2 > u32::from(ld_dw) {
        return Err("TLAS d0 descriptor out of bounds of coalesced s_load".to_owned());
    }

    let addr = parts
        .res
        .scalar
        .iter()
        .find(|&&(s, _)| s == load_site)
        .map(|&(_, a)| a)
        .ok_or("TLAS s_load not in res.scalar")?;
    let rp = parts
        .native
        .layout
        .get(addr.param)
        .copied()
        .ok_or("TLAS address param out of range")?;
    let eff_offset = addr.offset.wrapping_add(dword_off.saturating_mul(4));
    let kind = if rp.root == RootType::Table
        && addr.dynamic.is_none()
        && addr.dynamic2.is_none()
        && eff_offset.is_multiple_of(4)
    {
        TlasKind::Table((rp.slot, eff_offset / 4))
    } else if rp.root == RootType::ResourceHeap {
        for dv in [addr.dynamic, addr.dynamic2].into_iter().flatten() {
            if ir.def_block.get(&dv).is_some_and(|b| loop_blocks.contains(b)) {
                return Err("heap TLAS dynamic index defined inside traversal loop".to_owned());
            }
        }
        let nonuniform = parts.res.waterfall.loads.contains(&load_site)
            || [addr.dynamic, addr.dynamic2]
                .into_iter()
                .flatten()
                .any(|dv| uses_per_lane_source(ir, dv));
        TlasKind::Heap {
            const_off: eff_offset,
            dynamic: addr.dynamic,
            dynamic2: addr.dynamic2,
            nonuniform,
        }
    } else {
        return Err(format!(
            "TLAS load not a supported table/heap source: root={:?} off={} dyn={:?} dyn2={:?}",
            rp.root, eff_offset, addr.dynamic, addr.dynamic2
        ));
    };

    // Collect `d0` of `load_inst` and its masked VA forms:
    //  (1) `s_and_b32 ..., d0_copy, 0xffffff00`
    //  (2) `s_lshl_b64 ..., [base_lo_copy, _], 8` (Template B!)
    let mut tlas_lo_vals = HashSet::new();
    let mut d0_copies = vec![d0];
    let mut idx = 0;
    while idx < d0_copies.len() {
        let v = d0_copies[idx];
        idx += 1;
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if ui.name() == "s_mov_b32"
                    && let Some(w) = primary_write(ui)
                    && !d0_copies.contains(&w)
                {
                    d0_copies.push(w);
                }
            }
        }
    }
    for &v in &d0_copies {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if ui.name() == "s_and_b32"
                    && let Fields::Sop { src, .. } = &ui.fields
                    && src.iter().any(|o| const_u32(o) == Some(0xffff_ff00))
                    && let Some(w) = primary_write(ui)
                {
                    tlas_lo_vals.insert(w);
                }
            }
        }
    }

    // Also collect `s_lshl_b64 ..., [base_lo_copy, _], 8` from `shr_site` dst0,
    // and track direct non-PHI copies of `base_lo0` (`tlas_shr8_lo_vals`) for
    // cross-query Near+Far merge detection!
    let mut tlas_shr8_lo_vals = HashSet::new();
    if let Some(Operand::Scalar { code: shr_dst_reg, .. }) = *dst
        && let Some(base_lo0) = shr_inst.write(Reg::S(shr_dst_reg))
    {
        // Direct non-PHI copy closure for `tlas_shr8_lo_vals`.
        let mut shr_work = vec![base_lo0];
        tlas_shr8_lo_vals.insert(base_lo0);
        while let Some(bv) = shr_work.pop() {
            if let Some(uses) = ir.inst_uses.get(&bv) {
                for &u in uses {
                    let ui = ir.inst(u);
                    if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                        && ui.reads.iter().any(|&(r, rv)| rv == bv && is_explicit_read(ui, r))
                        && let Some(w) = primary_write(ui)
                        && tlas_shr8_lo_vals.insert(w)
                    {
                        shr_work.push(w);
                    }
                }
            }
        }

        let mut base_copies = vec![base_lo0];
        let mut seen_base = HashSet::from([base_lo0]);
        let mut bi = 0;
        while bi < base_copies.len() {
            let bv = base_copies[bi];
            bi += 1;
            if let Some(uses) = ir.inst_uses.get(&bv) {
                for &u in uses {
                    let ui = ir.inst(u);
                    if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                        && let Some(w) = primary_write(ui)
                        && seen_base.insert(w)
                    {
                        base_copies.push(w);
                    } else if ui.name() == "s_lshl_b64"
                        && let Fields::Sop { src: shl_src, dst: Some(Operand::Scalar { code: shl_dst, .. }), .. } = &ui.fields
                        && shl_src.len() >= 2
                        && const_u32(&shl_src[1]) == Some(8)
                        && read_op_word(ui, &shl_src[0], 0) == Some(bv)
                        && let Some(w) = ui.write(Reg::S(*shl_dst))
                    {
                        tlas_lo_vals.insert(w);
                    }
                }
            }
            if let Some(puses) = ir.phi_uses.get(&bv) {
                for &(pb, pi) in puses {
                    let pv = ir.p.blocks[pb].phis[pi].value;
                    if seen_base.insert(pv) {
                        base_copies.push(pv);
                    }
                }
            }
        }
    }

    let mut work: Vec<Value> = tlas_lo_vals.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if matches!(ui.name(), "s_mov_b32" | "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32")
                    && let Some(w) = primary_write(ui)
                    && tlas_lo_vals.insert(w)
                {
                    work.push(w);
                }
            }
        }
    }

    Ok(TlasInfo {
        kind,
        load_site,
        tlas_lo_vals,
        tlas_shr8_lo_vals,
    })
}

/// Finds the Template B per-lane active mask (`v_and_b32 v_tmp, s_active, v_lshlrev_b32(v_mbcnt, 1)`)
/// in `outer_header` and returns `(Some(s_active_entry_mask_val), preloop_regs_to_clean)`.
fn find_bvh32_active_mask_and_preloop(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
) -> (Option<Value>, Vec<Value>) {
    let mut preloop_regs = Vec::new();
    let blk = &ir.p.blocks[outer_header];
    let mut lane_bit_vals: HashSet<Value> = HashSet::new();
    for inst in &blk.insts {
        if inst.name() == "v_lshlrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[1]) == Some(1)
            && let Some(w) = primary_write(inst)
        {
            lane_bit_vals.insert(w);
            if let Some(mb) = read_op(inst, &v.src[0]) {
                preloop_regs.push(mb);
            }
        }
    }
    for inst in &blk.insts {
        if inst.name() == "v_and_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            let s_act = if b.is_some_and(|x| lane_bit_vals.contains(&x)) {
                a
            } else if a.is_some_and(|x| lane_bit_vals.contains(&x)) {
                b
            } else {
                continue;
            };
            if let Some(sa) = s_act
                && let Some(sa_phi) = ir.trace_to_header_phi(sa, outer_header, outer_blocks)
                && let Some(entry_act) = ir.header_phi_entry_val(sa_phi, outer_blocks)
            {
                let m = if st.masks.contains_key(&entry_act) {
                    Some(entry_act)
                } else {
                    let s = strip_plain_mov(ir, st, entry_act);
                    st.masks.contains_key(&s).then_some(s)
                };
                if m.is_some() {
                    return (m, preloop_regs);
                }
            }
        }
    }
    (None, preloop_regs)
}

// ---------------------------------------------------------------------------
// Step 5: Leaf / Instance Fetch Block
// ---------------------------------------------------------------------------

struct LeafFetchInfo {
    /// `inst_dwords[0]` plus any forward PHIs/copies inside `loop_blocks` (not crossing `header`).
    dw0_vals: HashSet<Value>,
    /// `cur_inst` VGPR/SGPR plus forward PHIs/copies inside `loop_blocks`.
    cur_inst_vals: HashSet<Value>,
    /// `cur_tri` VGPR written when `kind != 6` plus forward PHIs/copies inside `loop_blocks`.
    cur_tri_vals: HashSet<Value>,
    /// Triangle dword 12 (`tri_dw12`, loaded via `global_load_dword [tri+48]`), if separate from `dw0_vals`.
    tri_dw12_vals: HashSet<Value>,
    /// `cur_node` values (`cur_node` and forward copies/PHIs inside `loop_blocks`).
    cur_node_vals: HashSet<Value>,
}

/// Expands `root` forward through `v_mov_b32`, `s_mov_b32`, and PHIs inside `loop_blocks`
/// (stopping before `header` PHIs so we don't wrap around the back-edge).
/// When `plain_st` is `Some(st)`, only unguarded, modifier-free copies are followed.
/// When `inner_loop` is `Some((inner_header, inner_blocks))`, PHIs at `inner_header`
/// are only entered if they are purely invariant across `inner_blocks` (never via an
/// inner-loop backedge carrying committed state).
fn expand_forward_in_loop_opt(
    ir: &IrIndex<'_>,
    plain_st: Option<&crate::structure::Structured>,
    root: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
    inner_loop: Option<(usize, &HashSet<usize>)>,
) -> HashSet<Value> {
    let mut set = HashSet::from([root]);
    let mut work = vec![root];
    loop {
        while let Some(v) = work.pop() {
            if let Some(uses) = ir.inst_uses.get(&v) {
                for &u in uses {
                    if !loop_blocks.contains(&u.0) {
                        continue;
                    }
                    if plain_st.is_some_and(|st| st.guards[u.0][u.1].is_some()) {
                        continue;
                    }
                    let ui = ir.inst(u);
                    let is_mov = match (ui.name(), &ui.fields) {
                        ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                            plain_st.is_none_or(|_| is_plain_valu(val))
                                && read_op(ui, &val.src[0]) == Some(v)
                        }
                        ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                            read_op(ui, &src[0]) == Some(v)
                        }
                        _ => false,
                    };
                    if is_mov
                        && let Some(w) = primary_write(ui)
                        && set.insert(w)
                    {
                        work.push(w);
                    }
                }
            }
            if let Some(puses) = ir.phi_uses.get(&v) {
                for &(pb, pi) in puses {
                    if pb != header
                        && inner_loop.is_none_or(|(ih, _)| pb != ih)
                        && loop_blocks.contains(&pb)
                    {
                        let pv = ir.p.blocks[pb].phis[pi].value;
                        if set.insert(pv) {
                            work.push(pv);
                        }
                    }
                }
            }
        }
        let Some((ih, inner_blocks)) = inner_loop else {
            break;
        };
        if ih == header || !loop_blocks.contains(&ih) {
            break;
        }
        let iblk = &ir.p.blocks[ih];
        let mut added = false;
        for phi in &iblk.phis {
            if !iblk.preds.is_empty()
                && iblk.preds.len() == phi.args.len()
                && iblk.preds.iter().zip(&phi.args).all(|(&pred, &arg)| {
                    if inner_blocks.contains(&pred) {
                        arg == phi.value
                    } else {
                        set.contains(&arg)
                    }
                })
                && set.insert(phi.value)
            {
                work.push(phi.value);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    set
}

fn expand_forward_in_loop(
    ir: &IrIndex<'_>,
    root: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> HashSet<Value> {
    expand_forward_in_loop_opt(ir, None, root, header, loop_blocks, None)
}

fn expand_plain_forward_in_loop(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    root: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> HashSet<Value> {
    expand_forward_in_loop_opt(ir, Some(st), root, header, loop_blocks, None)
}

fn expand_plain_forward_in_nested_loop(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    root: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
    inner_header: usize,
    inner_blocks: &HashSet<usize>,
) -> HashSet<Value> {
    expand_forward_in_loop_opt(
        ir,
        Some(st),
        root,
        outer_header,
        outer_blocks,
        Some((inner_header, inner_blocks)),
    )
}

#[allow(clippy::too_many_arguments)]
fn find_leaf_fetch_info_bvh32(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    inner_bvh: Site,
    inner_v_node: Value,
    s_node_phi: Value,
    outer_header: usize,
    outer_blocks: &HashSet<usize>,
    inner_header: usize,
    inner_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // 1. Collect outer instance `s_load_dwordx4` dword 0 values in `outer_blocks \ inner_blocks`
    //    (skipping the transform-matrix loads at offsets 0x40/0x50/0x60!).
    let mut dw0_vals = HashSet::new();
    for &b in outer_blocks {
        if inner_blocks.contains(&b) {
            continue;
        }
        for inst in &ir.p.blocks[b].insts {
            if inst.name() == "s_load_dwordx4"
                && let Fields::Smem { data: Some(Operand::Scalar { code, .. }), soffset, offset, .. } = &inst.fields
                && *offset == 0
                && const_u32(soffset) == Some(0)
                && let Some(d0) = inst.write(Reg::S(*code))
            {
                dw0_vals.extend(expand_plain_forward_in_nested_loop(
                    ir,
                    st,
                    d0,
                    outer_header,
                    outer_blocks,
                    inner_header,
                    inner_blocks,
                ));
            }
        }
    }
    if dw0_vals.is_empty() {
        return Err("no outer s_load_dwordx4 instance fetch in bvh32 loop".to_owned());
    }

    // 2. Collect `cur_inst_vals` from scalar `s_node_phi` (never wrapping back across `inner_header`'s backedge)!
    let cur_inst_vals = expand_plain_forward_in_nested_loop(
        ir,
        st,
        s_node_phi,
        outer_header,
        outer_blocks,
        inner_header,
        inner_blocks,
    );

    // 3. Inside `inner_blocks` (dominated by `inner_bvh.0`), find the `global_load_dword`
    //    fetching `[tri_node + 48]` and its companion `v_mov_b32 v_cur_tri, inner_v_node`!
    let mut cur_tri_val = None;
    let mut tri_dw12_val = None;
    for &b in inner_blocks {
        if !ir.dominates(inner_bvh.0, b) {
            continue;
        }
        let blk = &ir.p.blocks[b];
        let mut blk_has_tri_load = false;
        for inst in &blk.insts {
            if inst.name() == "global_load_dword"
                && let Fields::Flat { addr: Some(addr_op), .. } = &inst.fields
                && let Some(alo) = read_op_word(inst, addr_op, 0)
            {
                let (_, off) = strip_const_byte_offset(ir, alo, 0);
                if off == 48 {
                    blk_has_tri_load = true;
                    tri_dw12_val = primary_write(inst);
                }
            }
        }
        if blk_has_tri_load {
            for inst in &blk.insts {
                if inst.name() == "v_mov_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() == 1
                    && read_op(inst, &v.src[0]) == Some(inner_v_node)
                {
                    cur_tri_val = primary_write(inst);
                    break;
                }
            }
            if cur_tri_val.is_some() {
                break;
            }
        }
    }
    let cur_tri_val = cur_tri_val.ok_or("cannot find inner bvh32 cur_tri copy beside [tri+48] load")?;
    let cur_tri_vals = expand_plain_forward_in_loop(ir, st, cur_tri_val, inner_header, inner_blocks);
    let tri_dw12_vals = tri_dw12_val
        .map(|v| expand_plain_forward_in_loop(ir, st, v, inner_header, inner_blocks))
        .unwrap_or_default();

    Ok(LeafFetchInfo {
        dw0_vals,
        cur_node_vals: cur_inst_vals.clone(),
        cur_inst_vals,
        cur_tri_vals,
        tri_dw12_vals,
    })
}

fn find_leaf_fetch_info(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    bvh_site: Site,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<LeafFetchInfo, String> {
    // Inside `loop_blocks`, dominated by `bvh_site.0`, find the single
    // `global_load_dwordx4` that loads 4 dwords at `node_addr | 48`.
    let mut found = None;
    for &b in loop_blocks {
        if !ir.dominates(bvh_site.0, b) {
            continue;
        }
        let block = &ir.p.blocks[b];
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "global_load_dwordx4" {
                if found.is_some() {
                    return Err("multiple global_load_dwordx4 inside BVH loop".to_owned());
                }
                found = Some((b, i));
            }
        }
    }
    let load_site = found.ok_or("no global_load_dwordx4 leaf/instance fetch in BVH loop")?;
    let load_inst = ir.inst(load_site);
    let Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } = load_inst.fields else {
        return Err("leaf global_load_dwordx4 has non-vector dst".to_owned());
    };
    let inst_dwords: [Value; 4] = [0, 1, 2, 3]
        .map(|k| load_inst.write(Reg::V(reg + k)).ok_or("missing dwordx4 dst"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|s| s.to_owned())?
        .try_into()
        .unwrap();

    // In the same block as `load_site`, find `v_cmp_eq_u32 is_inst, 6, v_kind`
    // and the two `v_cndmask_b32` writing `cur_inst` (when true) and `cur_tri` (when false)!
    let blk = &ir.p.blocks[load_site.0];
    let mut is_inst_mask = None;
    let mut cur_node_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_lshrrev_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && const_u32(&v.src[0]) == Some(3)
        {
            cur_node_val = read_op(inst, &v.src[1]);
        }
        if inst.name() == "v_cmp_eq_u32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && (const_u32(&v.src[0]) == Some(6) || const_u32(&v.src[1]) == Some(6))
        {
            is_inst_mask = primary_write(inst);
        }
    }
    let is_inst_mask = is_inst_mask.ok_or("cannot find v_cmp_eq_u32(..., 6, kind) in leaf fetch block")?;
    let cur_node_val = cur_node_val.ok_or("cannot find cur_node in leaf fetch block")?;

    let mut cur_inst_val = None;
    let mut cur_tri_val = None;
    for inst in &blk.insts {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && read_op(inst, &v.src[2]) == Some(is_inst_mask)
        {
            let s0 = read_op(inst, &v.src[0]);
            let s1 = read_op(inst, &v.src[1]);
            if s1 == Some(cur_node_val) {
                cur_inst_val = primary_write(inst);
            } else if s0 == Some(cur_node_val) {
                cur_tri_val = primary_write(inst);
            }
        }
    }
    let cur_inst_val = cur_inst_val.ok_or("cannot find cur_inst cndmask in leaf fetch block")?;
    let cur_tri_val = cur_tri_val.ok_or("cannot find cur_tri cndmask in leaf fetch block")?;
    let dw0_vals = expand_plain_forward_in_loop(ir, st, inst_dwords[0], header, loop_blocks);
    let cur_inst_vals = expand_plain_forward_in_loop(ir, st, cur_inst_val, header, loop_blocks);
    let cur_tri_vals = expand_plain_forward_in_loop(ir, st, cur_tri_val, header, loop_blocks);
    let mut cur_node_vals = expand_plain_forward_in_loop(
        ir,
        st,
        strip_plain_mov(ir, st, cur_node_val),
        header,
        loop_blocks,
    );
    cur_node_vals.insert(cur_node_val);

    Ok(LeafFetchInfo {
        tri_dw12_vals: dw0_vals.clone(),
        dw0_vals,
        cur_inst_vals,
        cur_tri_vals,
        cur_node_vals,
    })
}

// ---------------------------------------------------------------------------
// Step 6: Instance Block (`kind == 6`): Mask & Cull/Opacity Flags
// ---------------------------------------------------------------------------

struct InstanceBlockInfo {
    mask: InstanceMask,
    /// `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` / `CULL_FRONT` / `NONE`.
    cull_flags: u32,
    /// `RAY_FLAG_FORCE_OPAQUE` / `FORCE_NON_OPAQUE` / `NONE`.
    opacity_flags: u32,
    /// Optional dynamic `RAY_FLAG_*` register passed directly to `TraceRayInline`.
    dyn_ray_flags: Option<Value>,
    /// The `v_flags` value updated by `v_bfi_b32 ..., 60, ...` (or its final `v_bfi_b32 ..., 0xffffff80, ...`).
    flags_bfi_val: Value,
}

/// Recognizes a BVH64 `kind != 7` / `kind == 6` node-kind guard folded into an
/// `InstanceInclusionMask` test via `v_cndmask_b32(0, mask_val, cmp_kind)`.
#[allow(clippy::too_many_arguments)]
fn kind_guarded_mask_operand(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    cur_node_vals: &HashSet<Value>,
    use_site: Site,
    inst: &crate::ir::Inst,
    other: &Operand,
    bit_off: u32,
    avail_u32: u32,
    all_bits: u8,
    filter_blocks: &HashSet<usize>,
    loop_blocks: &HashSet<usize>,
) -> Option<InstanceMask> {
    let other_v = strip_plain_mov(ir, st, read_op(inst, other)?);
    let &cm_site = ir.def_inst.get(&other_v)?;
    if !filter_blocks.contains(&cm_site.0) {
        return None;
    }
    if st.guards[cm_site.0][cm_site.1].is_some()
        && st.guards[cm_site.0][cm_site.1] != st.guards[use_site.0][use_site.1]
    {
        return None;
    }
    let cm_inst = ir.inst(cm_site);
    if cm_inst.name() != "v_cndmask_b32" {
        return None;
    }
    let Fields::Valu(cv) = &cm_inst.fields else {
        return None;
    };
    if cv.src.len() < 3 || !is_plain_valu(cv) {
        return None;
    }
    let c0 = const_u32(&cv.src[0])
        .or_else(|| read_op(cm_inst, &cv.src[0]).and_then(|x| plain_const_val(ir, st, x)));
    let c1 = const_u32(&cv.src[1])
        .or_else(|| read_op(cm_inst, &cv.src[1]).and_then(|x| plain_const_val(ir, st, x)));
    let (active_op, active_const, active_when_true) = if c0 == Some(0) {
        (&cv.src[1], c1, true)
    } else if c1 == Some(0) {
        (&cv.src[0], c0, false)
    } else {
        return None;
    };

    // Soundness guard: `cond_val` must purely test the 3-bit BVH node kind of `cur_node`
    // (`kind != 7` or `kind == 6`) with no extra EXEC guards or SDWA/DPP modifiers.
    let cond_val = strip_plain_mov(ir, st, read_op(cm_inst, &cv.src[2])?);
    let &cmp_site = ir.def_inst.get(&cond_val)?;
    if !loop_blocks.contains(&cmp_site.0) {
        return None;
    }
    if st.guards[cmp_site.0][cmp_site.1].is_some()
        && st.guards[cmp_site.0][cmp_site.1] != st.guards[cm_site.0][cm_site.1]
    {
        return None;
    }
    let cmp_inst = ir.inst(cmp_site);
    let Fields::Valu(cmp_v) = &cmp_inst.fields else {
        return None;
    };
    if cmp_v.src.len() < 2 || !is_plain_valu(cmp_v) {
        return None;
    }
    let is_ne = matches!(cmp_inst.name(), "v_cmp_ne_u32" | "v_cmp_ne_i32");
    let is_eq = matches!(cmp_inst.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32");
    if !is_ne && !is_eq {
        return None;
    }
    let (cmp_const, kind_v) = if let Some(c) = const_u32(&cmp_v.src[0])
        .or_else(|| read_op(cmp_inst, &cmp_v.src[0]).and_then(|x| plain_const_val(ir, st, x)))
    {
        (c, read_op(cmp_inst, &cmp_v.src[1])?)
    } else {
        let c = const_u32(&cmp_v.src[1])
            .or_else(|| read_op(cmp_inst, &cmp_v.src[1]).and_then(|x| plain_const_val(ir, st, x)))?;
        (c, read_op(cmp_inst, &cmp_v.src[0])?)
    };
    let valid_pred = if active_when_true {
        (is_ne && cmp_const == 7) || (is_eq && cmp_const == 6)
    } else {
        (is_eq && cmp_const == 7) || (is_ne && cmp_const == 6)
    };
    if !valid_pred {
        return None;
    }
    let kind_v = strip_plain_mov(ir, st, kind_v);
    let &kind_site = ir.def_inst.get(&kind_v)?;
    if !loop_blocks.contains(&kind_site.0) || st.guards[kind_site.0][kind_site.1].is_some() {
        return None;
    }
    let kind_inst = ir.inst(kind_site);
    let node_src = match (kind_inst.name(), &kind_inst.fields) {
        ("v_and_b32", Fields::Valu(kv)) if kv.src.len() >= 2 && is_plain_valu(kv) => {
            if const_u32(&kv.src[0]) == Some(7) {
                read_op(kind_inst, &kv.src[1])
            } else if const_u32(&kv.src[1]) == Some(7) {
                read_op(kind_inst, &kv.src[0])
            } else {
                None
            }
        }
        ("s_and_b32", Fields::Sop { src, .. }) if src.len() >= 2 => {
            if const_u32(&src[0]) == Some(7) {
                read_op(kind_inst, &src[1])
            } else if const_u32(&src[1]) == Some(7) {
                read_op(kind_inst, &src[0])
            } else {
                None
            }
        }
        ("v_bfe_u32", Fields::Valu(kv))
            if kv.src.len() >= 3
                && is_plain_valu(kv)
                && const_u32(&kv.src[1]) == Some(0)
                && const_u32(&kv.src[2]) == Some(3) =>
        {
            read_op(kind_inst, &kv.src[0])
        }
        _ => None,
    }?;
    if !cur_node_vals.contains(&node_src)
        && !cur_node_vals.contains(&strip_plain_mov(ir, st, node_src))
    {
        return None;
    }

    if let Some(k) = active_const {
        let m = ((k << (bit_off - 24)) & avail_u32) as u8;
        if m == 0 {
            return None;
        }
        Some(InstanceMask::Const(m))
    } else if bit_off == 24
        && all_bits == 0xff
        && let Some(raw) = read_op(cm_inst, active_op)
        && !ir.def_block.get(&raw).is_some_and(|b| loop_blocks.contains(b))
    {
        Some(InstanceMask::Value(raw))
    } else {
        None
    }
}

/// Resolves an [`InstanceMask`] from the uses of a shifted or bit-extracted slice
/// of instance `dw0` (where bits `24..=31` hold the 8-bit DXR instance inclusion mask),
/// following `mov` copies and requiring every leaf use in `filter_blocks` to agree.
fn instance_mask_from_shifted_bits(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    cur_node_vals: &HashSet<Value>,
    root_write: Value,
    bit_off: u32,
    bit_width: u32,
    filter_blocks: &HashSet<usize>,
    loop_blocks: &HashSet<usize>,
) -> Option<InstanceMask> {
    if !(24..=31).contains(&bit_off) || bit_width == 0 {
        return None;
    }
    let clamped_width = bit_width.min(32 - bit_off);
    let avail_u32 = (((1u32 << clamped_width) - 1) << (bit_off - 24)) & 0xff;
    let all_bits = u8::try_from(avail_u32).ok().filter(|&m| m != 0)?;

    let root_guard = ir.def_inst.get(&root_write).and_then(|s| st.guards[s.0][s.1]);
    let mut copies = vec![root_write];
    let mut seen = HashSet::from([root_write]);
    let mut leaf_uses: Vec<(Site, Value)> = Vec::new();
    let mut idx = 0;
    while idx < copies.len() {
        let v = copies[idx];
        idx += 1;
        if let Some(puses) = ir.phi_uses.get(&v)
            && puses.iter().any(|&(pb, _)| loop_blocks.contains(&pb))
        {
            return None;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    return None;
                }
                if !filter_blocks.contains(&u.0) {
                    return None;
                }
                let ui = ir.inst(u);
                if ui
                    .reads
                    .iter()
                    .all(|&(r, rv)| rv != v || !is_explicit_read(ui, r))
                {
                    continue;
                }
                let is_plain_mov = match (ui.name(), &ui.fields) {
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => true,
                    ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => {
                        is_plain_valu(val) && st.guards[u.0][u.1] == root_guard
                    }
                    _ => false,
                };
                if is_plain_mov && let Some(w) = primary_write(ui) {
                    if seen.insert(w) {
                        copies.push(w);
                    }
                } else {
                    leaf_uses.push((u, v));
                }
            }
        }
    }
    if leaf_uses.is_empty() {
        return None;
    }

    let mut detected: Option<InstanceMask> = None;
    for (u, v_used) in leaf_uses {
        let ui = ir.inst(u);
        let candidate = match (ui.name(), &ui.fields) {
            ("s_and_b32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                let other = if read_op(ui, &src[0]) == Some(v_used) {
                    &src[1]
                } else if read_op(ui, &src[1]) == Some(v_used) {
                    &src[0]
                } else {
                    return None;
                };
                if let Some(k) = const_u32(other)
                    .or_else(|| read_op(ui, other).and_then(|x| plain_const_val(ir, st, x)))
                {
                    let m = ((k << (bit_off - 24)) & avail_u32) as u8;
                    if m == 0 {
                        return None;
                    }
                    InstanceMask::Const(m)
                } else if bit_off == 24
                    && all_bits == 0xff
                    && let Some(raw) = read_op(ui, other)
                    && !ir.def_block.get(&raw).is_some_and(|b| loop_blocks.contains(b))
                {
                    InstanceMask::Value(raw)
                } else {
                    kind_guarded_mask_operand(
                        ir,
                        st,
                        cur_node_vals,
                        u,
                        ui,
                        other,
                        bit_off,
                        avail_u32,
                        all_bits,
                        filter_blocks,
                        loop_blocks,
                    )?
                }
            }
            ("v_and_b32", Fields::Valu(v)) if v.src.len() >= 2 && is_plain_valu(v) => {
                let other = if read_op(ui, &v.src[0]) == Some(v_used) {
                    &v.src[1]
                } else if read_op(ui, &v.src[1]) == Some(v_used) {
                    &v.src[0]
                } else {
                    return None;
                };
                if let Some(k) = const_u32(other)
                    .or_else(|| read_op(ui, other).and_then(|x| plain_const_val(ir, st, x)))
                {
                    let m = ((k << (bit_off - 24)) & avail_u32) as u8;
                    if m == 0 {
                        return None;
                    }
                    InstanceMask::Const(m)
                } else if bit_off == 24
                    && all_bits == 0xff
                    && let Some(raw) = read_op(ui, other)
                    && !ir.def_block.get(&raw).is_some_and(|b| loop_blocks.contains(b))
                {
                    InstanceMask::Value(raw)
                } else {
                    kind_guarded_mask_operand(
                        ir,
                        st,
                        cur_node_vals,
                        u,
                        ui,
                        other,
                        bit_off,
                        avail_u32,
                        all_bits,
                        filter_blocks,
                        loop_blocks,
                    )?
                }
            }
            (
                "s_cmp_eq_u32" | "s_cmp_ne_u32" | "s_cmp_eq_i32" | "s_cmp_ne_i32",
                Fields::Sop { src, .. },
            ) if src.len() >= 2 => {
                let other = if read_op(ui, &src[0]) == Some(v_used) {
                    &src[1]
                } else if read_op(ui, &src[1]) == Some(v_used) {
                    &src[0]
                } else {
                    return None;
                };
                let c = const_u32(other)?;
                if c == 0 || (clamped_width == 1 && c == 1) {
                    InstanceMask::Const(all_bits)
                } else {
                    return None;
                }
            }
            (
                "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32"
                | "v_cmp_eq_i32" | "v_cmp_ne_i32" | "v_cmpx_eq_i32" | "v_cmpx_ne_i32",
                Fields::Valu(v),
            ) if v.src.len() >= 2 => {
                let other = if read_op(ui, &v.src[0]) == Some(v_used) {
                    &v.src[1]
                } else if read_op(ui, &v.src[1]) == Some(v_used) {
                    &v.src[0]
                } else {
                    return None;
                };
                let c = const_u32(other)?;
                if c == 0 || (clamped_width == 1 && c == 1) {
                    InstanceMask::Const(all_bits)
                } else {
                    return None;
                }
            }
            ("s_bitcmp0_b32" | "s_bitcmp1_b32", Fields::Sop { src, .. })
                if src.len() >= 2 && read_op(ui, &src[0]) == Some(v_used) =>
            {
                let bit = const_u32(&src[1])?;
                if bit >= clamped_width || bit_off + bit > 31 {
                    return None;
                }
                InstanceMask::Const(1u8 << (bit_off - 24 + bit))
            }
            _ => return None,
        };
        match detected {
            None => detected = Some(candidate),
            Some(prev) if prev == candidate => {}
            Some(_) => return None,
        }
    }
    detected
}

fn find_instance_block_info(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    leaf: &LeafFetchInfo,
    loop_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    // 6a. Extract instance mask from uses of `leaf.inst_dwords[0]` (offset 48:
    //     bits[23:0]=InstanceID, bits[31:24]=InstanceMask) inside `loop_blocks`.
    //     NOTE: in the triangle block `inst_dwords[0]` is ALSO used as tri_dw12
    //     (`v_lshrrev_b32 ..., 7, inst_dw0` and `v_and_or_b32 ..., inst_dw0, 1, ...`),
    //     so filter specifically for mask tests on bits 24..31!
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else { continue };
        for &u in uses {
            if !loop_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            match inst.name() {
                "v_lshrrev_b32" if v.src.len() >= 2 => {
                    if let Some(shift) = const_u32(&v.src[0])
                        && (24..=31).contains(&shift)
                        && read_op(inst, &v.src[1]) == Some(dw0)
                        && let Some(w) = primary_write(inst)
                        && let Some(resolved) = instance_mask_from_shifted_bits(
                            ir,
                            st,
                            &leaf.cur_node_vals,
                            w,
                            shift,
                            32 - shift,
                            loop_blocks,
                            loop_blocks,
                        )
                    {
                        mask = Some(resolved);
                        break 'mask_search;
                    }
                }
                "v_bfe_u32" if v.src.len() >= 3 => {
                    if read_op(inst, &v.src[0]) == Some(dw0)
                        && let Some(off_raw) = const_u32(&v.src[1])
                        && let Some(width_raw) = const_u32(&v.src[2])
                    {
                        let off = off_raw & 0x1f;
                        let width = width_raw & 0x1f;
                        if (24..=31).contains(&off)
                            && width > 0
                            && let Some(w) = primary_write(inst)
                            && let Some(resolved) = instance_mask_from_shifted_bits(
                                ir,
                                st,
                                &leaf.cur_node_vals,
                                w,
                                off,
                                width,
                                loop_blocks,
                                loop_blocks,
                            )
                        {
                            mask = Some(resolved);
                            break 'mask_search;
                        }
                    }
                }
                "v_and_b32" if v.src.len() >= 2 => {
                    let other = if read_op(inst, &v.src[0]) == Some(dw0) {
                        &v.src[1]
                    } else if read_op(inst, &v.src[1]) == Some(dw0) {
                        &v.src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| plain_const_val(ir, st, x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        // Dynamic mask: check if `sv = raw_mask << 24`!
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            let shifted = match (shl_inst.name(), &shl_inst.fields) {
                                ("s_lshl_b32", Fields::Sop { src, .. })
                                    if src.len() >= 2 && const_u32(&src[1]) == Some(24) =>
                                {
                                    read_op(shl_inst, &src[0])
                                }
                                ("v_lshlrev_b32", Fields::Valu(sv2))
                                    if sv2.src.len() >= 2 && const_u32(&sv2.src[0]) == Some(24) =>
                                {
                                    read_op(shl_inst, &sv2.src[1])
                                }
                                _ => None,
                            };
                            if let Some(raw) = shifted
                                && !ir.def_block.get(&raw).is_some_and(|b| loop_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir.def_block.get(&sv).is_some_and(|b| loop_blocks.contains(b)) {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                "v_cmp_lt_u32" if v.src.len() >= 2 => {
                    // `K < dw0` where `K + 1 == 1 << N` (24 <= N <= 31), e.g. `0x00ffffff` -> 0xFF, `0x3fffffff` -> 0xC0!
                    if let Some(k) = const_u32(&v.src[0])
                        && read_op(inst, &v.src[1]) == Some(dw0)
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine instance mask in kind==6 block")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, loop_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Template B (`bvh32`) scalar instance mask extraction (in `outer_blocks \ inner_blocks`)
/// plus shared `v_bfi_b32(..., 60, ...)` cull & opacity extraction.
fn find_instance_block_info_bvh32(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    leaf: &LeafFetchInfo,
    outer_blocks: &HashSet<usize>,
    inner_blocks: &HashSet<usize>,
) -> Result<InstanceBlockInfo, String> {
    let outer_only: HashSet<usize> = outer_blocks
        .iter()
        .copied()
        .filter(|b| !inner_blocks.contains(b))
        .collect();
    let mut mask = None;
    'mask_search: for &dw0 in &leaf.dw0_vals {
        let Some(uses) = ir.inst_uses.get(&dw0) else { continue };
        for &u in uses {
            if !outer_blocks.contains(&u.0) || inner_blocks.contains(&u.0) {
                continue;
            }
            let inst = ir.inst(u);
            let Fields::Sop { src, .. } = &inst.fields else {
                continue;
            };
            match inst.name() {
                "s_and_b32" if src.len() >= 2 => {
                    let other = if read_op(inst, &src[0]) == Some(dw0) {
                        &src[1]
                    } else if read_op(inst, &src[1]) == Some(dw0) {
                        &src[0]
                    } else {
                        continue;
                    };
                    let imm_opt = const_u32(other)
                        .or_else(|| read_op(inst, other).and_then(|x| plain_const_val(ir, st, x)));
                    if let Some(imm) = imm_opt {
                        if imm != 0 && (imm & 0x00ff_ffff) == 0 {
                            mask = Some(InstanceMask::Const((imm >> 24) as u8));
                            break 'mask_search;
                        }
                    } else if let Some(sv) = read_op(inst, other) {
                        if let Some(&shl_site) = ir.def_inst.get(&sv) {
                            let shl_inst = ir.inst(shl_site);
                            if shl_inst.name() == "s_lshl_b32"
                                && let Fields::Sop { src: ss, .. } = &shl_inst.fields
                                && ss.len() >= 2
                                && const_u32(&ss[1]) == Some(24)
                                && let Some(raw) = read_op(shl_inst, &ss[0])
                                && !ir.def_block.get(&raw).is_some_and(|b| outer_blocks.contains(b))
                            {
                                mask = Some(InstanceMask::Value(raw));
                                break 'mask_search;
                            }
                        }
                        if !ir.def_block.get(&sv).is_some_and(|b| outer_blocks.contains(b)) {
                            mask = Some(InstanceMask::ValueShr24(sv));
                            break 'mask_search;
                        }
                    }
                }
                // `s_cmp_lt_i32 dw0, 0` / `s_cmp_ge_i32 dw0, 0` / `s_cmp_gt_i32 0, dw0` -> bit 31 (`0x80`)!
                "s_cmp_lt_i32" | "s_cmp_ge_i32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]) == Some(0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                "s_cmp_gt_i32" | "s_cmp_le_i32"
                    if src.len() >= 2
                        && const_u32(&src[0]) == Some(0)
                        && read_op(inst, &src[1]) == Some(dw0) =>
                {
                    mask = Some(InstanceMask::Const(0x80));
                    break 'mask_search;
                }
                // `s_lshr_b32 dst, dw0, shift` where `shift in 24..=31`: inspect all downstream uses
                // rather than truncating multi-bit masks or dynamic masks to a single bit.
                "s_lshr_b32"
                    if src.len() >= 2
                        && read_op(inst, &src[0]) == Some(dw0)
                        && const_u32(&src[1]).is_some_and(|s| (24..=31).contains(&s)) =>
                {
                    let shift = const_u32(&src[1]).unwrap();
                    if let Some(w) = primary_write(inst)
                        && let Some(resolved) = instance_mask_from_shifted_bits(
                            ir,
                            st,
                            &leaf.cur_node_vals,
                            w,
                            shift,
                            32 - shift,
                            &outer_only,
                            outer_blocks,
                        )
                    {
                        mask = Some(resolved);
                        break 'mask_search;
                    }
                }
                "s_bfe_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(imm) = const_u32(&src[1]) {
                        let off = imm & 0x1f;
                        let width = (imm >> 16) & 0x7f;
                        if (24..=31).contains(&off)
                            && width > 0
                            && let Some(w) = primary_write(inst)
                            && let Some(resolved) = instance_mask_from_shifted_bits(
                                ir,
                                st,
                                &leaf.cur_node_vals,
                                w,
                                off,
                                width,
                                &outer_only,
                                outer_blocks,
                            )
                        {
                            mask = Some(resolved);
                            break 'mask_search;
                        }
                    }
                }
                "s_bitcmp1_b32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    if let Some(bit) = const_u32(&src[1])
                        && (24..=31).contains(&bit)
                    {
                        mask = Some(InstanceMask::Const(1u8 << (bit - 24)));
                        break 'mask_search;
                    }
                }
                "s_cmp_lt_u32" if src.len() >= 2 && read_op(inst, &src[1]) == Some(dw0) => {
                    let k_opt = const_u32(&src[0])
                        .or_else(|| read_op(inst, &src[0]).and_then(|x| plain_const_val(ir, st, x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                "s_cmp_gt_u32" if src.len() >= 2 && read_op(inst, &src[0]) == Some(dw0) => {
                    let k_opt = const_u32(&src[1])
                        .or_else(|| read_op(inst, &src[1]).and_then(|x| plain_const_val(ir, st, x)));
                    if let Some(k) = k_opt
                        && k >= 0x00ff_ffff
                        && k.wrapping_add(1).is_power_of_two()
                    {
                        let m = ((!k) >> 24) as u8;
                        if m != 0 {
                            mask = Some(InstanceMask::Const(m));
                            break 'mask_search;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mask = mask.ok_or("cannot determine scalar instance mask in bvh32 outer loop")?;
    let (cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val) =
        extract_cull_opacity_from_bfi60(ir, outer_blocks)?;

    Ok(InstanceBlockInfo {
        mask,
        cull_flags,
        opacity_flags,
        dyn_ray_flags,
        flags_bfi_val,
    })
}

/// Shared Step 6b: extracts cull & opacity flags (plus optional dynamic `RayFlags`)
/// from `v_bfi_b32 ..., 60, ...`.
fn extract_cull_opacity_from_bfi60(
    ir: &IrIndex<'_>,
    loop_blocks: &HashSet<usize>,
) -> Result<(u32, u32, Option<Value>, Value), String> {
    let mut bfi_site = None;
    for &b in loop_blocks {
        for (i, inst) in ir.p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "v_bfi_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 3
                && const_u32(&v.src[0]) == Some(60)
            {
                bfi_site = Some((b, i));
                break;
            }
        }
    }
    let bfi_site = bfi_site.ok_or("cannot find v_bfi_b32(..., 60, ...) in instance block")?;
    let bfi_inst = ir.inst(bfi_site);
    let Fields::Valu(bfi_v) = &bfi_inst.fields else {
        unreachable!()
    };
    let flags_bfi_val = primary_write(bfi_inst).ok_or("missing bfi dst")?;
    let shl2_val = read_op(bfi_inst, &bfi_v.src[1]).ok_or("missing bfi src1")?;
    let shl2_site = *ir.def_inst.get(&shl2_val).ok_or("no def for bfi src1")?;
    let shl2_inst = ir.inst(shl2_site);
    if shl2_inst.name() != "v_lshlrev_b32" {
        return Err(format!("expected v_lshlrev_b32 feeding bfi 60, got {}", shl2_inst.name()));
    }
    let Fields::Valu(shl2_v) = &shl2_inst.fields else {
        unreachable!()
    };
    let packed_val = read_op(shl2_inst, &shl2_v.src[1]).ok_or("missing shl2 src1")?;
    let packed_site = *ir.def_inst.get(&packed_val).ok_or("no def for packed flags")?;
    let packed_inst = ir.inst(packed_site);

    // `packed_inst` is `v_and_or_b32 dst, cull_val, 3, opacity_op`
    // OR `v_or_b32 dst, opacity_op, v_and_b32(3, cull_val)`.
    let (cull_val, opacity_op) = match (packed_inst.name(), &packed_inst.fields) {
        ("v_and_or_b32", Fields::Valu(v)) if v.src.len() >= 3 && const_u32(&v.src[1]) == Some(3) => {
            (read_op(packed_inst, &v.src[0]).ok_or("missing and_or src0")?, v.src[2])
        }
        ("v_or_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
            // Find which arm is `v_and_b32(..., 3, cull_val)`.
            let mut found = None;
            for (a, b) in [(0, 1), (1, 0)] {
                if let Some(av) = read_op(packed_inst, &v.src[a])
                    && let Some(&and_site) = ir.def_inst.get(&av)
                    && ir.inst(and_site).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(and_site).fields
                    && av2.src.len() >= 2
                {
                    if const_u32(&av2.src[0]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[1])
                    {
                        found = Some((cv, v.src[b]));
                    } else if const_u32(&av2.src[1]) == Some(3)
                        && let Some(cv) = read_op(ir.inst(and_site), &av2.src[0])
                    {
                        found = Some((cv, v.src[b]));
                    }
                }
            }
            found.ok_or("cannot parse v_or_b32 opacity/cull pattern")?
        }
        _ => return Err(format!("unexpected packed flags op: {}", packed_inst.name())),
    };

    let mut dyn_ray_flags = None;
    let opacity_flags = if let Some(c) = const_u32(&opacity_op) {
        match c {
            0 => ray_flag::NONE,
            4 => ray_flag::FORCE_OPAQUE,
            8 => ray_flag::FORCE_NON_OPAQUE,
            other => return Err(format!("unknown constant opacity bits {other}")),
        }
    } else {
        // Check if `opacity_op` comes from `v_cndmask_b32(inst_op, v_and_b32(12, v_lshlrev_b32(2, dyn_flags)), _)`
        // (dynamic `RayFlags` passed to `TraceRayInline`, e.g. `CS_RTShadowTrace32HQ`!).
        if let Some(ov) = read_op(packed_inst, &opacity_op)
            && let Some(&cm_site) = ir.def_inst.get(&ov)
            && ir.inst(cm_site).name() == "v_cndmask_b32"
            && let Fields::Valu(cm_v) = &ir.inst(cm_site).fields
            && cm_v.src.len() >= 2
        {
            for op in [&cm_v.src[0], &cm_v.src[1]] {
                if let Some(av) = read_op(ir.inst(cm_site), op)
                    && let Some(&asite) = ir.def_inst.get(&av)
                    && ir.inst(asite).name() == "v_and_b32"
                    && let Fields::Valu(av2) = &ir.inst(asite).fields
                    && av2.src.len() >= 2
                {
                    let inner = if const_u32(&av2.src[0]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[1])
                    } else if const_u32(&av2.src[1]) == Some(12) {
                        read_op(ir.inst(asite), &av2.src[0])
                    } else {
                        None
                    };
                    if let Some(shv) = inner
                        && let Some(&ssite) = ir.def_inst.get(&shv)
                        && ir.inst(ssite).name() == "v_lshlrev_b32"
                        && let Fields::Valu(sv2) = &ir.inst(ssite).fields
                        && sv2.src.len() >= 2
                        && const_u32(&sv2.src[0]) == Some(2)
                        && let Some(df) = read_op(ir.inst(ssite), &sv2.src[1])
                        && !ir.def_block.get(&df).is_some_and(|b| loop_blocks.contains(b))
                    {
                        dyn_ray_flags = Some(df);
                    }
                }
            }
        }
        // Register from `v_and_b32`/`s_and_b32 ..., 12, byte3(inst_dw1)` -> respect instance/geom flags!
        ray_flag::NONE
    };

    // `cull_val` comes from `v_mul_i32_i24 dst, K, inst_cull` (or dynamic cull when `dyn_ray_flags` is set).
    let cull_site = *ir.def_inst.get(&cull_val).ok_or("no def for cull_val")?;
    let cull_inst = ir.inst(cull_site);
    if cull_inst.name() != "v_mul_i32_i24" {
        return Err(format!("expected v_mul_i32_i24 for cull, got {}", cull_inst.name()));
    }
    let Fields::Valu(cv) = &cull_inst.fields else {
        unreachable!()
    };
    let cull_flags = if let Some(k) = const_u32(&cv.src[0]).or_else(|| const_u32(&cv.src[1])) {
        match k as i32 {
            0 => ray_flag::NONE,
            1 => ray_flag::CULL_BACK_FACING_TRIANGLES,
            -1 => ray_flag::CULL_FRONT_FACING_TRIANGLES,
            other => return Err(format!("unexpected cull multiplier {other}")),
        }
    } else if dyn_ray_flags.is_some() {
        // Dynamic cull bits are already carried in `dyn_ray_flags` passed to `TraceRayInline`!
        ray_flag::NONE
    } else {
        // Check for dynamic cull dir `v_max_i32(-1, v_bfe_i32(dyn_flags, 4, 2))`
        // (e.g. `CS_RTDistantLODLightShadow`)!
        let mut dyn_cull_flags = None;
        for op in [&cv.src[0], &cv.src[1]] {
            if let Some(mv) = read_op(cull_inst, op)
                && let Some(&msite) = ir.def_inst.get(&mv)
                && ir.inst(msite).name() == "v_max_i32"
                && let Fields::Valu(mv2) = &ir.inst(msite).fields
                && mv2.src.len() >= 2
            {
                let inner = if const_u32(&mv2.src[0]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[1])
                } else if const_u32(&mv2.src[1]) == Some(u32::MAX) {
                    read_op(ir.inst(msite), &mv2.src[0])
                } else {
                    None
                };
                if let Some(bv) = inner
                    && let Some(&bsite) = ir.def_inst.get(&bv)
                    && ir.inst(bsite).name() == "v_bfe_i32"
                    && let Fields::Valu(bv2) = &ir.inst(bsite).fields
                    && bv2.src.len() >= 3
                    && const_u32(&bv2.src[1]) == Some(4)
                    && const_u32(&bv2.src[2]) == Some(2)
                    && let Some(df) = read_op(ir.inst(bsite), &bv2.src[0])
                    && !ir.def_block.get(&df).is_some_and(|b| loop_blocks.contains(b))
                {
                    dyn_cull_flags = Some(df);
                }
            }
        }
        if let Some(df) = dyn_cull_flags {
            dyn_ray_flags = Some(df);
            ray_flag::NONE
        } else {
            return Err("dynamic cull multiplier not yet supported".to_owned());
        }
    };

    Ok((cull_flags, opacity_flags, dyn_ray_flags, flags_bfi_val))
}

// ---------------------------------------------------------------------------
// Step 7: Triangle Hit Block & Optional Non-Opaque Candidate Callback
// ---------------------------------------------------------------------------

struct TriHitInfo {
    tmin: TMin,
    accept_first_hit: bool,
    cull_non_opaque: bool,
    cull_opaque: bool,
    hit_tri_phi: Option<Value>,
    hit_inst_phi: Option<Value>,
    hit_u_phi: Option<Value>,
    hit_v_phi: Option<Value>,
    hit_ff_phi: Option<Value>,
    callback: Option<Callback>,
    /// `v_flags` header PHI (if any).
    flags_phi: Option<Value>,
    /// Blocks in `loop_blocks` where committed hit values or user callback state
    /// can be written (`tri_block`, `search_blk`, `tri_merge_block`, `cb_blocks`).
    /// Any live-out defined strictly outside these blocks is provably BVH-internal
    /// traversal scratch (e.g. wave stack / box sort temporaries reused as
    /// uninitialized register slots by a post-loop array).
    hit_and_cb_blocks: HashSet<usize>,
}

/// Checks whether a satisfiable BDD `cond` forces `target` to a constant boolean value:
/// returns `Some(true)` iff `cond` is satisfiable and `cond => target`, `Some(false)` iff
/// `cond` is satisfiable and `cond => !target`, and `None` otherwise.
fn atom_forced_by(bools: &crate::structure::Bools, cond: Bool, target: Atom) -> Option<bool> {
    fn can_sat(
        bools: &crate::structure::Bools,
        b: Bool,
        target: Atom,
        target_val: bool,
        memo: &mut HashMap<Bool, bool>,
    ) -> bool {
        if b == Bool::FALSE {
            return false;
        }
        if b == Bool::TRUE {
            return true;
        }
        if let Some(&res) = memo.get(&b) {
            return res;
        }
        let res = match bools.node(b) {
            None => b == Bool::TRUE,
            Some((atom, lo, hi)) if atom == target => {
                let next = if target_val { hi } else { lo };
                can_sat(bools, next, target, target_val, memo)
            }
            Some((_, lo, hi)) => {
                can_sat(bools, lo, target, target_val, memo)
                    || can_sat(bools, hi, target, target_val, memo)
            }
        };
        memo.insert(b, res);
        res
    }
    let sat_t = can_sat(bools, cond, target, true, &mut HashMap::new());
    let sat_f = can_sat(bools, cond, target, false, &mut HashMap::new());
    match (sat_t, sat_f) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

/// Returns true iff `inst` reads its VGPR operands strictly lane-locally (never observing
/// inactive lanes via DPP, cross-lane VALU/M0-indexed ops, DS permute/swizzle, or
/// implicit-derivative image sampling/LOD).
fn is_lane_local_read_inst(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(val) => {
            if val.dpp.is_some() {
                return false;
            }
            if matches!(
                name,
                "v_readlane_b32" | "v_readfirstlane_b32" | "v_writelane_b32"
            ) || name.starts_with("v_permlane")
                || name.starts_with("v_movrel")
                || name.starts_with("v_swaprel")
            {
                return false;
            }
            true
        }
        Fields::Ds { .. } => false,
        Fields::Image { .. } => {
            if name == "image_get_lod" {
                return false;
            }
            if name.starts_with("image_sample") {
                return matches!(
                    name,
                    "image_sample_lz"
                        | "image_sample_l"
                        | "image_sample_lz_o"
                        | "image_sample_l_o"
                        | "image_sample_c_lz"
                        | "image_sample_c_l"
                        | "image_sample_c_lz_o"
                        | "image_sample_c_l_o"
                        | "image_sample_d"
                        | "image_sample_d_cl"
                        | "image_sample_d_o"
                        | "image_sample_d_cl_o"
                        | "image_sample_c_d"
                        | "image_sample_c_d_cl"
                        | "image_sample_c_d_o"
                        | "image_sample_c_d_cl_o"
                );
            }
            if name.starts_with("image_gather4") && name.contains("_b") {
                return false;
            }
            true
        }
        _ => true,
    }
}

fn exec_mask_of_inst(
    p: &Program,
    st: &crate::structure::Structured,
    inst: &Inst,
) -> Option<Bool> {
    let lo = inst.read(Reg::S(crate::ir::EXEC))?;
    let hi = if p.wave64 {
        Some(inst.read(Reg::S(crate::ir::EXEC + 1))?)
    } else {
        None
    };
    st.mask_bits(lo, hi)
}

fn cb_exec_within_entry_mask(
    p: &Program,
    st: &crate::structure::Structured,
    ce: Bool,
    inst: &Inst,
) -> bool {
    exec_mask_of_inst(p, st, inst).is_some_and(|se| !st.bools.meet(&[(se, true), (ce, false)]))
}

fn read_old_dst_val(inst: &Inst, w: Value) -> Option<Value> {
    inst.writes
        .iter()
        .find(|&&(_, wv)| wv == w)
        .and_then(|&(r, _)| inst.read(r))
}

#[allow(clippy::too_many_arguments)]
fn read_old_dst_inactive_val(
    p: &Program,
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    cb_site_set: &HashSet<Site>,
    ce: Bool,
    site: Site,
    inst: &Inst,
    w: Value,
) -> Option<Value> {
    let mut ov = read_old_dst_val(inst, w)?;
    let Some(cur_g) = st.guards[site.0][site.1] else {
        return Some(ov);
    };
    let mut seen = HashSet::from([w]);
    for _ in 0..16 {
        if !seen.insert(ov) {
            break;
        }
        let Some(&ps) = ir.def_inst.get(&ov) else {
            break;
        };
        if !cb_site_set.contains(&ps) || st.reach[ps.0] != st.reach[site.0] {
            break;
        }
        let Some(pg) = st.guards[ps.0][ps.1] else {
            break;
        };
        let pi = ir.inst(ps);
        // `v_writelane_b32` writes its target lane ignoring EXEC.
        // Otherwise, if `pg => cur_g`, every lane inactive at `site` (`!cur_g`) was also
        // inactive at `ps`, so `ps` left the VGPR untouched for inactive/opaque lanes.
        if pi.name() == "v_writelane_b32"
            || !cb_exec_within_entry_mask(p, st, ce, pi)
            || st.bools.meet(&[(pg, true), (cur_g, false)])
        {
            break;
        }
        let Some(prev_ov) = read_old_dst_val(pi, ov) else {
            break;
        };
        ov = prev_ov;
    }
    Some(ov)
}

/// Traces all pre-callback values preserved on `!ce` (opaque/inactive) lanes when
/// `start` flows out of a callback site or callback block. Returns `None` if `!ce`
/// lanes can reach an unguarded callback write, `v_writelane_b32`, or an EXEC mask
/// exceeding `ce`.
#[allow(clippy::too_many_arguments)]
fn collect_opaque_preserved_vals(
    p: &Program,
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    cb_site_set: &HashSet<Site>,
    cb_block_set: &HashSet<usize>,
    is_blocks_cb: bool,
    ce: Bool,
    start: Value,
) -> Option<Vec<Value>> {
    let mut visited = HashSet::new();
    let mut work = vec![start];
    let mut out = Vec::new();
    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        if visited.len() > 128 {
            return None;
        }
        if is_blocks_cb
            && let Some(&(pb, pi)) = ir.def_phi.get(&v)
            && cb_block_set.contains(&pb)
        {
            for (&pr, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                if ir.rpo[pr] == usize::MAX {
                    continue;
                }
                if !st.bools.meet(&[(st.reach[pr], true), (ce, false)]) {
                    continue;
                }
                if cb_block_set.contains(&pr) {
                    work.push(arg);
                } else {
                    out.push(arg);
                }
            }
            continue;
        }
        if let Some(&ds) = ir.def_inst.get(&v)
            && cb_site_set.contains(&ds)
        {
            let di = ir.inst(ds);
            if di.name() == "v_writelane_b32" || !cb_exec_within_entry_mask(p, st, ce, di) {
                return None;
            }
            if !st.bools.meet(&[(st.reach[ds.0], true), (ce, false)]) {
                continue;
            }
            if st.guards[ds.0][ds.1].is_some() {
                let ov = read_old_dst_inactive_val(p, ir, st, cb_site_set, ce, ds, di, v)?;
                work.push(ov);
            } else {
                return None;
            }
            continue;
        }
        out.push(v);
    }
    Some(out)
}

fn compute_post_merge_reachable(
    p: &Program,
    ir: &IrIndex<'_>,
    header: usize,
    tri_merge_block: usize,
    loop_blocks: &HashSet<usize>,
) -> HashSet<usize> {
    let mut post_merge_reachable: HashSet<usize> = HashSet::new();
    let mut pm_work = vec![tri_merge_block];
    while let Some(b) = pm_work.pop() {
        if !loop_blocks.contains(&b) || b == header || !post_merge_reachable.insert(b) {
            continue;
        }
        match p.blocks[b].exit {
            crate::ir::Exit::Jump(s) => {
                if s != header
                    && !ir.dominates(s, tri_merge_block)
                    && loop_blocks.contains(&s)
                    && ir.rpo[s] != usize::MAX
                {
                    pm_work.push(s);
                }
            }
            crate::ir::Exit::Branch { taken, not_taken } => {
                for s in [taken, not_taken] {
                    if s != header
                        && !ir.dominates(s, tri_merge_block)
                        && loop_blocks.contains(&s)
                        && ir.rpo[s] != usize::MAX
                    {
                        pm_work.push(s);
                    }
                }
            }
            _ => {}
        }
    }
    post_merge_reachable
}

fn edge_cond_of(
    st: &crate::structure::Structured,
    pr: usize,
    succ: usize,
) -> Option<(Bool, bool)> {
    match st.exits[pr] {
        LaneExit::Branch {
            when,
            taken,
            not_taken,
        } if taken != not_taken => {
            if succ == taken {
                Some((when, true))
            } else if succ == not_taken {
                Some((when, false))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Path-sensitive backward reachability inside a callback region: returns `true` if
/// `start` can compute on any synthetic/sentinel callback value (`synthetic`) along a
/// feasible per-lane path (pruning provably infeasible `if/else` cross-edges via
/// `st.bools.meet_seen`), stopping at `Fields::Flat` loads (validated by `attr_loads`),
/// lane masks, and hardware-backed candidate/committed attributes (`real_attrs`).
#[allow(clippy::too_many_arguments)]
fn cb_val_routes_synthetic(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    cb_sites: &HashSet<Site>,
    cb_blocks: &HashSet<usize>,
    is_blocks_cb: bool,
    tri_merge_block: usize,
    ce: Bool,
    start: Value,
    start_block: Option<usize>,
    synthetic: &HashSet<Value>,
    real_attrs: &HashSet<Value>,
) -> bool {
    let mut meets = crate::structure::Meets::default();
    let mut init_conds: Vec<(Bool, bool)> = Vec::new();
    if let Some(sb) = start_block {
        init_conds.push((st.reach[sb], true));
        if cb_blocks.contains(&sb) {
            init_conds.push((ce, true));
        }
    }
    let mut visited: HashSet<(Value, Vec<(Bool, bool)>)> = HashSet::new();
    let mut work: Vec<(Value, Vec<(Bool, bool)>)> = vec![(start, init_conds)];
    let mut steps = 0usize;
    while let Some((v, conds)) = work.pop() {
        if !visited.insert((v, conds.clone())) {
            continue;
        }
        steps += 1;
        if steps > 512 {
            return true;
        }
        if st.masks.contains_key(&v) || st.highs.contains_key(&v) || real_attrs.contains(&v) {
            continue;
        }
        let vs = strip_plain_mov(ir, st, v);
        if synthetic.contains(&v) || synthetic.contains(&vs) {
            return true;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if cb_blocks.contains(&pb) || (is_blocks_cb && pb == tri_merge_block) {
                for (&pr, &arg) in ir.p.blocks[pb]
                    .preds
                    .iter()
                    .zip(&ir.p.blocks[pb].phis[pi].args)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    if is_blocks_cb && pb == tri_merge_block && !cb_blocks.contains(&pr) {
                        continue;
                    }
                    let mut next_conds = if ir.rpo[pr] < ir.rpo[pb] {
                        let mut nc = conds.clone();
                        if !nc.iter().any(|&(b, h)| b == st.reach[pb] && h) {
                            nc.push((st.reach[pb], true));
                        }
                        if let Some(ec) = edge_cond_of(st, pr, pb)
                            && !nc.contains(&ec)
                        {
                            nc.push(ec);
                        }
                        nc.sort_unstable();
                        nc.dedup();
                        if !st.bools.meet_seen(&nc, &mut meets) {
                            continue;
                        }
                        if nc.len() > 10 {
                            nc.truncate(10);
                        }
                        // Only carry accumulated path constraints further if `arg` is
                        // defined directly in `pr` (guaranteed acyclic consecutive step).
                        if ir.def_block.get(&arg).copied() != Some(pr) {
                            vec![(ce, true)]
                        } else {
                            nc
                        }
                    } else {
                        vec![(ce, true)]
                    };
                    if cb_blocks.contains(&pr) && !next_conds.contains(&(ce, true)) {
                        next_conds.push((ce, true));
                        next_conds.sort_unstable();
                        next_conds.dedup();
                    }
                    work.push((arg, next_conds));
                }
            }
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v)
            && cb_sites.contains(&site)
        {
            let inst = ir.inst(site);
            match &inst.fields {
                Fields::Flat { .. } => {}
                Fields::Valu(_) | Fields::Sop { .. } | Fields::Ds { .. } => {
                    let g = st.guards[site.0][site.1];
                    let mut exp_conds = conds.clone();
                    let exp_feasible = if let Some(gb) = g {
                        if !exp_conds.contains(&(gb, true)) {
                            exp_conds.push((gb, true));
                            exp_conds.sort_unstable();
                            exp_conds.dedup();
                        }
                        st.bools.meet_seen(&exp_conds, &mut meets)
                    } else {
                        true
                    };
                    if exp_feasible {
                        for &(r, rv) in &inst.reads {
                            if is_explicit_read(inst, r)
                                && !is_lane_mask_only_read(st, inst, r, rv)
                            {
                                work.push((rv, exp_conds.clone()));
                            }
                        }
                    }
                    if let Some(gb) = g
                        && let Some(ov) = read_old_dst_val(inst, v)
                    {
                        let mut old_conds = conds;
                        if !old_conds.contains(&(gb, false)) {
                            old_conds.push((gb, false));
                            old_conds.sort_unstable();
                            old_conds.dedup();
                        }
                        if st.bools.meet_seen(&old_conds, &mut meets) {
                            work.push((ov, old_conds));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn find_triangle_hit_info(
    parts: &Parts<'_>,
    ir: &IrIndex<'_>,
    header: usize,
    latch: usize,
    loop_blocks: &HashSet<usize>,
    bvh_res: [Value; 4],
    tmax_val: Value,
    tmax_phi: Option<Value>,
    leaf: &LeafFetchInfo,
    inst_info: &InstanceBlockInfo,
) -> Result<TriHitInfo, String> {
    let p = parts.p;
    let st = parts.st;

    // 7a. Find `v_rcp_f32 v_inv_d, denom` inside `loop_blocks` (expanding `bvh_res[0..4]`
    //     forward through non-header merge PHIs, since the box branch may clobber the same VGPRs!).
    let num_vals = expand_plain_forward_in_loop(ir, st, bvh_res[0], header, loop_blocks);
    let denom_vals = expand_plain_forward_in_loop(ir, st, bvh_res[1], header, loop_blocks);
    let u_num_vals = expand_plain_forward_in_loop(ir, st, bvh_res[2], header, loop_blocks);
    let v_num_vals = expand_plain_forward_in_loop(ir, st, bvh_res[3], header, loop_blocks);
    let rcp_site = denom_vals
        .iter()
        .find_map(|dv| {
            ir.inst_uses.get(dv).and_then(|uses| {
                uses.iter()
                    .copied()
                    .find(|&s| loop_blocks.contains(&s.0) && ir.inst(s).name() == "v_rcp_f32")
            })
        })
        .ok_or("cannot find v_rcp_f32 of bvh denom in triangle block")?;
    let tri_block = rcp_site.0;
    let rcp_inst = ir.inst(rcp_site);
    let inv_d = primary_write(rcp_inst).ok_or("missing rcp dst")?;

    // Find `v_t = v_mul[_legacy]_f32(inv_d, bvh_res[0])` in `tri_block`.
    let mut v_t = None;
    let mut flags_vals_roots: Vec<Value> = Vec::new();
    let mut flags_phi = None;
    for (ii, inst) in p.blocks[tri_block].insts.iter().enumerate() {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| num_vals.contains(&x)))
            {
                v_t = primary_write(inst);
            }
        }
        // Also find `v_bfe_i32 ..., v_flags, 2, 2` to identify `v_flags` and `flags_phi`!
        if name == "v_bfe_i32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 3
            && const_u32(&v.src[1]) == Some(2)
            && const_u32(&v.src[2]) == Some(2)
            && let Some(fv) = read_op(inst, &v.src[0])
        {
            flags_vals_roots.push(fv);
            flags_phi = ir.trace_to_header_phi(fv, header, loop_blocks);
            if let Some(fp) = flags_phi {
                flags_vals_roots.push(fp);
            }
            let _ = ii;
        }
    }
    let v_t = v_t.ok_or("cannot find t = inv_d * num in triangle block")?;
    flags_vals_roots.push(inst_info.flags_bfi_val);

    // 7b. Extract `tmin` and `tmax_in_tri` from comparisons against `v_t` in `tri_block`.
    let tmax_stripped = strip_plain_mov(ir, st, tmax_val);
    let is_tmax_val = |tv: Value| {
        if let Some(tp) = tmax_phi {
            ir.trace_to_header_phi(tv, header, loop_blocks) == Some(tp)
        } else {
            tv == tmax_val || strip_plain_mov(ir, st, tv) == tmax_stripped
        }
    };
    let mut tmin = None;
    let mut tmax_in_tri = None;
    for inst in &p.blocks[tri_block].insts {
        let name = inst.name();
        if !name.starts_with("v_cmp_") || !name.ends_with("_f32") {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 2 {
            continue;
        }
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        match name {
            // `0 > t` (miss if negative) -> tmin = 0.0; OR `tmax > t` -> record tmax_in_tri!
            "v_cmp_gt_f32" if s1 == Some(v_t) => {
                if const_u32(&v.src[0]) == Some(0) {
                    tmin = Some(TMin::Zero);
                } else if let Some(tv) = s0
                    && is_tmax_val(tv)
                {
                    tmax_in_tri = Some(tv);
                }
            }
            // `0 <= t` (hit if non-negative) -> tmin = 0.0
            "v_cmp_le_f32" if const_u32(&v.src[0]) == Some(0) && s1 == Some(v_t) => {
                tmin = Some(TMin::Zero);
            }
            // `t < tmax` (hit if closer) OR `t < tmin` (miss if below tmin)
            "v_cmp_lt_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir.def_block.get(&tv).is_some_and(|b| loop_blocks.contains(b)) {
                        tmin = Some(TMin::Value(tv));
                    }
                } else if const_u32(&v.src[1]) == Some(0) {
                    tmin = Some(TMin::Zero);
                }
            }
            // `t >= tmin` (hit if >= tmin) or `t >= tmax` (miss if >= tmax)
            "v_cmp_ge_f32" if s0 == Some(v_t) => {
                if let Some(tv) = s1 {
                    if is_tmax_val(tv) {
                        tmax_in_tri = Some(tv);
                    } else if !ir.def_block.get(&tv).is_some_and(|b| loop_blocks.contains(b)) {
                        tmin = Some(TMin::Value(tv));
                    }
                }
            }
            _ => {}
        }
    }
    let tmin = tmin.ok_or("cannot determine TMin in triangle block")?;

    // 7c. Check if there is a non-opaque check `v_cmpx_ne_u32 exec, 1, v_opaque`
    //     in `tri_block` or its immediate accepted-hit successor `tri_accept_block`!
    //     First find `tri_accept_block` (if `tri_block` branches on `s_cbranch_execz`
    //     for `t in [tmin, tmax] && !culled`).
    let tri_accept_block = match st.exits[tri_block] {
        LaneExit::Branch { taken, not_taken, .. } => {
            // Look for which successor computes `v_and_or_b32 ..., 1, ...` or `v_cmp_lt_f32 0, inv_d`
            // (and is NOT the box-node block `v_and_b32 ..., 14, ...`).
            let is_accept = |b: usize| {
                loop_blocks.contains(&b)
                    && p.blocks[b].insts.iter().any(|inst| {
                        inst.name() == "v_cmpx_ne_u32"
                            || (inst.name() == "v_cmp_lt_f32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && read_op(inst, &v.src[1]) == Some(inv_d)))
                            || (matches!(inst.name(), "v_mul_f32" | "v_mul_legacy_f32")
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2
                                    && (read_op(inst, &v.src[0]) == Some(inv_d)
                                        || read_op(inst, &v.src[1]) == Some(inv_d))))
                            || (inst.name() == "v_mov_b32"
                                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() == 1 && read_op(inst, &v.src[0]) == Some(v_t)))
                            || (inst.name() == "v_and_or_b32"
                                && matches!(&inst.fields, Fields::Valu(v)
                                    if v.src.len() >= 3
                                        && const_u32(&v.src[1]) == Some(1)
                                        && read_op(inst, &v.src[0]).is_some_and(|x| leaf.tri_dw12_vals.contains(&x))))
                    })
            };
            if is_accept(not_taken) {
                Some(not_taken)
            } else if is_accept(taken) {
                Some(taken)
            } else {
                None
            }
        }
        _ => None,
    };

    // Look for `v_cmpx_ne_u32 exec..., 1, v_opaque` in `tri_accept_block` (or `tri_block`),
    // OR `s_and_saveexec_b32/64` fed by `!(1 == v_opaque)` / `(1 != v_opaque)` where
    // `v_opaque` is `v_and_or_b32(tri_dw12, 1, ...)` in a block dominating `search_blk`.
    let search_blk = tri_accept_block.unwrap_or(tri_block);
    let is_tri_opacity_val = |v: Value| -> bool {
        let v = strip_plain_mov(ir, st, v);
        let Some(&ds) = ir.def_inst.get(&v) else {
            return false;
        };
        if !loop_blocks.contains(&ds.0)
            || !ir.dominates(ds.0, search_blk)
            || st.guards[ds.0][ds.1].is_some()
        {
            return false;
        }
        let di = ir.inst(ds);
        di.name() == "v_and_or_b32"
            && matches!(&di.fields, Fields::Valu(val)
                if val.src.len() >= 3
                    && is_plain_valu(val)
                    && const_u32(&val.src[1]) == Some(1)
                    && read_op(di, &val.src[0]).is_some_and(|x| leaf.tri_dw12_vals.contains(&x)))
    };
    let expected_and_saveexec = if p.wave64 {
        "s_and_saveexec_b64"
    } else {
        "s_and_saveexec_b32"
    };
    let expected_xor = if p.wave64 { "s_xor_b64" } else { "s_xor_b32" };
    let expected_mask_mov = if p.wave64 { "s_mov_b64" } else { "s_mov_b32" };
    let is_all_ones_mask_const = |op: &Operand| -> bool {
        if p.wave64 {
            // In GFX10, only inline `-1` (`Operand::Const(193)`) sign-extends to all 64 bits;
            // 32-bit `Operand::Literal(u32::MAX)` zero-extends to `0x0000_0000_FFFF_FFFF`.
            matches!(*op, Operand::Const(193))
        } else {
            const_u32(op) == Some(u32::MAX)
        }
    };
    let read_mask_pair = |inst: &Inst, op: &Operand| -> Option<(Value, Option<Value>)> {
        let lo = read_op_word(inst, op, 0)?;
        let hi = if p.wave64 {
            Some(read_op_word(inst, op, 1)?)
        } else {
            None
        };
        Some((lo, hi))
    };
    let matches_mask_dst_pair = |inst: &Inst, lo: Value, hi: Option<Value>| -> bool {
        let dst_code = match &inst.fields {
            Fields::Valu(v) => match v.dst {
                Some(Operand::Scalar { code, .. }) if code != crate::gfx10::NULL => Some(code),
                _ => None,
            },
            Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. }
                if *code != crate::gfx10::NULL =>
            {
                Some(*code)
            }
            _ => None,
        };
        let Some(code) = dst_code else {
            return false;
        };
        inst.write(Reg::S(code)) == Some(lo)
            && (!p.wave64 || inst.write(Reg::S(code + 1)) == hi)
    };
    let strip_mask_mov_pair = |mut lo: Value, mut hi: Option<Value>| -> (Value, Option<Value>) {
        for _ in 0..16 {
            let Some(&ms) = ir.def_inst.get(&lo) else {
                break;
            };
            if st.guards[ms.0][ms.1].is_some() {
                break;
            }
            let mi = ir.inst(ms);
            if mi.name() != expected_mask_mov
                || !matches_mask_dst_pair(mi, lo, hi)
            {
                break;
            }
            let Fields::Sop { src, .. } = &mi.fields else {
                break;
            };
            if src.len() != 1 {
                break;
            }
            let Some((next_lo, next_hi)) = read_mask_pair(mi, &src[0]) else {
                break;
            };
            if next_lo == lo && next_hi == hi {
                break;
            }
            lo = next_lo;
            hi = next_hi;
        }
        (lo, hi)
    };
    let is_non_opaque_mask = |m_lo: Value, m_hi: Option<Value>| -> bool {
        if p.wave64 && m_hi.is_none() {
            return false;
        }
        let (m_lo, m_hi) = strip_mask_mov_pair(m_lo, m_hi);
        let Some(&ms) = ir.def_inst.get(&m_lo) else {
            return false;
        };
        if !loop_blocks.contains(&ms.0)
            || !ir.dominates(ms.0, search_blk)
            || st.guards[ms.0][ms.1].is_some()
        {
            return false;
        }
        let mi = ir.inst(ms);
        if !matches_mask_dst_pair(mi, m_lo, m_hi) {
            return false;
        }
        let cmp_matches_one_opacity = |ci: &Inst, op_name: &str| -> bool {
            ci.name() == op_name
                && matches!(&ci.fields, Fields::Valu(val)
                    if val.src.len() >= 2
                        && is_plain_valu(val)
                        && ((const_u32(&val.src[0]) == Some(1)
                                && read_op(ci, &val.src[1]).is_some_and(&is_tri_opacity_val))
                            || (const_u32(&val.src[1]) == Some(1)
                                && read_op(ci, &val.src[0]).is_some_and(&is_tri_opacity_val))))
        };
        if cmp_matches_one_opacity(mi, "v_cmp_ne_u32") {
            return true;
        }
        if mi.name() == expected_xor
            && let Fields::Sop { src, .. } = &mi.fields
            && src.len() >= 2
        {
            let inner = if is_all_ones_mask_const(&src[1]) {
                read_mask_pair(mi, &src[0])
            } else if is_all_ones_mask_const(&src[0]) {
                read_mask_pair(mi, &src[1])
            } else {
                None
            };
            if let Some((iv_lo, iv_hi)) = inner {
                let (iv_lo, iv_hi) = strip_mask_mov_pair(iv_lo, iv_hi);
                if let Some(&cs) = ir.def_inst.get(&iv_lo)
                    && loop_blocks.contains(&cs.0)
                    && ir.dominates(cs.0, search_blk)
                    && st.guards[cs.0][cs.1].is_none()
                    && matches_mask_dst_pair(ir.inst(cs), iv_lo, iv_hi)
                    && cmp_matches_one_opacity(ir.inst(cs), "v_cmp_eq_u32")
                {
                    return true;
                }
            }
        }
        false
    };
    let nonop_idx = p.blocks[search_blk]
        .insts
        .iter()
        .enumerate()
        .position(|(idx, inst)| {
            if inst.name() == "v_cmpx_ne_u32"
                && matches!(&inst.fields, Fields::Valu(v) if v.src.len() >= 2 && const_u32(&v.src[0]) == Some(1))
            {
                return true;
            }
            if st.guards[search_blk][idx].is_none()
                && inst.name() == expected_and_saveexec
                && let Fields::Sop { src, .. } = &inst.fields
                && !src.is_empty()
                && read_mask_pair(inst, &src[0])
                    .is_some_and(|(lo, hi)| is_non_opaque_mask(lo, hi))
            {
                return true;
            }
            false
        });

    // Helper: identify `cand_u`, `cand_v`, `cand_ff` computed in `search_blk` (before `nonop_idx` or whole block).
    let scan_end = nonop_idx.unwrap_or(p.blocks[search_blk].insts.len());
    let mut cand_u = None;
    let mut cand_v = None;
    let mut cand_ff = None;
    let mut opaque_sets_state_zero = false;
    let mut opaque_state_writes: HashSet<Value> = HashSet::new();
    for inst in &p.blocks[search_blk].insts[..scan_end] {
        let name = inst.name();
        if matches!(name, "v_mul_legacy_f32" | "v_mul_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && is_plain_valu(v)
        {
            let a = read_op(inst, &v.src[0]);
            let b = read_op(inst, &v.src[1]);
            if (a == Some(inv_d) && b.is_some_and(|x| u_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| u_num_vals.contains(&x)))
            {
                cand_u = primary_write(inst);
            } else if (a == Some(inv_d) && b.is_some_and(|x| v_num_vals.contains(&x)))
                || (b == Some(inv_d) && a.is_some_and(|x| v_num_vals.contains(&x)))
            {
                cand_v = primary_write(inst);
            }
        }
        if name == "v_xor_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && is_plain_valu(v)
        {
            // Check if one input is `v_cndmask_b32(..., 0xff, 0xfe, ...)`!
            let is_fe_ff = |op: &Operand| {
                read_op(inst, op)
                    .and_then(|val| ir.def_inst.get(&val).copied())
                    .is_some_and(|s| {
                        let di = ir.inst(s);
                        di.name() == "v_cndmask_b32"
                            && matches!(&di.fields, Fields::Valu(dv) if dv.src.len() >= 2
                                && is_plain_valu(dv)
                                && (const_u32(&dv.src[0]) == Some(0xff)
                                    || const_u32(&dv.src[1]) == Some(0xff)))
                    })
            };
            if is_fe_ff(&v.src[0]) || is_fe_ff(&v.src[1]) {
                cand_ff = primary_write(inst);
            }
        }
        // Check for `v_cndmask_b32 v_state, 0, 3, miss` OR `v_cndmask_b32 v_state, 3, 0, hit`
        // (in opaque-only `tri_block`) feeding the latch state check!
        if name == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && ((const_u32(&v.src[0]) == Some(0) && const_u32(&v.src[1]) == Some(3))
                || (const_u32(&v.src[0]) == Some(3) && const_u32(&v.src[1]) == Some(0)))
            && let Some(w) = primary_write(inst)
            && feeds_latch_state_check(ir, st, w, loop_blocks)
        {
            opaque_sets_state_zero = true;
            opaque_state_writes.insert(w);
        }
    }

    // 7d. If NO non-opaque callback (`nonop_idx.is_none()`):
    //     Trace committed header PHIs / `v_state = 0` sites and verify opacity
    //     culling polarity (`CULL_NON_OPAQUE` / `CULL_OPAQUE`) against commit guards.
    if nonop_idx.is_none() {
        let mut hit_tri_phi = None;
        let mut hit_inst_phi = None;
        let mut hit_u_phi = None;
        let mut hit_v_phi = None;
        let mut hit_ff_phi = None;
        let mut commit_conds: Vec<(crate::structure::Bool, Option<crate::structure::Bool>, Option<(crate::structure::Bool, bool)>)> =
            Vec::new();

        for (ci, inst) in p.blocks[search_blk].insts.iter().enumerate() {
            let Some(w) = primary_write(inst) else { continue };
            let inst_g = st.guards[search_blk][ci];

            // Direct or conditional `v_state = 0` (`accept_first_hit`).
            if inst.name() == "v_mov_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 1
                && const_u32(&v.src[0]) == Some(0)
                && feeds_latch_state_direct(ir, st, w, loop_blocks)
            {
                opaque_sets_state_zero = true;
                commit_conds.push((st.reach[search_blk], inst_g, None));
            } else if inst.name() == "v_cndmask_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 3
                && is_plain_valu(v)
                && feeds_latch_state_check(ir, st, w, loop_blocks)
            {
                let c0 = const_u32(&v.src[0]).or_else(|| {
                    read_op(inst, &v.src[0])
                        .and_then(|x| plain_const_val_with(ir, st, x, |s, g| g.is_none() || (s.0 == search_blk && g == inst_g)))
                });
                let c1 = const_u32(&v.src[1]).or_else(|| {
                    read_op(inst, &v.src[1])
                        .and_then(|x| plain_const_val_with(ir, st, x, |s, g| g.is_none() || (s.0 == search_blk && g == inst_g)))
                });
                let z0_k3 = c0 == Some(0) && c1 == Some(3);
                let z3_k0 = c0 == Some(3) && c1 == Some(0);
                if (z0_k3 || z3_k0)
                    && let Some(mv) = read_op(inst, &v.src[2])
                    && let Some(&mb) = st.masks.get(&mv)
                {
                    commit_conds.push((st.reach[search_blk], inst_g, Some((mb, z3_k0))));
                }
            }

            for phi_v in find_updated_header_phis(ir, st, w, header, loop_blocks) {
                if tmax_phi == Some(phi_v) {
                    let extra = if inst.name() == "v_cndmask_b32"
                        && let Fields::Valu(v) = &inst.fields
                        && v.src.len() >= 3
                        && is_plain_valu(v)
                        && let Some(mv) = read_op(inst, &v.src[2])
                        && let Some(&mb) = st.masks.get(&mv)
                    {
                        let s0 = read_op(inst, &v.src[0]);
                        let s1 = read_op(inst, &v.src[1]);
                        let pol = if s1.is_some_and(|x| x == v_t || strip_plain_mov(ir, st, x) == v_t) {
                            Some(true)
                        } else if s0.is_some_and(|x| x == v_t || strip_plain_mov(ir, st, x) == v_t) {
                            Some(false)
                        } else {
                            None
                        };
                        pol.map(|p_flag| (mb, p_flag))
                    } else {
                        None
                    };
                    commit_conds.push((st.reach[search_blk], inst_g, extra));
                    continue;
                }
                // Check what value `inst` assigns to `phi_v` on hit!
                let (assigned, extra) = match (inst.name(), &inst.fields) {
                    ("v_mov_b32", Fields::Valu(v)) if v.src.len() == 1 && is_plain_valu(v) => {
                        (read_op(inst, &v.src[0]), None)
                    }
                    ("v_cndmask_b32", Fields::Valu(v)) if v.src.len() >= 3 && is_plain_valu(v) => {
                        let s0 = read_op(inst, &v.src[0]);
                        let s1 = read_op(inst, &v.src[1]);
                        let mv = read_op(inst, &v.src[2]).and_then(|x| st.masks.get(&x).copied());
                        if s0.and_then(|x| ir.trace_to_header_phi(x, header, loop_blocks)) == Some(phi_v) {
                            (s1, mv.map(|mb| (mb, true)))
                        } else {
                            (s0, mv.map(|mb| (mb, false)))
                        }
                    }
                    _ => (Some(w), None),
                };
                let Some(a) = assigned else { continue };
                let a_stripped = strip_plain_mov(ir, st, a);
                let matched = if leaf.cur_tri_vals.contains(&a) || leaf.cur_tri_vals.contains(&a_stripped) {
                    hit_tri_phi = Some(phi_v);
                    true
                } else if leaf.cur_inst_vals.contains(&a) || leaf.cur_inst_vals.contains(&a_stripped) {
                    hit_inst_phi = Some(phi_v);
                    true
                } else if cand_u.is_some_and(|u| a == u || w == u || a_stripped == u) {
                    hit_u_phi = Some(phi_v);
                    true
                } else if cand_v.is_some_and(|vv| a == vv || w == vv || a_stripped == vv) {
                    hit_v_phi = Some(phi_v);
                    true
                } else if cand_ff.is_some_and(|ff| a == ff || w == ff || a_stripped == ff) {
                    hit_ff_phi = Some(phi_v);
                    true
                } else {
                    false
                };
                if matched {
                    commit_conds.push((st.reach[search_blk], inst_g, extra));
                }
            }
        }

        let mut cull_non_opaque = false;
        let mut cull_opaque = false;
        let mut meets = crate::structure::Meets::default();
        let check_blks: Vec<usize> = std::iter::once(tri_block)
            .chain(p.blocks[tri_block].preds.iter().copied().filter(|pr| loop_blocks.contains(pr)))
            .collect();
        for cb in check_blks {
            for inst in &p.blocks[cb].insts {
                if inst.name() == "v_and_or_b32"
                    && let Fields::Valu(v) = &inst.fields
                    && v.src.len() >= 3
                    && const_u32(&v.src[1]) == Some(1)
                    && read_op(inst, &v.src[0]).is_some_and(|x| leaf.tri_dw12_vals.contains(&x))
                    && let Some(op_v) = primary_write(inst)
                    && let Some(uses) = ir.inst_uses.get(&op_v)
                {
                    for &u in uses {
                        if u.0 != cb {
                            continue;
                        }
                        let ui = ir.inst(u);
                        let Fields::Valu(uv) = &ui.fields else {
                            continue;
                        };
                        if uv.src.len() < 2 {
                            continue;
                        }
                        let imm = match (const_u32(&uv.src[0]), const_u32(&uv.src[1])) {
                            (Some(c), _) if read_op(ui, &uv.src[1]) == Some(op_v) && (c == 0 || c == 1) => c,
                            (_, Some(c)) if read_op(ui, &uv.src[0]) == Some(op_v) && (c == 0 || c == 1) => c,
                            _ => continue,
                        };
                        let true_means_opaque = match (ui.name(), imm) {
                            ("v_cmp_eq_u32" | "v_cmpx_eq_u32", 1)
                            | ("v_cmp_ne_u32" | "v_cmpx_ne_u32", 0) => true,
                            ("v_cmp_ne_u32" | "v_cmpx_ne_u32", 1)
                            | ("v_cmp_eq_u32" | "v_cmpx_eq_u32", 0) => false,
                            _ => continue,
                        };
                        let cmp_w = if ui.name().starts_with("v_cmpx_") {
                            ui.write(Reg::S(EXEC))
                        } else {
                            primary_write(ui)
                        };
                        let Some(cmp_bool) = cmp_w.and_then(|w| st.masks.get(&w).copied()) else {
                            return Err("cannot resolve non-callback opacity compare mask".to_owned());
                        };
                        if commit_conds.is_empty() {
                            return Err("cannot verify opacity polarity without commit site".to_owned());
                        }
                        let mut saw_true_only = false;
                        let mut saw_false_only = false;
                        let mut saw_ambiguous = false;
                        for &(reach_g, inst_g, extra) in &commit_conds {
                            let mut q_true = vec![(reach_g, true), (cmp_bool, true)];
                            let mut q_false = vec![(reach_g, true), (cmp_bool, false)];
                            if let Some(ig) = inst_g {
                                q_true.push((ig, true));
                                q_false.push((ig, true));
                            }
                            if let Some(ex) = extra {
                                q_true.push(ex);
                                q_false.push(ex);
                            }
                            let can_true = st.bools.meet_seen(&q_true, &mut meets);
                            let can_false = st.bools.meet_seen(&q_false, &mut meets);
                            match (can_true, can_false) {
                                (true, false) => saw_true_only = true,
                                (false, true) => saw_false_only = true,
                                (true, true) => saw_ambiguous = true,
                                (false, false) => {}
                            }
                        }
                        if (saw_true_only && saw_false_only)
                            || (saw_ambiguous && (saw_true_only || saw_false_only))
                        {
                            return Err("ambiguous opacity culling polarity across commit sites".to_owned());
                        }
                        if saw_true_only {
                            if true_means_opaque {
                                cull_non_opaque = true;
                            } else {
                                cull_opaque = true;
                            }
                        } else if saw_false_only {
                            if true_means_opaque {
                                cull_opaque = true;
                            } else {
                                cull_non_opaque = true;
                            }
                        }
                    }
                }
            }
        }
        if cull_non_opaque && cull_opaque {
            return Err("contradictory opacity cull flags in non-callback hit".to_owned());
        }

        let mut hit_and_cb_blocks = HashSet::from([tri_block, search_blk]);
        if let Some(ab) = tri_accept_block {
            hit_and_cb_blocks.insert(ab);
        }
        let hit_root = tri_accept_block.unwrap_or(tri_block);
        if hit_root != header {
            for &b in loop_blocks {
                if b != latch && ir.dominates(hit_root, b) {
                    hit_and_cb_blocks.insert(b);
                }
            }
        }
        return Ok(TriHitInfo {
            tmin,
            accept_first_hit: opaque_sets_state_zero,
            cull_non_opaque,
            cull_opaque,
            hit_tri_phi,
            hit_inst_phi,
            hit_u_phi,
            hit_v_phi,
            hit_ff_phi,
            callback: None,
            flags_phi,
            hit_and_cb_blocks,
        });
    }

    // 7e. Non-opaque callback exists at `(search_blk, ni)`!
    let ni = nonop_idx.unwrap();
    let (cb_kind, tri_merge_block, cb_inst_sites) =
        extract_callback_region(p, st, ir, header, latch, search_blk, ni, loop_blocks)?;

    // Determine committed hit PHIs updated at `tri_merge_block` (right after `s_mov_b32/64 exec, saved`!).
    let mut hit_tri_phi = None;
    let mut hit_inst_phi = None;
    let mut hit_u_phi = None;
    let mut hit_v_phi = None;
    let mut hit_ff_phi = None;

    let merge_start = match &cb_kind {
        CallbackKind::Blocks { .. } => 0,
        CallbackKind::Inline { end, .. } => *end,
    };

    let cb_block_set: HashSet<usize> = match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { block, .. } => HashSet::from([*block]),
    };
    let cb_site_set: HashSet<Site> = cb_inst_sites.iter().copied().collect();

    if ni > 0 {
        // Check unguarded `v_mov_b32 v_state, 0` before callback entry in `search_blk`
        // where `v_state` flows directly (or through a verified iteration-overflow watchdog
        // clamp whose counter is never mutated inside `cb_site_set`) into `v_cmp[x]_ne_u32 ..., 3, v_state`.
        for (ci, inst) in p.blocks[search_blk].insts[..ni].iter().enumerate() {
            if st.guards[search_blk][ci].is_none()
                && inst.name() == "v_mov_b32"
                && let Fields::Valu(v) = &inst.fields
                && v.src.len() == 1
                && is_plain_valu(v)
                && const_u32(&v.src[0]) == Some(0)
                && let Some(w) = primary_write(inst)
                && feeds_latch_state_direct_or_iter_cap(ir, st, w, loop_blocks, &cb_site_set)
            {
                opaque_sets_state_zero = true;
                opaque_state_writes.insert(w);
            }
        }
    }

    let cb_dominates_merge = |target: usize| -> bool {
        match &cb_kind {
            CallbackKind::Inline { block, .. } => target == *block || ir.dominates(target, *block),
            CallbackKind::Blocks {
                entry_block,
                blocks,
                merge_block,
            } => {
                if target == *entry_block
                    || (!cb_block_set.contains(&target) && ir.dominates(target, *entry_block))
                {
                    return true;
                }
                if !cb_block_set.contains(&target) {
                    return false;
                }
                let cb_entry = blocks[0];
                if target == cb_entry {
                    return true;
                }
                let mut vis = HashSet::new();
                let mut stk = vec![cb_entry];
                while let Some(b) = stk.pop() {
                    if b == *merge_block {
                        return false;
                    }
                    if b == target || !cb_block_set.contains(&b) || !vis.insert(b) {
                        continue;
                    }
                    match st.exits[b] {
                        LaneExit::Jump(t) => stk.push(t),
                        LaneExit::Branch { taken: t, not_taken: f, .. } => {
                            stk.push(t);
                            stk.push(f);
                        }
                        _ => {}
                    }
                }
                true
            }
        }
    };

    let val_dominates_cb_commit = |v: Value| -> bool {
        if let Some(&site) = ir.def_inst.get(&v) {
            if cb_block_set.contains(&site.0) {
                match &cb_kind {
                    CallbackKind::Inline { block, end, .. } => site.0 == *block && site.1 < *end,
                    CallbackKind::Blocks { .. } => cb_dominates_merge(site.0),
                }
            } else {
                !loop_blocks.contains(&site.0) || ir.dominates(site.0, search_blk)
            }
        } else if let Some(&(pb, _)) = ir.def_phi.get(&v) {
            if cb_block_set.contains(&pb) {
                cb_dominates_merge(pb)
            } else {
                !loop_blocks.contains(&pb) || ir.dominates(pb, search_blk)
            }
        } else {
            true
        }
    };

    let bool_dominates_cb_commit = |b: Bool| -> bool {
        st.bools.support(b).into_iter().all(|atom| match atom {
            Atom::Lane(av) | Atom::Opaque(av) | Atom::Uniform(av) => val_dominates_cb_commit(av),
            Atom::Phi(ap) => val_dominates_cb_commit(ap),
            _ => true,
        })
    };

    let inline_entry_guard = match &cb_kind {
        CallbackKind::Inline { block, start, .. } => {
            st.guards[*block].get(*start).copied().flatten()
        }
        CallbackKind::Blocks { .. } => None,
    };
    let is_blocks_cb = matches!(cb_kind, CallbackKind::Blocks { .. });
    let exec_mask_of = |lo: Option<Value>, hi: Option<Value>| -> Option<Bool> {
        let lo = lo?;
        let hi = if p.wave64 { Some(hi?) } else { None };
        st.mask_bits(lo, hi)
    };
    let ni_inst = &p.blocks[search_blk].insts[ni];
    let ni_exec_bool = exec_mask_of(
        ni_inst.write(Reg::S(crate::ir::EXEC)),
        ni_inst.write(Reg::S(crate::ir::EXEC + 1)),
    );
    let Some(ce) = ni_exec_bool else {
        return Err("cannot resolve non-opaque callback entry EXEC mask".to_owned());
    };
    // Enforce the callback `EXEC`-subset invariant: every `EXEC` write inside
    // `cb_inst_sites` must stay within `ce` (so a callback can never widen `EXEC`
    // back onto opaque-hit lanes while `st.guards[b][i]` becomes `None`).
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        let writes_exec = inst.writes.iter().any(|&(r, _)| {
            r == Reg::S(crate::ir::EXEC) || (p.wave64 && r == Reg::S(crate::ir::EXEC + 1))
        });
        if !writes_exec {
            continue;
        }
        let Some(ew_lo) = inst.write(Reg::S(crate::ir::EXEC)) else {
            return Err("callback widens EXEC outside non-opaque entry mask".to_owned());
        };
        let ew_hi = if p.wave64 {
            let Some(h) = inst.write(Reg::S(crate::ir::EXEC + 1)) else {
                return Err("callback widens EXEC outside non-opaque entry mask".to_owned());
            };
            Some(h)
        } else {
            None
        };
        let mut on_stack = Vec::new();
        let mut steps = 0usize;
        if !cb_mask_within_ce(
            p,
            st,
            ir,
            &cb_site_set,
            &cb_block_set,
            ce,
            ew_lo,
            ew_hi,
            &mut on_stack,
            &mut steps,
        ) {
            return Err("callback widens EXEC outside non-opaque entry mask".to_owned());
        }
    }
    let cb_exec_within_entry = |inst: &Inst| -> bool {
        exec_mask_of(
            inst.read(Reg::S(crate::ir::EXEC)),
            inst.read(Reg::S(crate::ir::EXEC + 1)),
        )
        .is_some_and(|se| !st.bools.meet(&[(se, true), (ce, false)]))
    };
    let search_exec = exec_mask_of(
        ni_inst.read(Reg::S(crate::ir::EXEC)),
        ni_inst.read(Reg::S(crate::ir::EXEC + 1)),
    );
    let cb_active_bool = match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => blocks.first().map(|&b| {
            if !st.bools.meet(&[(st.reach[b], true), (ce, false)]) {
                st.reach[b]
            } else {
                ce
            }
        }),
        CallbackKind::Inline { .. } => inline_entry_guard.or(Some(ce)),
    };
    let is_cb_or_merge_phi = |val: Value| -> bool {
        is_blocks_cb
            && ir
                .def_phi
                .get(&val)
                .is_some_and(|&(b, _)| cb_block_set.contains(&b) || b == tri_merge_block)
    };
    let is_cb_entry_guard = |ds: Site, di: &Inst, g: Option<Bool>| -> bool {
        if cb_site_set.contains(&ds) {
            cb_exec_within_entry(di)
                && (g.is_none()
                    || match &cb_kind {
                        CallbackKind::Inline { .. } => g == inline_entry_guard,
                        CallbackKind::Blocks { .. } => {
                            g == Some(ce)
                                || exec_mask_of(
                                    di.read(Reg::S(crate::ir::EXEC)),
                                    di.read(Reg::S(crate::ir::EXEC + 1)),
                                ) == Some(ce)
                        }
                    })
        } else {
            g.is_none()
        }
    };
    let is_dominating_search_guard = |ds: Site, di: &Inst, g: Option<Bool>| -> bool {
        if cb_site_set.contains(&ds) {
            return false;
        }
        let Some(gb) = g else {
            return false;
        };
        if !ir.dominates(ds.0, search_blk) {
            return false;
        }
        let reach_implies_ds =
            !st.bools.meet(&[(st.reach[search_blk], true), (st.reach[ds.0], false)]);
        if reach_implies_ds
            && !st.bools.meet(&[(st.reach[search_blk], true), (gb, false)])
            && search_exec.is_some_and(|se| {
                exec_mask_of(
                    di.read(Reg::S(crate::ir::EXEC)),
                    di.read(Reg::S(crate::ir::EXEC + 1)),
                )
                .is_some_and(|em| !st.bools.meet(&[(se, true), (em, false)]))
            })
        {
            return true;
        }
        // In `bvh32`, the inner leaf-fetch `cur_tri` copy runs under an unguarded-entry
        // `v_cmpx_ne_u32 EXEC, k, x` in `ds.0`, while the subsequent box/triangle branch
        // splits on a separate `v_cmp_eq_u32 mask, k, x` of the exact same `(k, x)` in `ds.0`
        // (so `st.bools` sees two distinct Boolean variables). Prove algebraically that
        // `st.reach[search_blk] => !(k == x)` (hence `k != x` held at the `v_cmpx_ne_u32`).
        let extract_cmp_const_val = |inst: &Inst, expected_name: &str| -> Option<(u32, Value)> {
            if inst.name() != expected_name {
                return None;
            }
            let Fields::Valu(val) = &inst.fields else {
                return None;
            };
            if val.src.len() < 2 || !is_plain_valu(val) {
                return None;
            }
            if let Some(c) = const_u32(&val.src[0])
                && let Some(v) = read_op(inst, &val.src[1])
            {
                return Some((c, v));
            }
            if let Some(c) = const_u32(&val.src[1])
                && let Some(v) = read_op(inst, &val.src[0])
            {
                return Some((c, v));
            }
            None
        };
        let Some(exec_val) = di.read(Reg::S(crate::ir::EXEC)) else {
            return false;
        };
        let Some(&cmpx_site) = ir.def_inst.get(&exec_val) else {
            return false;
        };
        if cmpx_site.0 != ds.0
            || cmpx_site.1 >= ds.1
            || st.guards[cmpx_site.0][cmpx_site.1].is_some()
        {
            return false;
        }
        let cmpx_inst = ir.inst(cmpx_site);
        if di.read(Reg::S(crate::ir::EXEC + 1)) != cmpx_inst.write(Reg::S(crate::ir::EXEC + 1)) {
            return false;
        }
        let (cmp_op, cmp_need_false) = if cmpx_inst.name() == "v_cmpx_ne_u32" {
            ("v_cmp_eq_u32", true)
        } else if cmpx_inst.name() == "v_cmpx_eq_u32" {
            ("v_cmp_ne_u32", true)
        } else {
            return false;
        };
        let Some((k, x)) = extract_cmp_const_val(cmpx_inst, cmpx_inst.name()) else {
            return false;
        };
        let cmpx_in_exec = cmpx_inst.read(Reg::S(crate::ir::EXEC));
        let search_in_exec = ni_inst.read(Reg::S(crate::ir::EXEC));

        // O(1) SSA EXEC-chain fallback for large shaders where `st.bools.meet` exceeds
        // `MAX_MEET`: prove directly that `search_in_exec ⊆ cmpx_in_exec & ~cmp_mv`
        // through subset-preserving EXEC narrows and exact `s_and_saveexec` / `s_andn2`
        // complement pairs (no EXEC widening or un-restored `if`-branch masks).
        let collapse_scalar_mov_phi = |mut v: Value| -> Value {
            for _ in 0..12 {
                if let Some(&s) = ir.def_inst.get(&v) {
                    let si = ir.inst(s);
                    if st.guards[s.0][s.1].is_none()
                        && si.name() == "s_mov_b32"
                        && let Fields::Sop { src, .. } = &si.fields
                        && src.len() == 1
                        && let Some(next) = read_op_word(si, &src[0], 0)
                    {
                        v = next;
                        continue;
                    }
                } else if let Some(&(pb, pi)) = ir.def_phi.get(&v)
                    && loop_blocks.contains(&pb)
                {
                    let mut uniq: Option<Value> = None;
                    let mut ok = true;
                    for (&pr, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                        if ir.rpo[pr] == usize::MAX {
                            continue;
                        }
                        let mut a = arg;
                        for _ in 0..6 {
                            if let Some(&asite) = ir.def_inst.get(&a) {
                                let ai = ir.inst(asite);
                                if st.guards[asite.0][asite.1].is_none()
                                    && ai.name() == "s_mov_b32"
                                    && let Fields::Sop { src, .. } = &ai.fields
                                    && src.len() == 1
                                    && let Some(next) = read_op_word(ai, &src[0], 0)
                                {
                                    a = next;
                                    continue;
                                }
                            }
                            break;
                        }
                        match uniq {
                            None => uniq = Some(a),
                            Some(prev) if prev == a => {}
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && let Some(u) = uniq {
                        v = u;
                        continue;
                    }
                }
                break;
            }
            v
        };
        let exec_chain_proves_neg_cmp = |cmp_mv: Value| -> bool {
            if p.wave64 {
                return false;
            }
            let (Some(start_e), Some(target_e)) = (search_in_exec, cmpx_in_exec) else {
                return false;
            };
            let target_e = collapse_scalar_mov_phi(target_e);
            let mut cur = start_e;
            let mut saw_neg = false;
            for _ in 0..24 {
                cur = collapse_scalar_mov_phi(cur);
                if cur == target_e {
                    return saw_neg;
                }
                let Some(&cs) = ir.def_inst.get(&cur) else {
                    return false;
                };
                if !loop_blocks.contains(&cs.0) || st.guards[cs.0][cs.1].is_some() {
                    return false;
                }
                let ci = ir.inst(cs);
                match ci.name() {
                    n if n.starts_with("v_cmpx_") => {
                        let Some(prev_e) = ci.read(Reg::S(crate::ir::EXEC)) else {
                            return false;
                        };
                        cur = prev_e;
                    }
                    "s_and_saveexec_b32" => {
                        let Some(prev_e) = ci.read(Reg::S(crate::ir::EXEC)) else {
                            return false;
                        };
                        cur = prev_e;
                    }
                    "s_andn2_b32" => {
                        let Fields::Sop { src, .. } = &ci.fields else {
                            return false;
                        };
                        if src.len() < 2 {
                            return false;
                        }
                        let (Some(a), Some(b)) = (read_op(ci, &src[0]), read_op(ci, &src[1]))
                        else {
                            return false;
                        };
                        let a_col = collapse_scalar_mov_phi(a);
                        let b_col = collapse_scalar_mov_phi(b);
                        if let Some(&bs) = ir.def_inst.get(&b_col) {
                            let bi = ir.inst(bs);
                            if bi.name() == "s_and_saveexec_b32"
                                && st.guards[bs.0][bs.1].is_none()
                                && bi.write(Reg::S(crate::ir::EXEC)) == Some(b_col)
                                && let Fields::Sop { dst: Some(dst_op), src: bsrc, .. } =
                                    &bi.fields
                                && !bsrc.is_empty()
                                && read_op(bi, &bsrc[0]).map(&collapse_scalar_mov_phi)
                                    == Some(cmp_mv)
                                && let Operand::Scalar { code, .. } = dst_op
                                && bi.write(Reg::S(*code)) == Some(a_col)
                            {
                                saw_neg = true;
                            }
                        }
                        cur = a_col;
                    }
                    _ => return false,
                }
            }
            false
        };

        for (idx, inst) in p.blocks[ds.0].insts.iter().enumerate() {
            if st.guards[ds.0][idx].is_some() {
                continue;
            }
            if extract_cmp_const_val(inst, cmp_op) == Some((k, x))
                && let Some(mv) = primary_write(inst)
            {
                if reach_implies_ds
                    && let Some(&mb) = st.masks.get(&mv)
                    && !st.bools.meet(&[(st.reach[search_blk], true), (mb, cmp_need_false)])
                {
                    return true;
                }
                if exec_chain_proves_neg_cmp(mv)
                    && inst.read(Reg::S(crate::ir::EXEC)).map(&collapse_scalar_mov_phi)
                        == cmpx_in_exec.map(&collapse_scalar_mov_phi)
                {
                    return true;
                }
            }
        }
        false
    };
    let is_unguarded_or_inline_entry = |val: Value| -> bool {
        let Some(&ds) = ir.def_inst.get(&val) else {
            return true;
        };
        let di = ir.inst(ds);
        if di.name() != "v_mov_b32" {
            return true;
        }
        let Fields::Valu(dv) = &di.fields else {
            return false;
        };
        if !is_plain_valu(dv) {
            return false;
        }
        let g = st.guards[ds.0][ds.1];
        is_cb_entry_guard(ds, di, g) || is_dominating_search_guard(ds, di, g)
    };
    let strip_cand_mov = |mut v: Value| -> Value {
        for _ in 0..8 {
            let Some(&ds) = ir.def_inst.get(&v) else {
                break;
            };
            let di = ir.inst(ds);
            let Fields::Valu(dv) = &di.fields else {
                break;
            };
            if di.name() != "v_mov_b32"
                || dv.src.len() != 1
                || !is_plain_valu(dv)
                || !is_cb_entry_guard(ds, di, st.guards[ds.0][ds.1])
            {
                break;
            }
            let Some(next) = read_op(di, &dv.src[0]) else {
                break;
            };
            v = next;
        }
        v
    };
    let cand_kind_of = |x: Value| -> Option<u8> {
        let xs = strip_cand_mov(x);
        let plain_set_match = |set: &HashSet<Value>| -> bool {
            is_unguarded_or_inline_entry(x)
                && is_unguarded_or_inline_entry(xs)
                && !is_cb_or_merge_phi(x)
                && !is_cb_or_merge_phi(xs)
                && (set.contains(&x) || set.contains(&xs))
        };
        if x == v_t || xs == v_t {
            Some(0)
        } else if plain_set_match(&leaf.cur_tri_vals) {
            Some(1)
        } else if plain_set_match(&leaf.cur_inst_vals) {
            Some(2)
        } else if cand_u.is_some_and(|u| x == u || xs == u) {
            Some(3)
        } else if cand_v.is_some_and(|vv| x == vv || xs == vv) {
            Some(4)
        } else if cand_ff.is_some_and(|ff| x == ff || xs == ff) {
            Some(5)
        } else {
            None
        }
    };

    let tmax_old = tmax_in_tri.or(tmax_phi).unwrap_or(v_t);
    let traces_plain_old_val = |start: Value, matches_leaf: &dyn Fn(Value) -> bool| -> bool {
        let mut visited = HashSet::new();
        let mut work = vec![start];
        let mut saw_root = false;
        while let Some(v) = work.pop() {
            let v = strip_plain_mov(ir, st, v);
            if !visited.insert(v) {
                continue;
            }
            if visited.len() > 64 {
                return false;
            }
            if matches_leaf(v) {
                saw_root = true;
                continue;
            }
            if let Some(&(b, pi)) = ir.def_phi.get(&v)
                && b != header
                && loop_blocks.contains(&b)
            {
                let blk = &p.blocks[b];
                let phi = &blk.phis[pi];
                let mut pushed = false;
                if cb_block_set.contains(&b) || (is_blocks_cb && b == tri_merge_block) {
                    for &arg in &phi.args {
                        if strip_plain_mov(ir, st, arg) != v {
                            work.push(arg);
                            pushed = true;
                        }
                    }
                } else {
                    for (&pred, &arg) in blk.preds.iter().zip(&phi.args) {
                        if ir.rpo[pred] < ir.rpo[b] && strip_plain_mov(ir, st, arg) != v {
                            work.push(arg);
                            pushed = true;
                        }
                    }
                }
                if !pushed {
                    return false;
                }
                continue;
            }
            return false;
        }
        saw_root
    };
    let is_old_val = |start: Value, phi_v: Value, k: u8| -> bool {
        traces_plain_old_val(start, &|v| {
            v == phi_v
                || (k == 0
                    && tmax_phi == Some(phi_v)
                    && (v == tmax_old || v == strip_plain_mov(ir, st, tmax_old)))
        })
    };
    let is_old_state_val = |start: Value| -> bool {
        traces_plain_old_val(start, &|v| {
            ir.def_phi
                .get(&v)
                .is_some_and(|&(b, _)| b == header && feeds_latch_state_check(ir, st, v, loop_blocks))
        })
    };
    let is_valid_opaque_state = |ov: Value| -> bool {
        let sov = strip_plain_mov(ir, st, ov);
        plain_const_val(ir, st, ov) == Some(3)
            || is_old_state_val(ov)
            || (opaque_sets_state_zero
                && (plain_const_val(ir, st, ov) == Some(0)
                    || opaque_state_writes.contains(&ov)
                    || opaque_state_writes.contains(&sov)))
    };
    let is_plain_cand_kind = |mut cur: Value, k: u8| -> bool {
        let mut seen = HashSet::new();
        for _ in 0..16 {
            if !seen.insert(cur) {
                return false;
            }
            if ir
                .def_inst
                .get(&cur)
                .is_some_and(|s| cb_site_set.contains(s) || st.guards[s.0][s.1].is_some())
                || is_cb_or_merge_phi(cur)
            {
                return false;
            }
            let matched = match k {
                0 => cur == v_t,
                1 => leaf.cur_tri_vals.contains(&cur),
                2 => leaf.cur_inst_vals.contains(&cur),
                3 => cand_u == Some(cur),
                4 => cand_v == Some(cur),
                5 => cand_ff == Some(cur),
                _ => false,
            };
            if matched {
                return true;
            }
            let Some(&ds) = ir.def_inst.get(&cur) else {
                return false;
            };
            let di = ir.inst(ds);
            let Fields::Valu(dv) = &di.fields else {
                return false;
            };
            if di.name() != "v_mov_b32" || dv.src.len() != 1 || !is_plain_valu(dv) {
                return false;
            }
            let Some(next) = read_op(di, &dv.src[0]) else {
                return false;
            };
            cur = next;
        }
        false
    };
    let is_valid_opaque_hit_old = |ov: Value, phi_v: Value, k: u8| -> bool {
        if is_old_val(ov, phi_v, k) || is_plain_cand_kind(ov, k) {
            return true;
        }
        let sov = strip_plain_mov(ir, st, ov);
        if let Some(&ds) = ir.def_inst.get(&sov)
            && !cb_site_set.contains(&ds)
            && st.guards[ds.0][ds.1].is_none()
        {
            let di = ir.inst(ds);
            if di.name() == "v_cndmask_b32"
                && let Fields::Valu(dv) = &di.fields
                && dv.src.len() >= 2
                && is_plain_valu(dv)
                && let Some(a) = read_op(di, &dv.src[0])
                && let Some(b) = read_op(di, &dv.src[1])
            {
                return (is_old_val(a, phi_v, k) || is_plain_cand_kind(a, k))
                    && (is_old_val(b, phi_v, k) || is_plain_cand_kind(b, k));
            }
        }
        false
    };
    let read_old_dst = read_old_dst_val;
    let read_old_dst_inactive = |site: Site, inst: &Inst, w: Value| -> Option<Value> {
        read_old_dst_inactive_val(p, ir, st, &cb_site_set, ce, site, inst, w)
    };
    let mut cand_flags_set: HashSet<Value> = HashSet::new();
    for &root in &flags_vals_roots {
        cand_flags_set.extend(expand_plain_forward_in_loop(ir, st, root, header, loop_blocks));
    }
    let guarded_cb_mov_chain_preserves_opaque =
        |mut v: Value, check_old: &dyn Fn(Value) -> bool| -> bool {
            let mut seen = HashSet::new();
            for _ in 0..16 {
                if !seen.insert(v) {
                    return false;
                }
                let Some(&ds) = ir.def_inst.get(&v) else {
                    return true;
                };
                if !cb_site_set.contains(&ds) {
                    return true;
                }
                let di = ir.inst(ds);
                if !cb_exec_within_entry(di)
                    || (st.guards[ds.0][ds.1].is_some()
                        && !read_old_dst_inactive(ds, di, v).is_some_and(check_old))
                {
                    return false;
                }
                let Fields::Valu(dv) = &di.fields else {
                    return true;
                };
                if di.name() != "v_mov_b32" {
                    return true;
                }
                if dv.src.len() != 1 || !is_plain_valu(dv) {
                    return false;
                }
                let Some(next) = read_op(di, &dv.src[0]) else {
                    return true;
                };
                v = next;
            }
            false
        };
    let mut raw_synthetic_vals: HashSet<Value> = HashSet::new();
    raw_synthetic_vals.extend(leaf.cur_tri_vals.iter().copied());
    raw_synthetic_vals.extend(leaf.cur_inst_vals.iter().copied());
    raw_synthetic_vals.extend(cand_flags_set.iter().copied());
    raw_synthetic_vals.insert(inv_d);
    let mut real_cand_vals: HashSet<Value> = HashSet::from([v_t]);
    real_cand_vals.extend([cand_u, cand_v, cand_ff].into_iter().flatten());
    let cb_val_routes_raw_bvh_ptr = |start: Value, start_blk: Option<usize>| -> bool {
        cb_val_routes_synthetic(
            ir,
            st,
            &cb_site_set,
            &cb_block_set,
            is_blocks_cb,
            tri_merge_block,
            ce,
            start,
            start_blk,
            &raw_synthetic_vals,
            &real_cand_vals,
        )
    };
    let is_callback_only_user_accumulator =
        |hp: Value, known_hit_phis: &[Option<Value>]| -> bool {
            if tmax_phi == Some(hp)
                || flags_phi == Some(hp)
                || known_hit_phis.contains(&Some(hp))
                || feeds_latch_state_check(ir, st, hp, loop_blocks)
            {
                return false;
            }
            let Some(&(hb, hpi)) = ir.def_phi.get(&hp) else {
                return false;
            };
            if hb != header || !matches!(p.blocks[hb].phis[hpi].reg, Reg::V(_)) {
                return false;
            }
            let hdr_phi = &p.blocks[hb].phis[hpi];
            let mut work = Vec::new();
            for (&pred, &arg) in p.blocks[hb].preds.iter().zip(&hdr_phi.args) {
                if loop_blocks.contains(&pred) && ir.rpo[pred] != usize::MAX {
                    work.push(arg);
                }
            }
            if work.is_empty() {
                return false;
            }
            let mut visited = HashSet::new();
            let mut saw_cb = false;
            while let Some(v) = work.pop() {
                if v == hp {
                    continue;
                }
                if !visited.insert(v) {
                    continue;
                }
                if visited.len() > 256 {
                    return false;
                }
                if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
                    if !loop_blocks.contains(&pb) || pb == header {
                        return false;
                    }
                    if is_blocks_cb && pb == tri_merge_block {
                        for (&pred, &arg) in
                            p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args)
                        {
                            if ir.rpo[pred] == usize::MAX {
                                continue;
                            }
                            if cb_block_set.contains(&pred) {
                                if cb_val_routes_raw_bvh_ptr(arg, Some(pred)) {
                                    return false;
                                }
                                // In Case 1b (`without_execz_skips`), `!ce` (opaque) lanes flow
                                // through `cb_blocks`: verify inactive/opaque lanes preserve `hp`.
                                if st.bools.meet(&[(st.reach[pred], true), (ce, false)]) {
                                    let Some(opaque_vals) = collect_opaque_preserved_vals(
                                        p,
                                        ir,
                                        st,
                                        &cb_site_set,
                                        &cb_block_set,
                                        is_blocks_cb,
                                        ce,
                                        arg,
                                    ) else {
                                        return false;
                                    };
                                    work.extend(opaque_vals);
                                }
                                saw_cb = true;
                            } else {
                                work.push(arg);
                            }
                        }
                        continue;
                    }
                    if is_blocks_cb && cb_block_set.contains(&pb) {
                        return false;
                    }
                    for (&pred, &arg) in
                        p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args)
                    {
                        if ir.rpo[pred] == usize::MAX || !loop_blocks.contains(&pred) {
                            continue;
                        }
                        work.push(arg);
                    }
                    continue;
                }
                if let Some(&ds) = ir.def_inst.get(&v) {
                    if cb_site_set.contains(&ds) {
                        if cb_val_routes_raw_bvh_ptr(v, Some(ds.0)) {
                            return false;
                        }
                        if is_blocks_cb {
                            if !cb_dominates_merge(ds.0) {
                                return false;
                            }
                            // Only sound without a `tri_merge_block` PHI if every reachable pred
                            // of `tri_merge_block` is inside `cb_block_set` (no opaque skip edge).
                            if p.blocks[tri_merge_block].preds.iter().any(|&pr| {
                                ir.rpo[pr] != usize::MAX && !cb_block_set.contains(&pr)
                            }) {
                                return false;
                            }
                            let Some(opaque_vals) = collect_opaque_preserved_vals(
                                p,
                                ir,
                                st,
                                &cb_site_set,
                                &cb_block_set,
                                is_blocks_cb,
                                ce,
                                v,
                            ) else {
                                return false;
                            };
                            work.extend(opaque_vals);
                            saw_cb = true;
                            continue;
                        }
                        // Inline callback: inactive (opaque) lanes preserve `read_old_dst_inactive`.
                        if st.guards[ds.0][ds.1].is_none() {
                            return false;
                        }
                        let Some(opaque_vals) = collect_opaque_preserved_vals(
                            p,
                            ir,
                            st,
                            &cb_site_set,
                            &cb_block_set,
                            is_blocks_cb,
                            ce,
                            v,
                        ) else {
                            return false;
                        };
                        saw_cb = true;
                        work.extend(opaque_vals);
                        continue;
                    }
                    if !loop_blocks.contains(&ds.0)
                        || (is_blocks_cb && cb_block_set.contains(&ds.0))
                        || st.guards[ds.0][ds.1].is_some()
                    {
                        return false;
                    }
                    let di = ir.inst(ds);
                    let Fields::Valu(dv) = &di.fields else {
                        return false;
                    };
                    if di.name() != "v_mov_b32" || dv.src.len() != 1 || !is_plain_valu(dv) {
                        return false;
                    }
                    let Some(sv) = read_op(di, &dv.src[0]) else {
                        return false;
                    };
                    work.push(sv);
                    continue;
                }
                return false;
            }
            saw_cb
        };
    let cb_val_reaches = |start: Value, check_zero_state: bool| -> bool {
        let mut visited = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !visited.insert(v) {
                continue;
            }
            if visited.len() > 128 {
                return true;
            }
            if st.masks.contains_key(&v) || st.highs.contains_key(&v) {
                continue;
            }
            if !check_zero_state && (cand_kind_of(v).is_some() || cand_kind_of(ir.strip_mov(v)).is_some()) {
                return true;
            }
            if check_zero_state
                && (plain_const_val(ir, st, v) == Some(0) || ir.const_val(v) == Some(0))
            {
                return true;
            }
            if let Some(&(b, pi)) = ir.def_phi.get(&v) {
                if cb_block_set.contains(&b) || (is_blocks_cb && b == tri_merge_block) {
                    for &arg in &p.blocks[b].phis[pi].args {
                        work.push(arg);
                    }
                }
                continue;
            }
            if let Some(&site) = ir.def_inst.get(&v)
                && cb_block_set.contains(&site.0)
            {
                let inst = ir.inst(site);
                if check_zero_state {
                    let has_inline_zero = match &inst.fields {
                        Fields::Valu(val) => val.src.iter().any(|op| const_u32(op) == Some(0)),
                        Fields::Sop { src, .. } => src.iter().any(|op| const_u32(op) == Some(0)),
                        _ => false,
                    };
                    if has_inline_zero {
                        return true;
                    }
                }
                for &(r, rv) in &inst.reads {
                    if is_explicit_read(inst, r) && !is_lane_mask_only_read(st, inst, r, rv) {
                        work.push(rv);
                    }
                }
            }
        }
        false
    };

    let mut abort_on_commit = false;
    let mut committed_tri_old = None;
    let mut committed_inst_old = None;
    let mut committed_u_old = None;
    let mut committed_v_old = None;
    let mut committed_ff_old = None;

    let mut merge_commit_decision: Option<CommitDecision> = None;
    let mut mask_commit_decision: Option<CommitDecision> = None;
    let mut guard_commit_decision: Option<CommitDecision> = None;
    let mut validated_merge_phis: HashSet<(Value, Value)> = HashSet::new();
    let mut validated_merge_phi_entries: HashSet<(Value, u8, Value)> = HashSet::new();
    let mut validated_state_merge_phis: HashSet<Value> = HashSet::new();

    let check_tri_merge_exec_reach =
        |site: Site, site_inst: &Inst, require_unguarded: bool| -> Result<(), String> {
            let site_exec = exec_mask_of(
                site_inst.read(Reg::S(crate::ir::EXEC)),
                site_inst.read(Reg::S(crate::ir::EXEC + 1)),
            );
            let exec_phi_unrestored = is_blocks_cb
                && site_inst.read(Reg::S(crate::ir::EXEC)).is_some_and(|elo| {
                    ir.def_phi.get(&elo).is_some_and(|&(b, pi)| {
                        if b != tri_merge_block {
                            return false;
                        }
                        let hi_phi = if p.wave64 {
                            site_inst
                                .read(Reg::S(crate::ir::EXEC + 1))
                                .and_then(|ehi| ir.def_phi.get(&ehi).copied())
                                .filter(|&(hb, _)| hb == tri_merge_block)
                                .map(|(_, hpi)| &p.blocks[tri_merge_block].phis[hpi])
                        } else {
                            None
                        };
                        p.blocks[b].phis[pi].args.iter().enumerate().any(|(idx, &lo_arg)| {
                            let hi_arg = hi_phi.and_then(|hp| hp.args.get(idx).copied());
                            let m = exec_mask_of(Some(lo_arg), hi_arg);
                            m != search_exec && m != Some(st.reach[search_blk])
                        })
                    })
                });
            if exec_phi_unrestored {
                return Err("tri_merge_block move reach differs from search_blk".to_owned());
            }
            let mut reach_meets = crate::structure::Meets::default();
            let exec_restored = site_exec.is_some_and(|se| {
                se == st.reach[search_blk]
                    || Some(se) == search_exec
                    || !st.bools.meet_seen(
                        &[(st.reach[search_blk], true), (se, false)],
                        &mut reach_meets,
                    )
            });
            if require_unguarded && (st.guards[site.0][site.1].is_some() || !exec_restored) {
                return Err(
                    "post-merge commit forwarding move is guarded or narrowed".to_owned(),
                );
            }
            if st.reach[site.0] != st.reach[search_blk] {
                let reach_subset = !st.bools.meet_seen(
                    &[(st.reach[site.0], true), (st.reach[search_blk], false)],
                    &mut reach_meets,
                );
                let both_paths_reach = is_blocks_cb
                    && cb_active_bool.is_some_and(|cb_g| {
                        st.bools.meet_seen(
                            &[(st.reach[search_blk], true), (cb_g, false), (st.reach[site.0], true)],
                            &mut reach_meets,
                        ) && st.bools.meet_seen(
                            &[(st.reach[search_blk], true), (cb_g, true), (st.reach[site.0], true)],
                            &mut reach_meets,
                        )
                    });
                if !(reach_subset
                    && st.guards[site.0][site.1].is_none()
                    && exec_restored
                    && both_paths_reach)
                {
                    return Err("tri_merge_block move reach differs from search_blk".to_owned());
                }
            }
            Ok(())
        };

    let post_merge_reachable =
        compute_post_merge_reachable(p, ir, header, tri_merge_block, loop_blocks);

    let verify_post_merge_flow_unconditional =
        |start_val: Value, target: Option<(Value, Option<u8>)>| -> Result<(), String> {
            let target_hp = target.map(|(hp, _)| hp);
            let feeds_target = |v: Value| -> bool {
                match target_hp {
                    Some(hp) => {
                        v == hp
                            || find_updated_header_phis(ir, st, v, header, loop_blocks)
                                .contains(&hp)
                    }
                    None => feeds_latch_state_check(ir, st, v, loop_blocks),
                }
            };
            let mut chain_vals = HashSet::new();
            let mut phi_nodes = Vec::new();
            let mut reached_target = false;
            let start_in_cb = ir
                .def_inst
                .get(&start_val)
                .is_some_and(|s| cb_site_set.contains(s))
                || ir
                    .def_phi
                    .get(&start_val)
                    .is_some_and(|&(b, _)| cb_block_set.contains(&b) && b != tri_merge_block);
            let mut work = vec![(start_val, start_in_cb)];
            while let Some((v, in_cb_phase)) = work.pop() {
                if !chain_vals.insert(v) {
                    continue;
                }
                if chain_vals.len() > 256 {
                    return Err("post-merge commit flow exceeded traversal limit".to_owned());
                }
                if target_hp == Some(v) {
                    reached_target = true;
                    continue;
                }
                if let Some(uses) = ir.inst_uses.get(&v) {
                    for &u in uses {
                        if !loop_blocks.contains(&u.0) {
                            continue;
                        }
                        let in_cb = cb_site_set.contains(&u);
                        if in_cb && !in_cb_phase {
                            // Already past `tri_merge_block`; an instruction inside `cb_site_set`
                            // can only be reached via an inner-loop back-edge (next iteration).
                            continue;
                        }
                        if !in_cb && u.0 == tri_merge_block && u.1 < merge_start {
                            continue;
                        }
                        let ui = ir.inst(u);
                        if !in_cb
                            && target_hp.is_none()
                            && matches!(ui.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32")
                            && matches!(&ui.fields, Fields::Valu(uval)
                                if uval.src.len() >= 2
                                    && const_u32(&uval.src[0]) == Some(3)
                                    && read_op(ui, &uval.src[1]) == Some(v))
                        {
                            reached_target = true;
                            continue;
                        }
                        let Some(nw) = primary_write(ui) else { continue };
                        if chain_vals.contains(&nw) || !feeds_target(nw) {
                            continue;
                        }
                        let is_plain = matches!(
                            &ui.fields,
                            Fields::Valu(val)
                                if ui.name() == "v_mov_b32"
                                    && val.src.len() == 1
                                    && is_plain_valu(val)
                                    && read_op(ui, &val.src[0]) == Some(v)
                        );
                        let is_state_target = match target {
                            None => true,
                            Some((hp, None)) => {
                                tmax_phi != Some(hp)
                                    && feeds_latch_state_check(ir, st, hp, loop_blocks)
                            }
                            Some((_, Some(_))) => false,
                        };
                        let is_iter_cap = !is_plain
                            && is_state_target
                            && !in_cb
                            && u.0 != tri_merge_block
                            && is_iter_overflow_state_cndmask(
                                ir,
                                st,
                                u,
                                ui,
                                v,
                                loop_blocks,
                                &cb_site_set,
                            );
                        if !is_plain && !is_iter_cap {
                            return Err(
                                "post-merge commit flow uses conditional or modified move"
                                    .to_owned(),
                            );
                        }
                        if in_cb {
                            if !is_cb_entry_guard(u, ui, st.guards[u.0][u.1])
                                || (is_blocks_cb && !cb_dominates_merge(u.0))
                            {
                                return Err(
                                    "in-callback commit forwarding move is guarded or non-dominating"
                                        .to_owned(),
                                );
                            }
                            if st.guards[u.0][u.1].is_some() {
                                let old_ok = match target {
                                    None => read_old_dst_inactive(u, ui, nw)
                                        .is_some_and(is_valid_opaque_state),
                                    Some((hp, Some(k))) => read_old_dst_inactive(u, ui, nw)
                                        .is_some_and(|ov| is_valid_opaque_hit_old(ov, hp, k)),
                                    Some((_, None)) => false,
                                };
                                if !old_ok {
                                    return Err(
                                        "guarded in-callback commit forwarding move does not preserve opaque value"
                                            .to_owned(),
                                    );
                                }
                            }
                        } else if u.0 == tri_merge_block {
                            check_tri_merge_exec_reach(u, ui, true)?;
                        } else {
                            let mut m = crate::structure::Meets::default();
                            let site_exec = exec_mask_of(
                                ui.read(Reg::S(crate::ir::EXEC)),
                                ui.read(Reg::S(crate::ir::EXEC + 1)),
                            );
                            let exec_ok = match site_exec {
                                Some(se) => {
                                    se == st.reach[search_blk]
                                        || Some(se) == search_exec
                                        || !st.bools.meet_seen(
                                            &[(st.reach[search_blk], true), (se, false)],
                                            &mut m,
                                        )
                                }
                                None => {
                                    let exec_reg_matches = |reg: Reg| {
                                        ui.read(reg).is_some_and(|ev0| {
                                            let target_e = ni_inst
                                                .read(reg)
                                                .map(|x| strip_plain_mov(ir, st, x));
                                            let mut seen = HashSet::new();
                                            let mut ework = vec![ev0];
                                            let mut all_ok = true;
                                            while let Some(ev) = ework.pop() {
                                                let ev = strip_plain_mov(ir, st, ev);
                                                if !seen.insert(ev) {
                                                    continue;
                                                }
                                                if Some(ev) == target_e {
                                                    continue;
                                                }
                                                if let Some(&(pb, pi)) = ir.def_phi.get(&ev) {
                                                    for &arg in &p.blocks[pb].phis[pi].args {
                                                        ework.push(arg);
                                                    }
                                                } else {
                                                    all_ok = false;
                                                    break;
                                                }
                                            }
                                            all_ok
                                        })
                                    };
                                    search_exec.is_none()
                                        && exec_reg_matches(Reg::S(crate::ir::EXEC))
                                        && (!p.wave64
                                            || exec_reg_matches(Reg::S(crate::ir::EXEC + 1)))
                                }
                            };
                            if st.guards[u.0][u.1].is_some() || !exec_ok {
                                return Err(
                                    "post-merge commit forwarding move is guarded or narrowed"
                                        .to_owned(),
                                );
                            }
                        }
                        work.push((nw, in_cb));
                    }
                }
                if let Some(puses) = ir.phi_uses.get(&v) {
                    for &(pb, pi) in puses {
                        if !loop_blocks.contains(&pb) {
                            continue;
                        }
                        if !in_cb_phase && (cb_block_set.contains(&pb) || pb == tri_merge_block) {
                            continue;
                        }
                        let pv = p.blocks[pb].phis[pi].value;
                        if !feeds_target(pv) {
                            continue;
                        }
                        if pb == header {
                            if target_hp == Some(pv) {
                                reached_target = true;
                            }
                            phi_nodes.push((pb, pi));
                            continue;
                        }
                        let next_in_cb = in_cb_phase
                            && cb_block_set.contains(&pb)
                            && pb != tri_merge_block;
                        phi_nodes.push((pb, pi));
                        work.push((pv, next_in_cb));
                    }
                }
            }
            for (pb, pi) in phi_nodes {
                for (&pred, &arg) in p.blocks[pb].preds.iter().zip(&p.blocks[pb].phis[pi].args) {
                    if ir.rpo[pred] == usize::MAX || !loop_blocks.contains(&pred) {
                        continue;
                    }
                    let must_carry = if cb_block_set.contains(&pb) {
                        cb_block_set.contains(&pred)
                    } else if is_blocks_cb && pb == tri_merge_block {
                        cb_block_set.contains(&pred) || post_merge_reachable.contains(&pred)
                    } else {
                        post_merge_reachable.contains(&pred)
                    };
                    if must_carry && !chain_vals.contains(&arg) {
                        return Err("post-merge branch skips committed update".to_owned());
                    }
                }
            }
            if !reached_target {
                return Err(
                    "commit update does not reach target header PHI or latch state check"
                        .to_owned(),
                );
            }
            Ok(())
        };

    // Pattern A (`CallbackKind::Blocks`): branched commit/skip paths joining at `tri_merge_block` PHIs.
    if let CallbackKind::Blocks { merge_block, .. } = &cb_kind {
        let cb_preds: Vec<(usize, usize)> = p.blocks[*merge_block]
            .preds
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, pr)| cb_block_set.contains(&pr))
            .collect();
        if cb_preds.len() >= 2 {
            let mut agreed_commit_preds: Option<Vec<usize>> = None;
            for phi in &p.blocks[*merge_block].phis {
                if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    continue;
                }
                let updated_hps: Vec<Value> = if val_has_explicit_read(ir, st, phi.value) {
                    find_updated_header_phis(ir, st, phi.value, header, loop_blocks)
                        .into_iter()
                        .filter(|&hp| tmax_phi == Some(hp) || val_has_explicit_read(ir, st, hp))
                        .collect()
                } else {
                    Vec::new()
                };
                let is_state_phi = feeds_latch_state_check(ir, st, phi.value, loop_blocks);
                if updated_hps.is_empty() && !is_state_phi {
                    continue;
                }

                // Check if this PHI separates candidate vs old committed (or 0 vs 3 state).
                let mut phi_kind: Option<u8> = None;
                let mut is_abort_phi = false;
                let mut commits = Vec::new();
                let mut skips = Vec::new();
                let mut old_repr = None;
                let mut invalid = false;

                for &(arg_idx, pred_b) in &cb_preds {
                    let arg = phi.args[arg_idx];
                    if is_state_phi {
                        if plain_const_val(ir, st, arg) == Some(0) {
                            is_abort_phi = true;
                            commits.push(pred_b);
                        } else if plain_const_val(ir, st, arg) == Some(3) || is_old_state_val(arg) {
                            is_abort_phi = true;
                            skips.push(pred_b);
                        } else {
                            invalid = true;
                        }
                        continue;
                    }
                    if let Some(k) = cand_kind_of(arg) {
                        for &hp in &updated_hps {
                            if !guarded_cb_mov_chain_preserves_opaque(arg, &|ov| {
                                is_valid_opaque_hit_old(ov, hp, k)
                            }) {
                                return Err(
                                    "guarded callback arm in tri_merge_block PHI does not preserve opaque value"
                                        .to_owned(),
                                );
                            }
                        }
                        if let Some(prev_k) = phi_kind
                            && prev_k != k
                        {
                            invalid = true;
                        } else {
                            phi_kind = Some(k);
                            commits.push(pred_b);
                        }
                    } else if !updated_hps.is_empty()
                        && updated_hps.iter().all(|&hp| {
                            is_old_val(arg, hp, if tmax_phi == Some(hp) { 0 } else { 1 })
                        })
                    {
                        old_repr.get_or_insert(arg);
                        skips.push(pred_b);
                    } else {
                        invalid = true;
                    }
                }
                if invalid || (commits.is_empty() && skips.is_empty()) || commits.is_empty() {
                    if invalid && !commits.is_empty() {
                        return Err("inconsistent merge PHI edges inside non-opaque callback".to_owned());
                    }
                    continue;
                }
                if is_abort_phi && !commits.is_empty() {
                    for (&pred, &arg) in p.blocks[*merge_block].preds.iter().zip(&phi.args) {
                        if !cb_block_set.contains(&pred) && !is_valid_opaque_state(arg) {
                            return Err(
                                "unrecognized abort state flow through tri_merge_block PHI"
                                    .to_owned(),
                            );
                        }
                    }
                    abort_on_commit = true;
                }
                if let Some(k) = phi_kind {
                    for &hp in &updated_hps {
                        for (&pred, &arg) in p.blocks[*merge_block].preds.iter().zip(&phi.args) {
                            if !cb_block_set.contains(&pred)
                                && !is_valid_opaque_hit_old(arg, hp, k)
                            {
                                return Err(
                                    "unrecognized non-callback arm in tri_merge_block PHI"
                                        .to_owned(),
                                );
                            }
                        }
                        match k {
                            0 if tmax_phi != Some(hp) => {
                                return Err(
                                    "callback merge PHI routes cand_t to non-tmax PHI".to_owned(),
                                );
                            }
                            0 => {}
                            1..=5 if tmax_phi == Some(hp) => {
                                return Err(
                                    "callback merge PHI routes non-t candidate attribute to tmax PHI"
                                        .to_owned(),
                                );
                            }
                            1 => {
                                hit_tri_phi = Some(hp);
                                if let Some(ov) = old_repr {
                                    committed_tri_old = Some(ov);
                                }
                            }
                            2 => {
                                hit_inst_phi = Some(hp);
                                if let Some(ov) = old_repr {
                                    committed_inst_old = Some(ov);
                                }
                            }
                            3 => {
                                hit_u_phi = Some(hp);
                                if let Some(ov) = old_repr {
                                    committed_u_old = Some(ov);
                                }
                            }
                            4 => {
                                hit_v_phi = Some(hp);
                                if let Some(ov) = old_repr {
                                    committed_v_old = Some(ov);
                                }
                            }
                            5 => {
                                hit_ff_phi = Some(hp);
                                if let Some(ov) = old_repr {
                                    committed_ff_old = Some(ov);
                                }
                            }
                            _ => {
                                return Err(
                                    "unrecognized candidate kind in callback merge PHI".to_owned(),
                                );
                            }
                        }
                        validated_merge_phi_entries.insert((phi.value, k, hp));
                    }
                }

                for &hp in &updated_hps {
                    verify_post_merge_flow_unconditional(phi.value, Some((hp, phi_kind)))?;
                    validated_merge_phis.insert((phi.value, hp));
                }
                if is_abort_phi {
                    verify_post_merge_flow_unconditional(phi.value, None)?;
                    validated_state_merge_phis.insert(phi.value);
                }
                commits.sort_unstable();
                match &agreed_commit_preds {
                    None => agreed_commit_preds = Some(commits),
                    Some(prev) if *prev == commits => {}
                    Some(_) => {
                        return Err("mismatched commit edge sets across merge PHIs in callback".to_owned());
                    }
                }
            }
            if let Some(commit_preds) = agreed_commit_preds {
                merge_commit_decision = Some(if commit_preds.len() == cb_preds.len() {
                    CommitDecision::Always
                } else {
                    CommitDecision::MergeEdges { commit_preds }
                });
            }
        }
    }

    // Pattern B: `v_cndmask_b32` selecting candidate hit state vs old committed (or 0 vs 3 abort state).
    let mut selected_mask: Option<(Value, bool)> = None;
    let mut pattern_b_cndmasks: HashSet<(Value, u8, Value)> = HashSet::new();
    let mut pattern_b_state_cndmasks: HashSet<Value> = HashSet::new();
    let pattern_b_guard_ok = |s: Site, g: Option<Bool>| -> bool {
        if cb_site_set.contains(&s) {
            cb_exec_within_entry(ir.inst(s))
                && (g.is_none() || g == inline_entry_guard || (is_blocks_cb && g == Some(ce)))
        } else {
            g.is_none()
        }
    };
    for &site in cb_inst_sites.iter().rev() {
        let inst = ir.inst(site);
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else {
            continue;
        };
        if v.src.len() < 3 {
            continue;
        }
        let Some(w) = primary_write(inst) else { continue };
        let s0 = read_op(inst, &v.src[0]);
        let s1 = read_op(inst, &v.src[1]);
        let Some(mask_val) = read_op(inst, &v.src[2]) else { continue };

        // Check `0 vs 3/old_state` state update feeding latch check (note: constant operands have `read_op == None`!).
        let c0 = const_u32(&v.src[0])
            .or_else(|| s0.and_then(|x| plain_const_val_with(ir, st, x, pattern_b_guard_ok)));
        let c1 = const_u32(&v.src[1])
            .or_else(|| s1.and_then(|x| plain_const_val_with(ir, st, x, pattern_b_guard_ok)));
        let k0_old = c0 == Some(3) || s0.is_some_and(is_old_state_val);
        let k1_old = c1 == Some(3) || s1.is_some_and(is_old_state_val);
        let z0_k3 = c0 == Some(0) && k1_old;
        let z3_k0 = k0_old && c1 == Some(0);
        if (z0_k3 || z3_k0) && feeds_latch_state_check(ir, st, w, loop_blocks) {
            if !is_plain_valu(v) || !pattern_b_guard_ok(site, st.guards[site.0][site.1]) {
                return Err("unsupported guarded or modified callback state cndmask".to_owned());
            }
            if st.guards[site.0][site.1].is_some()
                && !read_old_dst_inactive(site, inst, w).is_some_and(is_valid_opaque_state)
            {
                return Err(
                    "guarded callback state cndmask does not preserve opaque traversal state"
                        .to_owned(),
                );
            }
            let invert = z0_k3;
            if !cb_dominates_merge(site.0)
                || !val_dominates_cb_commit(mask_val)
                || !st.masks.get(&mask_val).is_some_and(|&mb| bool_dominates_cb_commit(mb))
            {
                return Err("callback state cndmask/mask does not dominate commit point".to_owned());
            }
            match selected_mask {
                None => selected_mask = Some((mask_val, invert)),
                Some((pm, pi))
                    if strip_plain_mov(ir, st, pm) == strip_plain_mov(ir, st, mask_val)
                        && pi == invert => {}
                Some(_) => {
                    return Err("conflicting commit masks across callback cndmasks".to_owned());
                }
            }
            verify_post_merge_flow_unconditional(w, None)?;
            pattern_b_state_cndmasks.insert(w);
            abort_on_commit = true;
            continue;
        }

        // Check candidate attribute vs old committed value feeding a header PHI.
        let k0 = s0.and_then(cand_kind_of);
        let k1 = s1.and_then(cand_kind_of);
        if k0.is_none() && k1.is_none() {
            continue;
        }
        let target_phis = find_updated_header_phis(ir, st, w, header, loop_blocks);
        let relevant_targets: Vec<Value> = target_phis
            .iter()
            .copied()
            .filter(|&hp| tmax_phi == Some(hp) || val_has_explicit_read(ir, st, hp))
            .collect();
        let known_hit_phis = [hit_tri_phi, hit_inst_phi, hit_u_phi, hit_v_phi, hit_ff_phi];
        let reaches_any_phi = |start_v: Value, targets: &[Value]| -> bool {
            if targets.is_empty() {
                return false;
            }
            let mut seen = HashSet::new();
            let mut work = vec![start_v];
            while let Some(v) = work.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if seen.len() > 256 {
                    return true;
                }
                if let Some(puses) = ir.phi_uses.get(&v) {
                    for &(pb, pi) in puses {
                        let pv = p.blocks[pb].phis[pi].value;
                        if pb == header {
                            if targets.contains(&pv) {
                                return true;
                            }
                            continue;
                        }
                        if loop_blocks.contains(&pb) {
                            work.push(pv);
                        }
                    }
                }
                if let Some(uses) = ir.inst_uses.get(&v) {
                    for &u in uses {
                        if !loop_blocks.contains(&u.0) {
                            continue;
                        }
                        let ui = ir.inst(u);
                        for &(r, nw) in &ui.writes {
                            if !matches!(r, Reg::V(_))
                                || st.masks.contains_key(&nw)
                                || st.highs.contains_key(&nw)
                            {
                                continue;
                            }
                            let explicit = ui.reads.iter().any(|&(rr, rv)| {
                                rv == v
                                    && is_explicit_read(ui, rr)
                                    && !is_lane_mask_only_read(st, ui, rr, rv)
                            });
                            let preserved_old_dst = !explicit
                                && (st.guards[u.0][u.1].is_some()
                                    || !unconditionally_overwrites_vgpr_32_shape(ui))
                                && ui.read(r) == Some(v);
                            if explicit || preserved_old_dst {
                                work.push(nw);
                            }
                        }
                    }
                }
            }
            false
        };
        let is_cand_t_only_cndmask =
            matches!((k0, k1), (Some(0), None) | (None, Some(0)) | (Some(0), Some(0)));
        // User callback accumulator updates selecting `cand_t` (e.g. `if (cond) accT = cand_t;`)
        // into a proven callback-only non-`tmax` header PHI are executed verbatim by `emit_rq`
        // rather than converted into `CommitNonOpaqueTriangleHit()`.
        if is_cand_t_only_cndmask
            && !relevant_targets.is_empty()
            && relevant_targets
                .iter()
                .all(|&hp| is_callback_only_user_accumulator(hp, &known_hit_phis))
            && !tmax_phi.is_some_and(|tp| reaches_any_phi(w, &[tp]))
            && !feeds_latch_state_check(ir, st, w, loop_blocks)
        {
            continue;
        }
        if is_cand_t_only_cndmask
            && relevant_targets.is_empty()
            && (!is_plain_valu(v) || !pattern_b_guard_ok(site, st.guards[site.0][site.1]))
            && !tmax_phi.is_some_and(|tp| reaches_any_phi(w, &[tp]))
            && !feeds_latch_state_check(ir, st, w, loop_blocks)
        {
            let old_s = match (k0, k1, s0, s1) {
                (None, Some(0), Some(os), _) | (Some(0), None, _, Some(os)) => Some(os),
                _ => None,
            };
            let old_ok = old_s
                .and_then(|os| ir.trace_to_header_phi(os, header, loop_blocks))
                .is_none_or(|ohp| {
                    is_callback_only_user_accumulator(ohp, &known_hit_phis)
                        || !reaches_any_phi(w, &[ohp])
                });
            if old_ok {
                continue;
            }
        }
        if !is_plain_valu(v) || !pattern_b_guard_ok(site, st.guards[site.0][site.1]) {
            return Err("unsupported guarded or modified callback commit cndmask".to_owned());
        }
        let (cand_k, old_v, invert) = match (k0, k1, s0, s1) {
            (None, Some(k), Some(old_s), _) => (k, old_s, false),
            (Some(k), None, _, Some(old_s)) => (k, old_s, true),
            _ => {
                if !relevant_targets.is_empty() {
                    return Err(
                        "callback commit cndmask has invalid non-candidate operand".to_owned(),
                    );
                }
                continue;
            }
        };
        if relevant_targets.is_empty() {
            // If `w` does not directly update a header PHI via plain mov/cndmask,
            // verify it does not still flow into `old_v`'s header PHI (or `tmax_phi`)
            // through an unsupported op (e.g. `v_min_f32 v3, w, v_cap`).
            let old_hdr_phi = ir
                .trace_to_header_phi(old_v, header, loop_blocks)
                .or_else(|| (cand_k == 0).then_some(tmax_phi).flatten());
            let mut expected_hps = Vec::new();
            if let Some(hp) = old_hdr_phi
                && !(cand_k == 0 && is_callback_only_user_accumulator(hp, &known_hit_phis))
            {
                expected_hps.push(hp);
            }
            if let Some(tp) = tmax_phi
                && !expected_hps.contains(&tp)
            {
                expected_hps.push(tp);
            }
            if reaches_any_phi(w, &expected_hps) {
                return Err(
                    "callback commit cndmask flows through unsupported op to header PHI"
                        .to_owned(),
                );
            }
            continue;
        }
        for phi_v in relevant_targets {
            let valid_phi = if cand_k == 0 {
                tmax_phi == Some(phi_v) && is_old_val(old_v, phi_v, cand_k)
            } else {
                tmax_phi != Some(phi_v) && is_old_val(old_v, phi_v, cand_k)
            };
            if !valid_phi {
                return Err(
                    "callback commit cndmask has mismatched attribute kind or invalid old value"
                        .to_owned(),
                );
            }
            if !cb_dominates_merge(site.0)
                || !val_dominates_cb_commit(mask_val)
                || !st.masks.get(&mask_val).is_some_and(|&mb| bool_dominates_cb_commit(mb))
            {
                return Err("callback commit cndmask/mask does not dominate commit point".to_owned());
            }
            if st.guards[site.0][site.1].is_some()
                && !read_old_dst_inactive(site, inst, w)
                    .is_some_and(|ov| is_valid_opaque_hit_old(ov, phi_v, cand_k))
            {
                return Err(
                    "guarded callback commit cndmask does not preserve opaque committed value"
                        .to_owned(),
                );
            }
            match selected_mask {
                None => selected_mask = Some((mask_val, invert)),
                Some((pm, pi))
                    if strip_plain_mov(ir, st, pm) == strip_plain_mov(ir, st, mask_val)
                        && pi == invert => {}
                Some(_) => {
                    return Err("conflicting commit masks across callback hit attributes".to_owned());
                }
            }
            verify_post_merge_flow_unconditional(w, Some((phi_v, Some(cand_k))))?;
            pattern_b_cndmasks.insert((w, cand_k, phi_v));
            match cand_k {
                0 => {}
                1 => {
                    hit_tri_phi = Some(phi_v);
                    committed_tri_old = Some(old_v);
                }
                2 => {
                    hit_inst_phi = Some(phi_v);
                    committed_inst_old = Some(old_v);
                }
                3 => {
                    hit_u_phi = Some(phi_v);
                    committed_u_old = Some(old_v);
                }
                4 => {
                    hit_v_phi = Some(phi_v);
                    committed_v_old = Some(old_v);
                }
                5 => {
                    hit_ff_phi = Some(phi_v);
                    committed_ff_old = Some(old_v);
                }
                _ => {}
            }
        }
    }
    if let Some((mask_val, invert)) = selected_mask {
        mask_commit_decision = Some(CommitDecision::Mask { mask_val, invert });
    }

    // Pattern C: Direct `v_mov_b32` writes (inside dominating callback instructions
    // or at `tri_merge_block[merge_start..]`), tracking inner EXEC guards for `Inline`.
    let mut merge_mov_sites: Vec<Site> = Vec::new();
    for &s in &cb_inst_sites {
        if cb_dominates_merge(s.0) {
            merge_mov_sites.push(s);
        }
    }
    for j in merge_start..p.blocks[tri_merge_block].insts.len() {
        merge_mov_sites.push((tri_merge_block, j));
    }
    enum SiteDecision {
        Commit(CommitDecision),
        OpaqueOnly,
        NonDominating,
    }
    let blocks_site_decision = |site: Site| -> Result<SiteDecision, String> {
        let CallbackKind::Blocks { blocks, .. } = &cb_kind else {
            unreachable!();
        };
        let Some(&cb_head) = blocks.first() else {
            return Err("CallbackKind::Blocks has no blocks".to_owned());
        };
        if !cb_dominates_merge(site.0) {
            return Ok(SiteDecision::NonDominating);
        }
        let site_inst = ir.inst(site);
        if st.reach[site.0] != st.reach[cb_head] {
            let mut reach_meets = crate::structure::Meets::default();
            let implies_cb_head = !st.bools.meet_seen(
                &[(st.reach[site.0], true), (st.reach[cb_head], false)],
                &mut reach_meets,
            );
            let non_vacuous = st.bools.meet_seen(
                &[(st.reach[cb_head], true), (st.reach[site.0], true)],
                &mut reach_meets,
            );
            let site_exec = exec_mask_of(
                site_inst.read(Reg::S(crate::ir::EXEC)),
                site_inst.read(Reg::S(crate::ir::EXEC + 1)),
            );
            let unguarded = st.guards[site.0][site.1].is_none()
                || site_exec == Some(ce)
                || st.guards[site.0][site.1] == Some(ce);
            let exec_matches_entry = site_exec.is_some_and(|se| {
                se == ce
                    || (se == st.reach[cb_head]
                        && !st.bools.meet_seen(&[(se, true), (ce, false)], &mut reach_meets))
            });
            if implies_cb_head && non_vacuous && unguarded && exec_matches_entry {
                return Ok(SiteDecision::Commit(CommitDecision::Always));
            }
            return Err("CallbackKind::Blocks move reach differs from entry".to_owned());
        }
        if !cb_exec_within_entry(site_inst) {
            return Err(
                "CallbackKind::Blocks move EXEC exceeds non-opaque entry mask".to_owned(),
            );
        }
        match st.guards[site.0][site.1] {
            None => {
                let implies_nonop = !st.bools.meet(&[(st.reach[site.0], true), (ce, false)]);
                if implies_nonop {
                    Ok(SiteDecision::Commit(CommitDecision::Always))
                } else {
                    Err("CallbackKind::Blocks move reach does not imply non-opaque entry".to_owned())
                }
            }
            Some(gb)
                if {
                    let site_exec = exec_mask_of(
                        site_inst.read(Reg::S(crate::ir::EXEC)),
                        site_inst.read(Reg::S(crate::ir::EXEC + 1)),
                    );
                    site_exec == Some(ce) || gb == ce
                } =>
            {
                // Under `without_skips` (Case 1b), every lane in `search_blk` enters `cb_head`
                // with `EXEC` narrowed to `ni_exec_bool`; that entry mask itself is unguarded
                // within the callback, not an inner conditional commit guard.
                Ok(SiteDecision::Commit(CommitDecision::Always))
            }
            Some(gb) if bool_dominates_cb_commit(gb) => {
                Ok(SiteDecision::Commit(CommitDecision::GuardBool(gb)))
            }
            Some(_) => Err(
                "CallbackKind::Blocks EXEC-masked commit does not dominate callback commit"
                    .to_owned(),
            ),
        }
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SimpleArg {
        Const(u32),
        Val(Value),
    }
    let simple_eq_cmp = |b: Bool| -> Option<(bool, SimpleArg, SimpleArg)> {
        let (atom, lo, hi) = st.bools.node(b)?;
        let (flipped, mv) = match (atom, lo, hi) {
            (Atom::Lane(mv), Bool::FALSE, Bool::TRUE) => (false, mv),
            (Atom::Lane(mv), Bool::TRUE, Bool::FALSE) => (true, mv),
            _ => return None,
        };
        let site = ir.def_inst.get(&mv).copied()?;
        let inst = ir.inst(site);
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        if v.src.len() < 2 || !is_plain_valu(v) {
            return None;
        }
        let arg_of = |op: &Operand| -> Option<SimpleArg> {
            const_u32(op)
                .map(SimpleArg::Const)
                .or_else(|| read_op(inst, op).map(|x| SimpleArg::Val(strip_plain_mov(ir, st, x))))
        };
        let a = arg_of(&v.src[0])?;
        let b_arg = arg_of(&v.src[1])?;
        let is_eq = match inst.name() {
            "v_cmp_eq_u32" | "v_cmpx_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_i32" => !flipped,
            "v_cmp_ne_u32" | "v_cmpx_ne_u32" | "v_cmp_ne_i32" | "v_cmpx_ne_i32" => flipped,
            _ => return None,
        };
        Some((is_eq, a, b_arg))
    };

    let cndmask_kind_of = |arg: Value, phi_v: Value| -> Option<u8> {
        let s = strip_plain_mov(ir, st, arg);
        let sc = strip_cand_mov(arg);
        (0u8..=5).find(|&ck| {
            pattern_b_cndmasks.contains(&(arg, ck, phi_v))
                || pattern_b_cndmasks.contains(&(s, ck, phi_v))
                || pattern_b_cndmasks.contains(&(sc, ck, phi_v))
        })
    };
    let mut validated_pattern_c_guarded_movs: HashSet<(Value, u8, Value)> = HashSet::new();
    let mut validated_pattern_c_writes: HashSet<(Value, u8, Value)> = HashSet::new();
    let guarded_cb_mov_kind_of =
        |arg: Value, phi_v: Value, guarded_movs: &HashSet<(Value, u8, Value)>| -> Option<u8> {
            let s = strip_plain_mov(ir, st, arg);
            let sc = strip_cand_mov(arg);
            (0u8..=5).find(|&ck| {
                guarded_movs.contains(&(arg, ck, phi_v))
                    || guarded_movs.contains(&(s, ck, phi_v))
                    || guarded_movs.contains(&(sc, ck, phi_v))
            })
        };
    let validate_tri_merge_phi = |phi: &crate::ir::Phi,
                                  phi_v: Value,
                                  guarded_movs: &HashSet<(Value, u8, Value)>,
                                  known_hit_phis: &[Option<Value>]|
     -> Result<Option<(u8, bool)>, String> {
        let mut phi_kind: Option<u8> = None;
        for &arg in &phi.args {
            let arm_kind = cndmask_kind_of(arg, phi_v)
                .or_else(|| guarded_cb_mov_kind_of(arg, phi_v, guarded_movs))
                .or_else(|| cand_kind_of(arg));
            if let Some(k) = arm_kind {
                if let Some(prev) = phi_kind
                    && prev != k
                {
                    return Err(
                        "conflicting candidate kinds across tri_merge_block PHI".to_owned(),
                    );
                }
                phi_kind = Some(k);
            }
        }
        if let Some(k) = phi_kind {
            if k == 0
                && tmax_phi != Some(phi_v)
                && is_callback_only_user_accumulator(phi_v, known_hit_phis)
            {
                return Ok(None);
            }
            if (k == 0) != (tmax_phi == Some(phi_v))
                && (tmax_phi == Some(phi_v) || val_has_explicit_read(ir, st, phi_v))
            {
                return Err(
                    "tri_merge_block PHI routes mismatched candidate attribute to header PHI"
                        .to_owned(),
                );
            }
            let mut cb_arm_raw_cand = false;
            let mut saw_masked_cb_arm = false;
            let mut saw_old_cb_arm = false;
            for (&pred, &arg) in p.blocks[tri_merge_block].preds.iter().zip(&phi.args) {
                if cb_block_set.contains(&pred) {
                    if cndmask_kind_of(arg, phi_v) == Some(k)
                        || guarded_cb_mov_kind_of(arg, phi_v, guarded_movs) == Some(k)
                    {
                        if !guarded_cb_mov_chain_preserves_opaque(arg, &|ov| {
                            is_valid_opaque_hit_old(ov, phi_v, k)
                        }) {
                            return Err(
                                "guarded callback arm in tri_merge_block PHI does not preserve opaque value"
                                    .to_owned(),
                            );
                        }
                        // Validated Pattern B cndmask or Pattern C EXEC-guarded move.
                        saw_masked_cb_arm = true;
                    } else if cand_kind_of(arg) == Some(k) {
                        if !guarded_cb_mov_chain_preserves_opaque(arg, &|ov| {
                            is_valid_opaque_hit_old(ov, phi_v, k)
                        }) {
                            return Err(
                                "guarded callback arm in tri_merge_block PHI does not preserve opaque value"
                                    .to_owned(),
                            );
                        }
                        cb_arm_raw_cand = true;
                    } else if is_old_val(arg, phi_v, k) {
                        // Callback skip arm preserving old committed value.
                        saw_old_cb_arm = true;
                    } else {
                        return Err("unrecognized callback arm in tri_merge_block PHI".to_owned());
                    }
                } else if is_valid_opaque_hit_old(arg, phi_v, k) {
                    // Non-callback arm either stages candidate value or preserves old committed value.
                } else {
                    return Err(
                        "unrecognized non-callback arm in tri_merge_block PHI".to_owned(),
                    );
                }
            }
            if saw_masked_cb_arm && (saw_old_cb_arm || cb_arm_raw_cand) {
                return Err(
                    "mixed masked/guarded and skip/raw callback arms in tri_merge_block PHI"
                        .to_owned(),
                );
            }
            if cb_arm_raw_cand && saw_old_cb_arm && merge_commit_decision.is_none() {
                return Err(
                    "inconsistent raw and skip callback arms in tri_merge_block PHI".to_owned(),
                );
            }
            // Keep `from_merge_phi = false` if a callback arm passes an unconditional raw
            // candidate copy without Pattern A `MergeEdges`, preserving ambiguity rejection.
            return Ok(Some((
                k,
                !(cb_arm_raw_cand && merge_commit_decision.is_none()),
            )));
        }
        for (&pred, &arg) in p.blocks[tri_merge_block].preds.iter().zip(&phi.args) {
            if cb_block_set.contains(&pred) {
                if flags_phi != Some(phi_v) && cb_val_routes_raw_bvh_ptr(arg, Some(pred)) {
                    return Err(
                        "unrecognized candidate flow through tri_merge_block PHI".to_owned(),
                    );
                }
                if cb_val_reaches(arg, false) {
                    if is_callback_only_user_accumulator(phi_v, known_hit_phis) {
                        continue;
                    }
                    return Err(
                        "unrecognized candidate flow through tri_merge_block PHI".to_owned(),
                    );
                }
            }
        }
        Ok(None)
    };

    let check_plain_mov = |inst: &Inst, v: &crate::gfx10::Valu, w: Value| -> Result<(), String> {
        if is_plain_valu(v) {
            return Ok(());
        }
        let touches_cand = read_op(inst, &v.src[0]).is_some_and(|sv| cb_val_reaches(sv, false))
            && (!find_updated_header_phis(ir, st, w, header, loop_blocks).is_empty()
                || feeds_latch_state_check(ir, st, w, loop_blocks));
        let touches_state = feeds_latch_state_check(ir, st, w, loop_blocks);
        if touches_cand || touches_state {
            return Err("non-plain v_mov_b32 on candidate attribute in callback".to_owned());
        }
        Ok(())
    };
    let is_const_zero_mov_src = |inst: &Inst, v: &crate::gfx10::Valu| -> bool {
        const_u32(&v.src[0]) == Some(0)
            || read_op(inst, &v.src[0])
                .is_some_and(|sv| plain_const_val_with(ir, st, sv, pattern_b_guard_ok) == Some(0))
    };
    let mut handled_state_writes: HashSet<Value> = HashSet::new();
    let is_cb_staging_zero = |start: Value| -> bool {
        let mut has_cb_state_consumer = false;
        let i_uses = ir.inst_uses.get(&start).map(Vec::as_slice).unwrap_or(&[]);
        let p_uses = ir.phi_uses.get(&start).map(Vec::as_slice).unwrap_or(&[]);
        for &u in i_uses {
            if !loop_blocks.contains(&u.0) {
                continue;
            }
            let ui = ir.inst(u);
            let Some(uw) = primary_write(ui) else {
                if feeds_latch_state_check(ir, st, start, loop_blocks) {
                    return false;
                }
                continue;
            };
            if cb_site_set.contains(&u)
                && matches!(ui.name(), "v_mov_b32" | "v_cndmask_b32")
                && matches!(&ui.fields, Fields::Valu(uv) if is_plain_valu(uv))
                && feeds_latch_state_check(ir, st, uw, loop_blocks)
            {
                has_cb_state_consumer = true;
            } else if feeds_latch_state_check(ir, st, uw, loop_blocks)
                || matches!(ui.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32")
            {
                return false;
            }
        }
        for &(pb, _) in p_uses {
            if loop_blocks.contains(&pb) {
                return false;
            }
        }
        has_cb_state_consumer
    };
    for site in merge_mov_sites {
        let inst = ir.inst(site);
        if inst.name() == "v_cndmask_b32" && !cb_site_set.contains(&site) {
            if let Fields::Valu(v) = &inst.fields
                && v.src.len() >= 3
                && let Some(w) = primary_write(inst)
            {
                let touches_cand =
                    !find_updated_header_phis(ir, st, w, header, loop_blocks).is_empty()
                        && v.src[..2].iter().any(|op| {
                            read_op(inst, op).is_some_and(|sv| {
                                cb_val_reaches(sv, false)
                                    || is_cb_or_merge_phi(strip_plain_mov(ir, st, sv))
                            })
                        });
                let touches_state = feeds_latch_state_check(ir, st, w, loop_blocks);
                if touches_cand || touches_state {
                    return Err(
                        "post-merge commit flow uses conditional or modified move".to_owned(),
                    );
                }
            }
            continue;
        }
        if inst.name() != "v_mov_b32" {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if v.src.len() != 1 {
            continue;
        }
        let Some(w) = primary_write(inst) else { continue };
        if !is_plain_valu(v) {
            check_plain_mov(inst, v, w)?;
            continue;
        }

        // Defer reach/guard validation until after target filtering so internal
        // scratch/flag moves (e.g. `v_mov_b32 v_flag, 0`) skip cleanly.
        let inline_site_decision = |s: Site, err_msg: &str| -> Result<SiteDecision, String> {
            if !cb_exec_within_entry(ir.inst(s)) {
                return Err("inline callback EXEC exceeds non-opaque entry mask".to_owned());
            }
            let g = st.guards[s.0][s.1];
            if g == inline_entry_guard {
                Ok(SiteDecision::Commit(CommitDecision::Always))
            } else if let Some(gb) = g {
                if !bool_dominates_cb_commit(gb) {
                    return Err(err_msg.to_owned());
                }
                Ok(SiteDecision::Commit(CommitDecision::GuardBool(gb)))
            } else {
                Ok(SiteDecision::Commit(CommitDecision::Always))
            }
        };
        let compute_site_decision = || -> Result<SiteDecision, String> {
            if cb_site_set.contains(&site) {
                match &cb_kind {
                    CallbackKind::Inline { .. } => inline_site_decision(
                        site,
                        "inline EXEC-masked commit does not dominate callback commit",
                    ),
                    CallbackKind::Blocks { .. } => blocks_site_decision(site),
                }
            } else {
                // `tri_merge_block[merge_start..]`: ensure uniform reach (or validated
                // post-waterfall EXEC restore) and resolve guard polarity against non-opaque
                // callback entry so opaque-only / ambiguous conditions never miscompile!
                check_tri_merge_exec_reach(site, inst, false)?;
                let merge_g = st.guards[site.0][site.1];
                let src_guard = read_op(inst, &v.src[0])
                    .map(|sv| strip_plain_mov(ir, st, sv))
                    .and_then(|sv| ir.def_inst.get(&sv).copied())
                    .filter(|s| cb_site_set.contains(s));

                let resolve_src_guard = |ds: Site| -> Result<SiteDecision, String> {
                    match &cb_kind {
                        CallbackKind::Inline { .. } => inline_site_decision(
                            ds,
                            "inline source guard does not dominate callback commit",
                        ),
                        CallbackKind::Blocks { .. } => blocks_site_decision(ds),
                    }
                };

                if let Some(mg) = merge_g {
                    let Some(cb_g) = cb_active_bool else {
                        return Err("ambiguous guarded move in tri_merge_block".to_owned());
                    };
                    let mut tri_merge_meets = crate::structure::Meets::default();
                    let can_nonop_bdd = st.bools.meet_seen(
                        &[(st.reach[search_blk], true), (cb_g, true), (mg, true)],
                        &mut tri_merge_meets,
                    );
                    let complementary_ni = ni_exec_bool.and_then(|nb| {
                        let (n_eq, na, nb_arg) = simple_eq_cmp(nb)?;
                        let (m_eq, ma, mb_arg) = simple_eq_cmp(mg)?;
                        Some(n_eq != m_eq && ((na == ma && nb_arg == mb_arg) || (na == mb_arg && nb_arg == ma)))
                    }) == Some(true);
                    let can_nonop = can_nonop_bdd && !complementary_ni;
                    let can_nonop_skip = st.bools.meet_seen(
                        &[(st.reach[search_blk], true), (cb_g, true), (mg, false)],
                        &mut tri_merge_meets,
                    );
                    let can_op = st.bools.meet_seen(
                        &[(st.reach[search_blk], true), (cb_g, false), (mg, true)],
                        &mut tri_merge_meets,
                    );
                    if !can_nonop {
                        if src_guard.is_some() {
                            return Err("opaque-only tri_merge_block move reads callback value".to_owned());
                        }
                        Ok(SiteDecision::OpaqueOnly)
                    } else if !can_nonop_skip {
                        if let Some(ds) = src_guard {
                            resolve_src_guard(ds)
                        } else {
                            Ok(SiteDecision::Commit(CommitDecision::Always))
                        }
                    } else if src_guard.is_none() && !can_op && bool_dominates_cb_commit(mg) {
                        Ok(SiteDecision::Commit(CommitDecision::GuardBool(mg)))
                    } else {
                        Err("ambiguous guarded move in tri_merge_block".to_owned())
                    }
                } else if let Some(ds) = src_guard {
                    resolve_src_guard(ds)
                } else {
                    Ok(SiteDecision::Commit(CommitDecision::Always))
                }
            }
        };

        let is_const_zero_src = is_const_zero_mov_src(inst, v);
        if is_const_zero_src && feeds_latch_state_direct(ir, st, w, loop_blocks) {
            if cb_site_set.contains(&site) {
                if is_cb_staging_zero(w) {
                    continue;
                }
                let dec = match compute_site_decision()? {
                    SiteDecision::Commit(dec) => dec,
                    SiteDecision::OpaqueOnly => continue,
                    SiteDecision::NonDominating => {
                        return Err("unguarded state write in callback".to_owned());
                    }
                };
                if matches!(dec, CommitDecision::GuardBool(_))
                    && !read_old_dst(inst, w).is_some_and(|ov| {
                        plain_const_val(ir, st, ov) == Some(3) || is_old_state_val(ov)
                    })
                {
                    return Err(
                        "guarded callback state write does not preserve old traversal state"
                            .to_owned(),
                    );
                }
                if !matches!(dec, CommitDecision::GuardBool(_))
                    && st.guards[site.0][site.1].is_some()
                    && !read_old_dst_inactive(site, inst, w).is_some_and(is_valid_opaque_state)
                {
                    return Err(
                        "guarded callback state write does not preserve opaque traversal state"
                            .to_owned(),
                    );
                }
                verify_post_merge_flow_unconditional(w, None)?;
                match &guard_commit_decision {
                    None => guard_commit_decision = Some(dec),
                    Some(prev) if *prev == dec => {}
                    Some(_) => {
                        return Err("conflicting commit guards on state write in callback".to_owned());
                    }
                }
                handled_state_writes.insert(w);
                abort_on_commit = true;
                continue;
            }
            return Err("unhandled post-merge abort state write".to_owned());
        }
        if !cb_site_set.contains(&site)
            && is_const_zero_src
            && feeds_latch_state_check(ir, st, w, loop_blocks)
        {
            return Err("unhandled post-merge abort state write".to_owned());
        }

        let Some(src_v) = read_op(inst, &v.src[0]) else { continue };
        let all_target_phis = find_updated_header_phis(ir, st, w, header, loop_blocks);
        if all_target_phis.is_empty() {
            continue;
        }
        let live_target_phis: Vec<Value> = all_target_phis
            .iter()
            .copied()
            .filter(|&hp| tmax_phi == Some(hp) || val_has_explicit_read(ir, st, hp))
            .collect();
        let target_phis = if live_target_phis.is_empty() {
            all_target_phis
        } else {
            live_target_phis
        };

        // Resolve `CallbackKind::Blocks` `tri_merge_block` PHIs strictly via incoming arms,
        // never falling back to `cand_kind_of(src_v)` and never treating `CallbackKind::Inline`
        // pre-callback entry PHIs (`tri_merge_block == search_blk`) as merge PHIs.
        let src_root = strip_plain_mov(ir, st, src_v);
        for phi_v in target_phis {
            let known_hit_phis = [hit_tri_phi, hit_inst_phi, hit_u_phi, hit_v_phi, hit_ff_phi];
            let (kind, from_merge_phi) = if is_blocks_cb
                && let Some(&(pb, pi)) = ir.def_phi.get(&src_root)
                && pb == tri_merge_block
            {
                let phi = &p.blocks[pb].phis[pi];
                let res = validate_tri_merge_phi(
                    phi,
                    phi_v,
                    &validated_pattern_c_guarded_movs,
                    &known_hit_phis,
                )?;
                if let Some((k, _)) = res {
                    validated_merge_phis.insert((phi.value, phi_v));
                    validated_merge_phi_entries.insert((phi.value, k, phi_v));
                }
                match res {
                    Some((k, fmp)) => (Some(k), fmp),
                    None => (None, false),
                }
            } else {
                (cand_kind_of(src_v), false)
            };
            let Some(k) = kind else { continue };
            if k == 0
                && tmax_phi != Some(phi_v)
                && is_callback_only_user_accumulator(phi_v, &known_hit_phis)
            {
                continue;
            }
            if (k == 0) != (tmax_phi == Some(phi_v)) {
                if tmax_phi == Some(phi_v) || val_has_explicit_read(ir, st, phi_v) {
                    return Err(
                        "callback move routes mismatched candidate attribute to header PHI"
                            .to_owned(),
                    );
                }
                continue;
            }
            match k {
                0 => {}
                1 => {
                    hit_tri_phi.get_or_insert(phi_v);
                }
                2 => {
                    hit_inst_phi.get_or_insert(phi_v);
                }
                3 => {
                    hit_u_phi.get_or_insert(phi_v);
                }
                4 => {
                    hit_v_phi.get_or_insert(phi_v);
                }
                5 => {
                    hit_ff_phi.get_or_insert(phi_v);
                }
                _ => {}
            }
            let site_decision = compute_site_decision()?;
            verify_post_merge_flow_unconditional(w, Some((phi_v, Some(k))))?;
            match site_decision {
                SiteDecision::Commit(CommitDecision::Always) if from_merge_phi => {
                    if st.guards[site.0][site.1].is_some()
                        && !read_old_dst(inst, w)
                            .is_some_and(|ov| is_valid_opaque_hit_old(ov, phi_v, k))
                    {
                        return Err(
                            "guarded callback move does not preserve opaque committed value"
                                .to_owned(),
                        );
                    }
                    validated_pattern_c_writes.insert((w, k, phi_v));
                }
                SiteDecision::Commit(dec) => {
                    if matches!(dec, CommitDecision::GuardBool(_))
                        && !read_old_dst(inst, w).is_some_and(|ov| is_old_val(ov, phi_v, k))
                    {
                        return Err(
                            "guarded callback move does not preserve old committed value"
                                .to_owned(),
                        );
                    }
                    if !matches!(dec, CommitDecision::GuardBool(_))
                        && st.guards[site.0][site.1].is_some()
                        && !read_old_dst_inactive(site, inst, w)
                            .is_some_and(|ov| is_valid_opaque_hit_old(ov, phi_v, k))
                    {
                        return Err(
                            "guarded callback move does not preserve opaque committed value"
                                .to_owned(),
                        );
                    }
                    // Do not override `Mask` or `MergeEdges` if an unguarded `Always` move just
                    // forwards a `v_cndmask_b32` output.
                    let src_is_cndmask = !from_merge_phi
                        && matches!(dec, CommitDecision::Always)
                        && ir
                            .def_inst
                            .get(&strip_plain_mov(ir, st, src_v))
                            .is_some_and(|s| {
                                ir.inst(*s).name() == "v_cndmask_b32" && cb_site_set.contains(s)
                            });
                    if !src_is_cndmask {
                        match &guard_commit_decision {
                            None => guard_commit_decision = Some(dec.clone()),
                            Some(prev) if *prev == dec => {}
                            Some(_) => {
                                return Err(
                                    "conflicting commit guards across direct callback moves"
                                        .to_owned(),
                                );
                            }
                        }
                    }
                    validated_pattern_c_writes.insert((w, k, phi_v));
                    if is_blocks_cb
                        && cb_site_set.contains(&site)
                        && matches!(dec, CommitDecision::GuardBool(_))
                    {
                        validated_pattern_c_guarded_movs.insert((w, k, phi_v));
                    }
                }
                SiteDecision::OpaqueOnly => {
                    if is_cb_or_merge_phi(src_root)
                        || !read_old_dst(inst, w).is_some_and(|ov| is_old_val(ov, phi_v, k))
                    {
                        return Err(
                            "opaque-only tri_merge_block move does not preserve old committed value"
                                .to_owned(),
                        );
                    }
                    validated_pattern_c_writes.insert((w, k, phi_v));
                }
                SiteDecision::NonDominating => {
                    return Err("callback write originates in non-dominating block".to_owned());
                }
            }
        }
    }

    // Ensure no unvisited `tri_merge_block` PHI in `CallbackKind::Blocks` carries an unhandled
    // candidate or abort-state flow out of the callback.
    if is_blocks_cb {
        // Two passes: validate PHIs that carry direct candidate kinds first so `hit_*_phi`
        // are fully populated before checking user callback accumulator PHIs.
        let mut unvisited_non_cand: Vec<(&crate::ir::Phi, Value)> = Vec::new();
        for phi in &p.blocks[tri_merge_block].phis {
            if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                continue;
            }
            let updated_hps: Vec<Value> = if val_has_explicit_read(ir, st, phi.value) {
                find_updated_header_phis(ir, st, phi.value, header, loop_blocks)
                    .into_iter()
                    .filter(|&hp| tmax_phi == Some(hp) || val_has_explicit_read(ir, st, hp))
                    .collect()
            } else {
                Vec::new()
            };
            let is_state = feeds_latch_state_check(ir, st, phi.value, loop_blocks);
            if updated_hps.is_empty() && !is_state {
                continue;
            }
            for &hp in &updated_hps {
                if validated_merge_phis.contains(&(phi.value, hp)) {
                    continue;
                }
                let has_direct_kind = phi.args.iter().any(|&arg| {
                    cndmask_kind_of(arg, hp)
                        .or_else(|| {
                            guarded_cb_mov_kind_of(arg, hp, &validated_pattern_c_guarded_movs)
                        })
                        .or_else(|| cand_kind_of(arg))
                        .is_some()
                });
                if !has_direct_kind {
                    unvisited_non_cand.push((phi, hp));
                    continue;
                }
                let known_hit_phis = [hit_tri_phi, hit_inst_phi, hit_u_phi, hit_v_phi, hit_ff_phi];
                let res = validate_tri_merge_phi(
                    phi,
                    hp,
                    &validated_pattern_c_guarded_movs,
                    &known_hit_phis,
                )?;
                if let Some((k, from_merge_phi)) = res {
                    validated_merge_phis.insert((phi.value, hp));
                    validated_merge_phi_entries.insert((phi.value, k, hp));
                    match k {
                        0 => {}
                        1 => {
                            hit_tri_phi.get_or_insert(hp);
                        }
                        2 => {
                            hit_inst_phi.get_or_insert(hp);
                        }
                        3 => {
                            hit_u_phi.get_or_insert(hp);
                        }
                        4 => {
                            hit_v_phi.get_or_insert(hp);
                        }
                        5 => {
                            hit_ff_phi.get_or_insert(hp);
                        }
                        _ => {}
                    }
                    if !from_merge_phi {
                        match &guard_commit_decision {
                            None => guard_commit_decision = Some(CommitDecision::Always),
                            Some(CommitDecision::Always) => {}
                            Some(_) => {
                                return Err(
                                    "conflicting commit guards across tri_merge_block PHI"
                                        .to_owned(),
                                );
                            }
                        }
                    }
                }
                verify_post_merge_flow_unconditional(phi.value, Some((hp, res.map(|(k, _)| k))))?;
            }
            if is_state && !validated_state_merge_phis.contains(&phi.value) {
                verify_post_merge_flow_unconditional(phi.value, None)?;
                for (&pred, &arg) in p.blocks[tri_merge_block].preds.iter().zip(&phi.args) {
                    if cb_block_set.contains(&pred) {
                        let s_arg_cand = strip_cand_mov(arg);
                        let s_arg_plain = strip_plain_mov(ir, st, arg);
                        if !guarded_cb_mov_chain_preserves_opaque(arg, &is_valid_opaque_state)
                            || (!pattern_b_state_cndmasks.contains(&s_arg_cand)
                                && !pattern_b_state_cndmasks.contains(&s_arg_plain)
                                && !handled_state_writes.contains(&s_arg_cand)
                                && !handled_state_writes.contains(&s_arg_plain)
                                && plain_const_val_with(ir, st, arg, pattern_b_guard_ok) != Some(3)
                                && !is_old_state_val(arg))
                        {
                            return Err(
                                "unrecognized abort state flow through tri_merge_block PHI"
                                    .to_owned(),
                            );
                        }
                    } else if !is_valid_opaque_state(arg) {
                        return Err(
                            "unrecognized abort state flow through tri_merge_block PHI".to_owned(),
                        );
                    }
                }
                validated_state_merge_phis.insert(phi.value);
            }
        }
        let known_hit_phis = [hit_tri_phi, hit_inst_phi, hit_u_phi, hit_v_phi, hit_ff_phi];
        for (phi, hp) in unvisited_non_cand {
            if validated_merge_phis.contains(&(phi.value, hp)) {
                continue;
            }
            let res = validate_tri_merge_phi(
                phi,
                hp,
                &validated_pattern_c_guarded_movs,
                &known_hit_phis,
            )?;
            verify_post_merge_flow_unconditional(phi.value, Some((hp, res.map(|(k, _)| k))))?;
        }
    }

    // Ensure no callback or post-merge non-plain `v_mov_b32`, `v_state = 0`, or non-`v_mov_b32`
    // (including unrecognized `v_cndmask_b32`) abort-state write bypasses Pattern A/B/C
    // validation even when another attribute commits.
    let state_write_reaches_unhandled_latch = |start: Value| -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(val) = work.pop() {
            if !seen.insert(val) {
                continue;
            }
            if handled_state_writes.contains(&val)
                || pattern_b_state_cndmasks.contains(&val)
                || validated_state_merge_phis.contains(&val)
            {
                continue;
            }
            if let Some(uses) = ir.inst_uses.get(&val) {
                for &u in uses {
                    if !loop_blocks.contains(&u.0) {
                        continue;
                    }
                    let ui = ir.inst(u);
                    if matches!(ui.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32")
                        && matches!(&ui.fields, Fields::Valu(uval)
                            if uval.src.len() >= 2
                                && const_u32(&uval.src[0]) == Some(3)
                                && read_op(ui, &uval.src[1]) == Some(val))
                    {
                        return true;
                    }
                    if let Some(nw) = primary_write(ui)
                        && valu_mov_or_cndmask_forwards_val(st, u, ui, val, nw, true)
                    {
                        work.push(nw);
                    }
                }
            }
            if let Some(puses) = ir.phi_uses.get(&val) {
                for &(pb, pi) in puses {
                    if loop_blocks.contains(&pb) {
                        work.push(p.blocks[pb].phis[pi].value);
                    }
                }
            }
        }
        false
    };
    let state_audit_sites = cb_inst_sites.iter().copied().chain(
        (merge_start..p.blocks[tri_merge_block].insts.len()).map(|j| (tri_merge_block, j)),
    );
    for site in state_audit_sites {
        let inst = ir.inst(site);
        let Some(w) = primary_write(inst) else { continue };
        if inst.name() == "v_mov_b32" {
            let Fields::Valu(v) = &inst.fields else { continue };
            if v.src.len() != 1 {
                continue;
            }
            if !is_plain_valu(v) {
                check_plain_mov(inst, v, w)?;
                continue;
            }
            let in_cb = cb_site_set.contains(&site);
            let g = st.guards[site.0][site.1];
            let old_dst_not_validated = !read_old_dst(inst, w).is_some_and(|ov| {
                let sov_c = strip_cand_mov(ov);
                let sov_p = strip_plain_mov(ir, st, ov);
                handled_state_writes.contains(&ov)
                    || handled_state_writes.contains(&sov_c)
                    || handled_state_writes.contains(&sov_p)
                    || pattern_b_state_cndmasks.contains(&ov)
                    || pattern_b_state_cndmasks.contains(&sov_c)
                    || pattern_b_state_cndmasks.contains(&sov_p)
                    || validated_state_merge_phis.contains(&ov)
                    || validated_state_merge_phis.contains(&sov_c)
                    || validated_state_merge_phis.contains(&sov_p)
            });
            let preserves_old_state_ok = match g {
                None if in_cb && is_blocks_cb && cb_exec_within_entry(inst) => true,
                None => read_old_dst(inst, w)
                    .is_some_and(|ov| plain_const_val(ir, st, ov) == Some(3) || is_old_state_val(ov)),
                Some(_) if in_cb && is_cb_entry_guard(site, inst, g) => {
                    read_old_dst(inst, w).is_some_and(is_valid_opaque_state)
                }
                Some(_) => read_old_dst(inst, w)
                    .is_some_and(|ov| plain_const_val(ir, st, ov) == Some(3) || is_old_state_val(ov)),
            };
            let preserves_state = (const_u32(&v.src[0]) == Some(3)
                || read_op(inst, &v.src[0]).is_some_and(|sv| {
                    let is_c3 = if in_cb {
                        plain_const_val_with(ir, st, sv, pattern_b_guard_ok) == Some(3)
                    } else {
                        plain_const_val(ir, st, sv) == Some(3)
                    };
                    is_c3 || is_old_state_val(sv)
                }))
                && preserves_old_state_ok
                && old_dst_not_validated;
            let exec_ok = if in_cb {
                is_cb_entry_guard(site, inst, st.guards[site.0][site.1])
            } else {
                check_tri_merge_exec_reach(site, inst, true).is_ok()
            };
            let forwards_validated_state = exec_ok
                && (!in_cb
                    || st.guards[site.0][site.1].is_none()
                    || read_old_dst(inst, w).is_some_and(is_valid_opaque_state))
                && read_op(inst, &v.src[0]).is_some_and(|sv| {
                    let ssv_cand = strip_cand_mov(sv);
                    let ssv_plain = strip_plain_mov(ir, st, sv);
                    handled_state_writes.contains(&ssv_cand)
                        || handled_state_writes.contains(&ssv_plain)
                        || pattern_b_state_cndmasks.contains(&ssv_cand)
                        || pattern_b_state_cndmasks.contains(&ssv_plain)
                        || validated_state_merge_phis.contains(&ssv_cand)
                        || validated_state_merge_phis.contains(&ssv_plain)
                });
            if feeds_latch_state_check(ir, st, w, loop_blocks)
                && state_write_reaches_unhandled_latch(w)
                && !preserves_state
                && !forwards_validated_state
            {
                return Err("unhandled abort state write in callback".to_owned());
            }
        } else {
            for &(reg, ww) in &inst.writes {
                if matches!(reg, Reg::V(_))
                    && !pattern_b_state_cndmasks.contains(&ww)
                    && feeds_latch_state_check(ir, st, ww, loop_blocks)
                    && state_write_reaches_unhandled_latch(ww)
                {
                    return Err("unhandled abort state write in callback".to_owned());
                }
            }
        }
    }

    // Ensure no callback or post-merge write (non-`v_mov_b32`, constant write, wrong-candidate
    // write, or skipped guarded move) reaches any committed attribute header PHI without
    // passing exclusively through a validated write or `tri_merge_block` PHI for that PHI.
    let mut committed_attr_phis: Vec<(Value, u8)> = Vec::new();
    for entry in [
        tmax_phi.map(|hp| (hp, 0u8)),
        hit_tri_phi.map(|hp| (hp, 1u8)),
        hit_inst_phi.map(|hp| (hp, 2u8)),
        hit_u_phi.map(|hp| (hp, 3u8)),
        hit_v_phi.map(|hp| (hp, 4u8)),
        hit_ff_phi.map(|hp| (hp, 5u8)),
    ]
    .into_iter()
    .flatten()
    {
        if !committed_attr_phis.contains(&entry) {
            committed_attr_phis.push(entry);
        }
    }
    if is_blocks_cb && !committed_attr_phis.is_empty() {
        for phi in &p.blocks[tri_merge_block].phis {
            if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                continue;
            }
            let reached = find_updated_header_phis(ir, st, phi.value, header, loop_blocks);
            for &(hp, k) in &committed_attr_phis {
                if !reached.contains(&hp)
                    || validated_merge_phi_entries.contains(&(phi.value, k, hp))
                {
                    continue;
                }
                for (&pred, &arg) in p.blocks[tri_merge_block].preds.iter().zip(&phi.args) {
                    if cb_block_set.contains(&pred) {
                        if !is_old_val(arg, hp, k)
                            || !guarded_cb_mov_chain_preserves_opaque(arg, &|ov| {
                                is_valid_opaque_hit_old(ov, hp, k)
                            })
                        {
                            return Err(
                                "unhandled committed attribute flow through tri_merge_block PHI"
                                    .to_owned(),
                            );
                        }
                    } else if !is_valid_opaque_hit_old(arg, hp, k) {
                        return Err(
                            "unhandled committed attribute flow through tri_merge_block PHI"
                                .to_owned(),
                        );
                    }
                }
            }
        }
    }
    let is_validated_attr_val = |val: Value, k: u8, hp: Value| -> bool {
        pattern_b_cndmasks.contains(&(val, k, hp))
            || validated_pattern_c_writes.contains(&(val, k, hp))
            || validated_merge_phi_entries.contains(&(val, k, hp))
    };
    let attr_write_reaches_unhandled_hp = |start: Value, k: u8, target_hp: Value| -> bool {
        let mut seen = HashSet::new();
        let mut work = vec![start];
        while let Some(val) = work.pop() {
            if !seen.insert(val) {
                continue;
            }
            if seen.len() > 512 {
                return true;
            }
            if is_validated_attr_val(val, k, target_hp) {
                continue;
            }
            if let Some(puses) = ir.phi_uses.get(&val) {
                for &(pb, pi) in puses {
                    let pv = p.blocks[pb].phis[pi].value;
                    if pb == header {
                        if pv == target_hp {
                            return true;
                        }
                        continue;
                    }
                    if loop_blocks.contains(&pb) {
                        work.push(pv);
                    }
                }
            }
            if let Some(uses) = ir.inst_uses.get(&val) {
                for &u in uses {
                    if !loop_blocks.contains(&u.0) {
                        continue;
                    }
                    let ui = ir.inst(u);
                    for &(r, nw) in &ui.writes {
                        if !matches!(r, Reg::V(_))
                            || st.masks.contains_key(&nw)
                            || st.highs.contains_key(&nw)
                        {
                            continue;
                        }
                        let explicit = ui.reads.iter().any(|&(rr, rv)| {
                            rv == val
                                && is_explicit_read(ui, rr)
                                && !is_lane_mask_only_read(st, ui, rr, rv)
                        });
                        let preserved_old_dst = !explicit
                            && (st.guards[u.0][u.1].is_some()
                                || !unconditionally_overwrites_vgpr_32_shape(ui))
                            && ui.read(r) == Some(val);
                        if explicit || preserved_old_dst {
                            work.push(nw);
                        }
                    }
                }
            }
        }
        false
    };
    if !committed_attr_phis.is_empty() {
        let attr_audit_sites = cb_inst_sites.iter().copied().chain(
            (merge_start..p.blocks[tri_merge_block].insts.len()).map(|j| (tri_merge_block, j)),
        );
        for site in attr_audit_sites {
            let inst = ir.inst(site);
            let in_cb = cb_site_set.contains(&site);
            let g = st.guards[site.0][site.1];
            for &(reg, w) in &inst.writes {
                if !matches!(reg, Reg::V(_)) {
                    continue;
                }
                for &(hp, k) in &committed_attr_phis {
                    if !attr_write_reaches_unhandled_hp(w, k, hp) {
                        continue;
                    }
                    if inst.name() == "v_mov_b32"
                        && let Fields::Valu(v) = &inst.fields
                        && v.src.len() == 1
                        && is_plain_valu(v)
                    {
                        let old_dst_not_validated = !read_old_dst(inst, w).is_some_and(|ov| {
                            let sov_c = strip_cand_mov(ov);
                            let sov_p = strip_plain_mov(ir, st, ov);
                            is_validated_attr_val(ov, k, hp)
                                || is_validated_attr_val(sov_c, k, hp)
                                || is_validated_attr_val(sov_p, k, hp)
                        });
                        let preserves_old_dst_ok = match g {
                            None if in_cb && is_blocks_cb && cb_exec_within_entry(inst) => true,
                            None => read_old_dst(inst, w).is_some_and(|ov| is_old_val(ov, hp, k)),
                            Some(_) if in_cb && is_cb_entry_guard(site, inst, g) => {
                                read_old_dst(inst, w)
                                    .is_some_and(|ov| is_valid_opaque_hit_old(ov, hp, k))
                            }
                            Some(_) => {
                                read_old_dst(inst, w).is_some_and(|ov| is_old_val(ov, hp, k))
                            }
                        };
                        let preserves_attr = read_op(inst, &v.src[0])
                            .is_some_and(|sv| is_old_val(sv, hp, k))
                            && preserves_old_dst_ok
                            && old_dst_not_validated;
                        let exec_ok = if in_cb {
                            is_cb_entry_guard(site, inst, g)
                                && (!is_blocks_cb || cb_dominates_merge(site.0))
                        } else {
                            check_tri_merge_exec_reach(site, inst, true).is_ok()
                        };
                        let forwards_validated_attr = exec_ok
                            && (!in_cb
                                || g.is_none()
                                || read_old_dst(inst, w)
                                    .is_some_and(|ov| is_valid_opaque_hit_old(ov, hp, k)))
                            && read_op(inst, &v.src[0]).is_some_and(|sv| {
                                let ssv_cand = strip_cand_mov(sv);
                                let ssv_plain = strip_plain_mov(ir, st, sv);
                                guarded_cb_mov_chain_preserves_opaque(sv, &|ov| {
                                    is_valid_opaque_hit_old(ov, hp, k)
                                }) && (is_validated_attr_val(sv, k, hp)
                                    || is_validated_attr_val(ssv_cand, k, hp)
                                    || is_validated_attr_val(ssv_plain, k, hp))
                            });
                        if !preserves_attr && !forwards_validated_attr {
                            return Err("unhandled committed attribute write in callback".to_owned());
                        }
                    } else {
                        return Err("unhandled committed attribute write in callback".to_owned());
                    }
                }
            }
        }
    }

    // Combine patterns and verify ZERO unhandled commit flows exist before ever emitting `Never`.
    let commit_decision = match (merge_commit_decision, mask_commit_decision, guard_commit_decision) {
        (Some(d), None, None) | (None, Some(d), None) | (None, None, Some(d)) => d,
        (None, None, None) => {
            // Verify NO candidate hit attribute or `v_state = 0` flows out of the callback!
            let leaks_commit = cb_inst_sites.iter().any(|&s| {
                let inst = ir.inst(s);
                let reads_cand = inst.reads.iter().any(|&(r, rv)| {
                    is_explicit_read(inst, r)
                        && !is_lane_mask_only_read(st, inst, r, rv)
                        && cb_val_reaches(rv, false)
                });
                inst.writes.iter().any(|&(reg, w)| {
                    if !matches!(reg, Reg::V(_)) {
                        return false;
                    }
                    let touches_cand = reads_cand
                        || (matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32")
                            && feeds_latch_state_check(ir, st, w, loop_blocks));
                    touches_cand
                        && (find_updated_header_phis(ir, st, w, header, loop_blocks)
                            .into_iter()
                            .any(|hp| val_has_explicit_read(ir, st, hp))
                            || feeds_latch_state_check(ir, st, w, loop_blocks))
                })
            }) || matches!(&cb_kind, CallbackKind::Blocks { merge_block, .. } if p.blocks[*merge_block].phis.iter().any(|phi| {
                p.blocks[*merge_block].preds.iter().enumerate().any(|(idx, &pr)| {
                    cb_block_set.contains(&pr)
                        && (cb_val_reaches(phi.args[idx], false)
                            || (cb_val_reaches(phi.args[idx], true)
                                && feeds_latch_state_check(ir, st, phi.value, loop_blocks)))
                }) && ((!find_updated_header_phis(ir, st, phi.value, header, loop_blocks).is_empty()
                    && val_has_explicit_read(ir, st, phi.value))
                    || feeds_latch_state_check(ir, st, phi.value, loop_blocks))
            }));
            if leaks_commit {
                return Err("unrecognized non-opaque callback commit pattern".to_owned());
            }
            CommitDecision::Never
        }
        _ => {
            return Err("ambiguous multiple commit mechanisms inside non-opaque callback".to_owned());
        }
    };

    // Collect `prebound_lanes` and `prebound_mask_phis`: every `Atom::Lane(v)` and
    // `Atom::Phi(id)` referenced by `st.guards`, `st.exits`, `st.phi_masks`,
    // `st.masks` of reads inside the callback, or `commit_decision` whose defining
    // site is in `loop_blocks \ callback`!
    let mut prebound_lanes = Vec::new();
    let mut prebound_mask_phis = Vec::new();
    let mut seen_lanes = HashSet::new();
    let mut seen_phis = HashSet::new();
    let mut collect_bool_atoms = |b: Bool| -> Result<(), String> {
        for atom in st.bools.support(b) {
            match atom {
                Atom::Lane(lv) => {
                    if seen_lanes.insert(lv)
                        && let Some(&site) = ir.def_inst.get(&lv)
                        && loop_blocks.contains(&site.0)
                        && !cb_site_set.contains(&site)
                    {
                        // First check whether callback entry `EXEC` (`ce`) or `st.reach[search_blk]`
                        // directly forces `Atom::Lane(lv)` to a constant polarity (e.g. inverted
                        // `!(1 == v_opaque)` -> `Const(false)`).
                        let forced_ce = atom_forced_by(&st.bools, ce, Atom::Lane(lv));
                        let forced_reach =
                            atom_forced_by(&st.bools, st.reach[search_blk], Atom::Lane(lv));
                        let val = match (forced_ce, forced_reach) {
                            (Some(a), Some(b)) if a != b => {
                                return Err(format!(
                                    "contradictory pre-callback lane bit {:?} polarity under callback entry",
                                    lv
                                ));
                            }
                            (Some(truth), _) | (None, Some(truth)) => PreboundLane::Const(truth),
                            (None, None) => eval_pre_callback_lane_bit(
                                ir,
                                st,
                                site,
                                inv_d,
                                v_t,
                                tmax_val,
                                tmax_phi,
                                header,
                                loop_blocks,
                                leaf,
                                &is_tri_opacity_val,
                            )?,
                        };
                        prebound_lanes.push((lv, val));
                    }
                }
                Atom::Phi(id) => {
                    if seen_phis.insert(id)
                        && let Some(&(pb, _)) = ir.def_phi.get(&id)
                        && loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                    {
                        prebound_mask_phis.push(id);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    };
    // 1. Guards, exits, and phi_masks of callback blocks/instructions.
    match &cb_kind {
        CallbackKind::Blocks { blocks, .. } => {
            for &b in blocks {
                for i in 0..p.blocks[b].insts.len() {
                    if let Some(g) = st.guards[b][i] {
                        collect_bool_atoms(g)?;
                    }
                }
                if let LaneExit::Branch { when, .. } = st.exits[b] {
                    collect_bool_atoms(when)?;
                }
                for phi in &p.blocks[b].phis {
                    if let Some(masks) = st.phi_masks.get(&phi.value) {
                        for &m in masks {
                            collect_bool_atoms(m)?;
                        }
                    }
                }
            }
        }
        CallbackKind::Inline { block, start, end } => {
            for i in *start..*end {
                if let Some(g) = st.guards[*block][i] {
                    collect_bool_atoms(g)?;
                }
            }
        }
    }
    // 2. Lane masks read by ANY instruction inside the callback (`v_cndmask`, `s_and`, etc.)
    //    (in `structure.rs`, `v_cmp` inside callback intersects with `exec`, which carries
    //    pre-callback `Atom::Lane` and `Atom::Phi` atoms!).
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(_, rv) in &inst.reads {
            if let Some(&b) = st.masks.get(&rv) {
                collect_bool_atoms(b)?;
            }
            if let Some(&lo) = st.highs.get(&rv)
                && let Some(&b) = st.masks.get(&lo)
            {
                collect_bool_atoms(b)?;
            }
        }
    }
    // 3. `commit_decision` mask / guard itself!
    match &commit_decision {
        CommitDecision::Mask { mask_val, .. } => {
            if let Some(&b) = st.masks.get(mask_val) {
                collect_bool_atoms(b)?;
            }
        }
        CommitDecision::GuardBool(gb) => collect_bool_atoms(*gb)?,
        _ => {}
    }

    // Collect implicit old-dst VGPR reads on guarded instructions inside the callback
    // whose definitions lie in `loop_blocks \ cb_inst_sites` (e.g. `v_mov_b32 v50, v28`
    // right before `v_cmpx_ne_u32 exec, 1, v51` in `CS_ScreenProbes`!).
    let mut dead_old_dsts = Vec::new();
    let mut seen_old = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(_)) || reg == Reg::Scc || is_explicit_read(inst, reg) {
                continue;
            }
            if !seen_old.insert(rv) {
                continue;
            }
            let in_skipped_loop = ir
                .def_inst
                .get(&rv)
                .is_some_and(|s| loop_blocks.contains(&s.0) && !cb_site_set.contains(s))
                || ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                    loop_blocks.contains(&pb)
                        && (!cb_block_set.contains(&pb)
                            || matches!(cb_kind, CallbackKind::Inline { .. }))
                });
            if in_skipped_loop {
                dead_old_dsts.push(rv);
            }
        }
    }

    // Collect read-only in-loop PHIs/copies (e.g. Template B `inner_header` PHIs)
    // explicitly read inside the callback so they resolve to their outer `header`
    // PHI or pre-loop value when `cb_body` is lowered!
    // Exclude values already explicitly bound as candidate/committed/flags inputs
    // so we never falsely seed dead pre-loop scratch values into other queries!
    let mut already_bound: HashSet<Value> = HashSet::new();
    already_bound.insert(v_t);
    already_bound.insert(inv_d);
    already_bound.insert(tmax_old);
    for v in [
        cand_u,
        cand_v,
        cand_ff,
        committed_tri_old,
        committed_inst_old,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        tmax_phi,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        flags_phi,
    ]
    .into_iter()
    .flatten()
    {
        already_bound.insert(v);
    }
    already_bound.extend(leaf.cur_tri_vals.iter().copied());
    already_bound.extend(leaf.cur_inst_vals.iter().copied());
    already_bound.extend(cand_flags_set.iter().copied());

    let mut forwarded_in_loop_vals = Vec::new();
    let mut seen_fwd = HashSet::new();
    for &site in &cb_inst_sites {
        let inst = ir.inst(site);
        for &(reg, rv) in &inst.reads {
            if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || reg == Reg::Scc
                || !is_explicit_read(inst, reg)
                || st.masks.contains_key(&rv)
                || st.highs.contains_key(&rv)
                || already_bound.contains(&rv)
            {
                continue;
            }
            if !seen_fwd.insert(rv) {
                continue;
            }
            // Only forward non-header PHIs in `loop_blocks \ cb_blocks` (Template B `inner_header` PHIs).
            let is_inner_phi = ir.def_phi.get(&rv).is_some_and(|&(pb, _)| {
                loop_blocks.contains(&pb)
                    && pb != header
                    && (!cb_block_set.contains(&pb)
                        || matches!(cb_kind, CallbackKind::Inline { .. }))
            });
            if !is_inner_phi {
                continue;
            }
            if let Some((src_v, _)) = ir.trace_ray_input(rv, header, loop_blocks)
                && src_v != rv
                && !already_bound.contains(&src_v)
            {
                forwarded_in_loop_vals.push((rv, src_v));
            }
        }
    }

    let cand_flags: Vec<Value> = cand_flags_set.into_iter().collect();
    let callback = Callback {
        kind: cb_kind,
        entry_exec: ce,
        cand_t: v_t,
        cand_inv_d: Some(inv_d),
        cand_u,
        cand_v,
        cand_ff,
        cand_tris: leaf.cur_tri_vals.iter().copied().collect(),
        cand_insts: leaf.cur_inst_vals.iter().copied().collect(),
        cand_flags,
        committed_t_old: tmax_old,
        committed_tri_old,
        committed_inst_old,
        committed_u_old,
        committed_v_old,
        committed_ff_old,
        commit_decision,
        abort_on_commit,
        prebound_lanes,
        prebound_mask_phis,
        dead_old_dsts,
        forwarded_in_loop_vals,
    };

    let mut hit_and_cb_blocks = HashSet::from([tri_block, search_blk, tri_merge_block]);
    if let Some(ab) = tri_accept_block {
        hit_and_cb_blocks.insert(ab);
    }
    hit_and_cb_blocks.extend(cb_block_set.iter().copied());

    Ok(TriHitInfo {
        tmin,
        accept_first_hit: opaque_sets_state_zero,
        cull_non_opaque: false,
        cull_opaque: false,
        hit_tri_phi,
        hit_inst_phi,
        hit_u_phi,
        hit_v_phi,
        hit_ff_phi,
        callback: Some(callback),
        flags_phi,
        hit_and_cb_blocks,
    })
}

/// Evaluates the known truth value of a pre-callback comparison in the
/// triangle-hit setup block when execution enters a non-opaque candidate callback.
/// Fails closed (`Err`) on unknown comparisons whose truth value under callback entry
/// is not proven.
#[allow(clippy::too_many_arguments)]
fn eval_pre_callback_lane_bit(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    site: Site,
    inv_d: Value,
    v_t: Value,
    tmax_val: Value,
    tmax_phi: Option<Value>,
    header: usize,
    loop_blocks: &HashSet<usize>,
    leaf: &LeafFetchInfo,
    is_tri_opacity_val: &dyn Fn(Value) -> bool,
) -> Result<PreboundLane, String> {
    let inst = ir.inst(site);
    let name = inst.name();
    let Fields::Valu(v) = &inst.fields else {
        return Err(format!(
            "cannot prove non-VALU pre-callback lane bit at B{}:{} ({name})",
            site.0, site.1
        ));
    };
    if !is_plain_valu(v) {
        return Err(format!(
            "cannot prove modified pre-callback lane bit at B{}:{} ({name})",
            site.0, site.1
        ));
    }
    let s0 = v.src.first().and_then(|o| read_op(inst, o));
    let s1 = v.src.get(1).and_then(|o| read_op(inst, o));
    let c0 = v.src.first().and_then(const_u32);
    let c1 = v.src.get(1).and_then(const_u32);
    let tmax_stripped = strip_plain_mov(ir, st, tmax_val);
    let is_tmax_val = |x: Value| {
        if let Some(tp) = tmax_phi {
            ir.trace_to_header_phi(x, header, loop_blocks) == Some(tp)
        } else {
            x == tmax_val || strip_plain_mov(ir, st, x) == tmax_stripped
        }
    };
    let is_cand_ptr = |x: Value| {
        let xs = strip_plain_mov(ir, st, x);
        leaf.cur_tri_vals.contains(&x)
            || leaf.cur_tri_vals.contains(&xs)
            || leaf.cur_inst_vals.contains(&x)
            || leaf.cur_inst_vals.contains(&xs)
    };
    let cmp_const_pred = |k: u32, pred: &dyn Fn(Value) -> bool| -> bool {
        (c0 == Some(k) && s1.is_some_and(pred)) || (c1 == Some(k) && s0.is_some_and(pred))
    };
    match name {
        // Front-face comparison `0 < inv_d` or `inv_d > 0` computed before non-opaque branch.
        "v_cmp_lt_f32" if c0 == Some(0) && s1 == Some(inv_d) => Ok(PreboundLane::CandFrontFace),
        "v_cmp_gt_f32" if s0 == Some(inv_d) && c1 == Some(0) => Ok(PreboundLane::CandFrontFace),
        // Non-opaque candidate guarantees `v_opaque == 0` (not `1`).
        "v_cmp_eq_u32" if cmp_const_pred(1, is_tri_opacity_val) => Ok(PreboundLane::Const(false)),
        "v_cmp_eq_u32" if cmp_const_pred(0, is_tri_opacity_val) => Ok(PreboundLane::Const(true)),
        "v_cmp_ne_u32" if cmp_const_pred(1, is_tri_opacity_val) => Ok(PreboundLane::Const(true)),
        "v_cmp_ne_u32" if cmp_const_pred(0, is_tri_opacity_val) => Ok(PreboundLane::Const(false)),
        // Candidate triangle/instance pointer is non-zero on a triangle hit.
        "v_cmp_ne_u32" if cmp_const_pred(0, &is_cand_ptr) => Ok(PreboundLane::Const(true)),
        "v_cmp_eq_u32" if cmp_const_pred(0, &is_cand_ptr) => Ok(PreboundLane::Const(false)),
        // `0 > t` -> FALSE; `tmax > t` -> TRUE.
        "v_cmp_gt_f32" if c0 == Some(0) && s1 == Some(v_t) => Ok(PreboundLane::Const(false)),
        "v_cmp_gt_f32" if s0.is_some_and(is_tmax_val) && s1 == Some(v_t) => {
            Ok(PreboundLane::Const(true))
        }
        // `0 <= t` -> TRUE; `tmax <= t` -> FALSE.
        "v_cmp_le_f32" if c0 == Some(0) && s1 == Some(v_t) => Ok(PreboundLane::Const(true)),
        "v_cmp_le_f32" if s0.is_some_and(is_tmax_val) && s1 == Some(v_t) => {
            Ok(PreboundLane::Const(false))
        }
        // `t < tmax` -> TRUE; `t < 0` -> FALSE.
        "v_cmp_lt_f32" if s0 == Some(v_t) && s1.is_some_and(is_tmax_val) => {
            Ok(PreboundLane::Const(true))
        }
        "v_cmp_lt_f32" if s0 == Some(v_t) && c1 == Some(0) => Ok(PreboundLane::Const(false)),
        // `t >= tmax` -> FALSE; `t >= 0` -> TRUE.
        "v_cmp_ge_f32" if s0 == Some(v_t) && s1.is_some_and(is_tmax_val) => {
            Ok(PreboundLane::Const(false))
        }
        "v_cmp_ge_f32" if s0 == Some(v_t) && c1 == Some(0) => Ok(PreboundLane::Const(true)),
        _ => Err(format!(
            "cannot prove pre-callback lane bit at B{}:{} ({name})",
            site.0, site.1
        )),
    }
}

/// Returns true iff `ui` at site `u` (a `v_mov_b32` or `v_cndmask_b32` writing `w`)
/// actually forwards `v` into `w` — either via an explicit data source operand
/// (`src[0]` for `v_mov_b32`, `src[0]` or `src[1]` for `v_cndmask_b32`) or via
/// preserved old-dst lanes when `ui` is guarded or does not unconditionally
/// overwrite the full 32-bit VGPR.
fn valu_mov_or_cndmask_forwards_val(
    st: &crate::structure::Structured,
    u: Site,
    ui: &Inst,
    v: Value,
    w: Value,
    allow_cndmask: bool,
) -> bool {
    let Fields::Valu(val) = &ui.fields else {
        return false;
    };
    let explicit = match ui.name() {
        "v_mov_b32" if !val.src.is_empty() => read_op(ui, &val.src[0]) == Some(v),
        "v_cndmask_b32" if allow_cndmask && val.src.len() >= 2 => {
            read_op(ui, &val.src[0]) == Some(v) || read_op(ui, &val.src[1]) == Some(v)
        }
        _ => return false,
    };
    if explicit {
        return true;
    }
    if st.guards[u.0][u.1].is_some() || !unconditionally_overwrites_vgpr_32_shape(ui) {
        return ui
            .writes
            .iter()
            .any(|&(r, wv)| wv == w && ui.read(r) == Some(v));
    }
    false
}

/// Returns true iff `ui` at post-merge site `u` is a compiler-generated BVH
/// software iteration-overflow watchdog clamp:
/// `v_cndmask_b32 v_state, 0, incoming_state, (v_iter < K)` (or inverted),
/// where `K >= 1024` (e.g. `65535`) and `v_iter` is a pure `+1` loop iteration
/// counter initialized to a constant `< K` outside `loop_blocks` and never
/// modified inside `cb_site_set`.
fn is_iter_overflow_state_cndmask(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    u: Site,
    ui: &Inst,
    incoming_state: Value,
    loop_blocks: &HashSet<usize>,
    cb_site_set: &HashSet<Site>,
) -> bool {
    if ui.name() != "v_cndmask_b32" || st.guards[u.0][u.1].is_some() {
        return false;
    }
    let Fields::Valu(val) = &ui.fields else {
        return false;
    };
    if val.src.len() < 3 || !is_plain_valu(val) {
        return false;
    }
    let zero_on_false =
        const_u32(&val.src[0]) == Some(0) && read_op(ui, &val.src[1]) == Some(incoming_state);
    let zero_on_true =
        read_op(ui, &val.src[0]) == Some(incoming_state) && const_u32(&val.src[1]) == Some(0);
    if !zero_on_false && !zero_on_true {
        return false;
    }
    let Some(mask_v) = read_op(ui, &val.src[2]) else {
        return false;
    };
    let mask_root = strip_plain_mov(ir, st, mask_v);
    let Some(&msite) = ir.def_inst.get(&mask_root) else {
        return false;
    };
    if !loop_blocks.contains(&msite.0)
        || cb_site_set.contains(&msite)
        || st.guards[msite.0][msite.1].is_some()
    {
        return false;
    }
    let minst = ir.inst(msite);
    let Fields::Valu(mv) = &minst.fields else {
        return false;
    };
    if mv.src.len() < 2 || !is_plain_valu(mv) {
        return false;
    }
    // Extract `(iter_val, threshold)` ensuring `mask == zero_on_false` holds on normal
    // iterations (`iter < K` / `iter <= K`), so normal iterations preserve `incoming_state`.
    let (iter_val, threshold) = if zero_on_false {
        match minst.name() {
            "v_cmp_gt_u32" | "v_cmp_ge_u32" => {
                let (Some(k), Some(iv)) = (const_u32(&mv.src[0]), read_op(minst, &mv.src[1]))
                else {
                    return false;
                };
                (iv, k)
            }
            "v_cmp_lt_u32" | "v_cmp_le_u32" => {
                let (Some(iv), Some(k)) = (read_op(minst, &mv.src[0]), const_u32(&mv.src[1]))
                else {
                    return false;
                };
                (iv, k)
            }
            _ => return false,
        }
    } else {
        match minst.name() {
            "v_cmp_le_u32" | "v_cmp_lt_u32" => {
                let (Some(k), Some(iv)) = (const_u32(&mv.src[0]), read_op(minst, &mv.src[1]))
                else {
                    return false;
                };
                (iv, k)
            }
            "v_cmp_ge_u32" | "v_cmp_gt_u32" => {
                let (Some(iv), Some(k)) = (read_op(minst, &mv.src[0]), const_u32(&mv.src[1]))
                else {
                    return false;
                };
                (iv, k)
            }
            _ => return false,
        }
    };
    if threshold < 1024 {
        return false;
    }
    // Verify `iter_val` is strictly a BVH-internal `+1` iteration counter initialized
    // to a small constant `< threshold` outside `loop_blocks`.
    let mut visited = HashSet::new();
    let mut work = vec![iter_val];
    let mut saw_inc = false;
    let mut saw_init = false;
    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        if visited.len() > 128 {
            return false;
        }
        if let Some(&isite) = ir.def_inst.get(&v) {
            if cb_site_set.contains(&isite) {
                return false;
            }
            if !loop_blocks.contains(&isite.0) {
                let Some(c0) = plain_const_val(ir, st, v) else {
                    return false;
                };
                if c0 > threshold.saturating_sub(1024) {
                    return false;
                }
                saw_init = true;
                continue;
            }
            let iinst = ir.inst(isite);
            let Fields::Valu(iv) = &iinst.fields else {
                return false;
            };
            if !is_plain_valu(iv) {
                return false;
            }
            if iinst.name() == "v_add_nc_u32"
                && iv.src.len() >= 2
                && st.guards[isite.0][isite.1].is_none()
            {
                let prev = if const_u32(&iv.src[0]) == Some(1) {
                    read_op(iinst, &iv.src[1])
                } else if const_u32(&iv.src[1]) == Some(1) {
                    read_op(iinst, &iv.src[0])
                } else {
                    None
                };
                let Some(prev) = prev else {
                    return false;
                };
                saw_inc = true;
                work.push(prev);
                continue;
            }
            if iinst.name() == "v_mov_b32"
                && iv.src.len() == 1
                && st.guards[isite.0][isite.1].is_none()
                && let Some(prev) = read_op(iinst, &iv.src[0])
            {
                work.push(prev);
                continue;
            }
            return false;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if !loop_blocks.contains(&pb) {
                let Some(c0) = plain_const_val(ir, st, v) else {
                    return false;
                };
                if c0 > threshold.saturating_sub(1024) {
                    return false;
                }
                saw_init = true;
                continue;
            }
            for (&pred, &arg) in ir.p.blocks[pb].preds.iter().zip(&ir.p.blocks[pb].phis[pi].args) {
                if ir.rpo[pred] == usize::MAX {
                    continue;
                }
                work.push(arg);
            }
            continue;
        }
        return false;
    }
    saw_inc && saw_init
}

/// Checks whether `v_state_val` flows into the loop latch's `v_cmp[x]_ne_u32 ..., 3, v_state`.
fn feeds_latch_state_check(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    loop_blocks: &HashSet<usize>,
) -> bool {
    feeds_latch_state_impl(ir, st, start, loop_blocks, true, None)
}

/// Checks whether a constant `0` write flows into `v_cmp[x]_ne_u32 ..., 3, v_state`
/// directly through moves/PHIs without passing through a conditional `v_cndmask_b32`.
fn feeds_latch_state_direct(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    loop_blocks: &HashSet<usize>,
) -> bool {
    feeds_latch_state_impl(ir, st, start, loop_blocks, false, None)
}

/// Like [`feeds_latch_state_direct`], also stepping through a verified BVH software
/// iteration-overflow watchdog clamp (`v_cndmask_b32 v_state, 0, v_state, iter < K`).
fn feeds_latch_state_direct_or_iter_cap(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    loop_blocks: &HashSet<usize>,
    cb_site_set: &HashSet<Site>,
) -> bool {
    feeds_latch_state_impl(ir, st, start, loop_blocks, false, Some(cb_site_set))
}

fn feeds_latch_state_impl(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    loop_blocks: &HashSet<usize>,
    through_cndmask: bool,
    iter_cap_cb_sites: Option<&HashSet<Site>>,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if matches!(ui.name(), "v_cmpx_ne_u32" | "v_cmp_ne_u32")
                    && matches!(&ui.fields, Fields::Valu(val)
                        if val.src.len() >= 2
                            && const_u32(&val.src[0]) == Some(3)
                            && read_op(ui, &val.src[1]) == Some(v))
                {
                    return true;
                }
                if let Some(w) = primary_write(ui)
                    && (valu_mov_or_cndmask_forwards_val(st, u, ui, v, w, through_cndmask)
                        || iter_cap_cb_sites.is_some_and(|cb_sites| {
                            is_iter_overflow_state_cndmask(ir, st, u, ui, v, loop_blocks, cb_sites)
                        }))
                {
                    work.push(w);
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                if loop_blocks.contains(&pb) {
                    work.push(ir.p.blocks[pb].phis[pi].value);
                }
            }
        }
    }
    false
}

/// Follows a written value forward inside `loop_blocks` through PHIs and moves
/// to collect all `header` PHIs it updates on the back-edge.
fn find_updated_header_phis(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Vec<Value> {
    let mut seen = HashSet::new();
    let mut out_set = HashSet::new();
    let mut out = Vec::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                let pv = ir.p.blocks[pb].phis[pi].value;
                if pb == header {
                    if out_set.insert(pv) {
                        out.push(pv);
                    }
                    continue;
                }
                if loop_blocks.contains(&pb) {
                    work.push(pv);
                }
            }
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                if !loop_blocks.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if let Some(w) = primary_write(ui)
                    && valu_mov_or_cndmask_forwards_val(st, u, ui, v, w, true)
                {
                    work.push(w);
                }
            }
        }
    }
    out.sort_unstable_by_key(|v| v.0);
    out
}

/// Follows a written value forward inside `loop_blocks` through PHIs and moves
/// to see which `header` PHI it updates on the back-edge.
fn find_updated_header_phi(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    find_updated_header_phis(ir, st, start, header, loop_blocks)
        .into_iter()
        .next()
}

/// Returns true iff `start` (or a PHI chain fed by `start`) has at least one explicit instruction
/// read or non-full/guarded `Reg::V` overwrite preserving parts/lanes (excluding full-32-bit
/// waterfall-loop overwrites). Filters out dead SSA PHIs kept solely by `old_dst` implicit reads.
fn val_has_explicit_read(ir: &IrIndex<'_>, st: &crate::structure::Structured, start: Value) -> bool {
    // Track `(val, excl, path)` where:
    // - `excl = Some((def_blk, def_idx, excl_g))` means `val` only carries `start` on lanes
    //   in `def_blk` (for instructions strictly after `def_idx` in the same basic block) where
    //   `excl_g` is false (because a full 32-bit guarded write at `(def_blk, def_idx)`
    //   overwrote all 32 bits of the VGPR on `excl_g == true`).
    // - `path = Some((at_blk, conds))` carries consecutive forward-edge `LaneExit::Branch`
    //   conditions ending at `at_blk` (strictly increasing RPO, zero intermediate blocks),
    //   pruning provably infeasible `if/else` cross-edges via `st.bools.meet_seen`.
    let mut meets = crate::structure::Meets::default();
    type PathState = Option<(usize, Vec<(Bool, bool)>)>;
    let mut seen: HashSet<(Value, Option<(usize, usize, Bool)>, PathState)> = HashSet::new();
    let mut work: Vec<(Value, Option<(usize, usize, Bool)>, PathState)> = vec![(start, None, None)];
    let mut steps = 0usize;
    while let Some((v, excl, path)) = work.pop() {
        if !seen.insert((v, excl, path.clone())) {
            continue;
        }
        steps += 1;
        if steps > 1024 {
            return true;
        }
        if let Some(uses) = ir.inst_uses.get(&v) {
            for &u in uses {
                let ui = ir.inst(u);
                if ui.reads.iter().any(|&(r, rv)| rv == v && is_explicit_read(ui, r)) {
                    let read_dead_on_old_lanes = is_lane_local_read_inst(ui)
                        && excl.is_some_and(|(db, di, eg)| {
                            u.0 == db
                                && u.1 > di
                                && st.guards[u.0][u.1].is_some_and(|ug| {
                                    !st.bools.meet_seen(
                                        &[(st.reach[db], true), (eg, false), (ug, true)],
                                        &mut meets,
                                    )
                                })
                        });
                    let read_unreachable_on_path = is_lane_local_read_inst(ui)
                        && path.as_ref().is_some_and(|(ab, conds)| {
                            u.0 == *ab && !conds.is_empty() && {
                                let mut q = conds.clone();
                                q.push((st.reach[u.0], true));
                                if let Some(ug) = st.guards[u.0][u.1] {
                                    q.push((ug, true));
                                }
                                !st.bools.meet_seen(&q, &mut meets)
                            }
                        });
                    if !read_dead_on_old_lanes && !read_unreachable_on_path {
                        return true;
                    }
                }
                // If a guarded or partial write preserves `v` on inactive/unwritten lanes,
                // `v` is live iff that write's output is itself explicitly read on lanes
                // that still carry `v`.
                for &(r, w) in &ui.writes {
                    if matches!(r, Reg::V(_))
                        && ui.read(r) == Some(v)
                        && !unconditionally_overwrites_vgpr_32(ui, st, u)
                        && !(unconditionally_overwrites_vgpr_32_shape(ui)
                            && is_waterfall_exec_loop_overwrite(ir.p, u))
                    {
                        let next_excl = if unconditionally_overwrites_vgpr_32_shape(ui)
                            && let Some(wg) = st.guards[u.0][u.1]
                        {
                            Some((u.0, u.1, wg))
                        } else {
                            None
                        };
                        let next_path = path.as_ref().and_then(|(ab, conds)| {
                            (u.0 == *ab).then(|| (*ab, conds.clone()))
                        });
                        work.push((w, next_excl, next_path));
                    }
                }
            }
        }
        if let Some(puses) = ir.phi_uses.get(&v) {
            for &(pb, pi) in puses {
                let phi = &ir.p.blocks[pb].phis[pi];
                for (&pr, &arg) in ir.p.blocks[pb].preds.iter().zip(&phi.args) {
                    if arg != v || ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    let next_path = if ir.rpo[pr] < ir.rpo[pb] {
                        let mut nc = match &path {
                            Some((ab, conds)) if *ab == pr => conds.clone(),
                            _ => Vec::new(),
                        };
                        if let Some(ec) = edge_cond_of(st, pr, pb)
                            && !nc.contains(&ec)
                        {
                            nc.push(ec);
                        }
                        nc.sort_unstable();
                        nc.dedup();
                        if !nc.is_empty() {
                            let mut q = nc.clone();
                            q.push((st.reach[pb], true));
                            if !st.bools.meet_seen(&q, &mut meets) {
                                continue;
                            }
                            if nc.len() > 8 {
                                nc.truncate(8);
                            }
                            Some((pb, nc))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    work.push((phi.value, None, next_path));
                }
            }
        }
    }
    false
}

/// Validates the structural invariants of a structured multi-block callback
/// region `[cb_entry .. merge_block)` prior to emitting `CallbackKind::Blocks`.
fn validate_cb_blocks(
    p: &Program,
    ir: &IrIndex<'_>,
    header: usize,
    latch: usize,
    search_blk: usize,
    cb_entry: usize,
    merge_block: usize,
    cb_set: &HashSet<usize>,
) -> Result<Vec<usize>, String> {
    if cb_set.is_empty()
        || cb_set.contains(&header)
        || cb_set.contains(&latch)
        || cb_set.contains(&search_blk)
        || cb_set.contains(&merge_block)
    {
        return Err("callback block region overlaps header, latch, search, or merge block".to_owned());
    }
    let entry_rpo = ir.rpo[cb_entry];
    let merge_rpo = ir.rpo[merge_block];
    if entry_rpo == usize::MAX || merge_rpo == usize::MAX || entry_rpo >= merge_rpo {
        return Err("callback entry/merge RPO ordering invalid".to_owned());
    }
    let mut blocks: Vec<usize> = cb_set.iter().copied().collect();
    blocks.sort_by_key(|&b| ir.rpo[b]);
    if blocks.first().copied() != Some(cb_entry) {
        return Err("callback blocks entry is not earliest block in RPO".to_owned());
    }
    for &b in &blocks {
        let brpo = ir.rpo[b];
        if brpo == usize::MAX || brpo < entry_rpo || brpo >= merge_rpo {
            return Err(format!("callback block B{b} has invalid RPO relative to merge B{merge_block}"));
        }
        let reach_preds: Vec<usize> = p.blocks[b]
            .preds
            .iter()
            .copied()
            .filter(|&pr| ir.rpo[pr] != usize::MAX)
            .collect();
        if reach_preds.is_empty() {
            return Err(format!("callback block B{b} has no reachable predecessors"));
        }
        if b == cb_entry {
            if !reach_preds.contains(&search_blk)
                || !reach_preds.iter().all(|&pr| pr == search_blk || cb_set.contains(&pr))
            {
                return Err(format!(
                    "callback entry B{b} has unexpected external predecessor in {reach_preds:?}"
                ));
            }
        } else if !reach_preds.iter().all(|pr| cb_set.contains(pr)) {
            return Err(format!(
                "callback interior block B{b} entered from outside callback region ({reach_preds:?})"
            ));
        }
    }
    if !p.blocks[merge_block].preds.iter().any(|pr| cb_set.contains(pr)) {
        return Err("callback merge block has no predecessor from callback blocks".to_owned());
    }
    Ok(blocks)
}

/// Extracts the non-opaque candidate callback region starting after
/// `v_cmpx_ne_u32 exec..., 1, v_opaque` at `(search_blk, ni)`.
#[allow(clippy::too_many_arguments)]
fn extract_callback_region(
    p: &Program,
    st: &crate::structure::Structured,
    ir: &IrIndex<'_>,
    header: usize,
    latch: usize,
    search_blk: usize,
    ni: usize,
    loop_blocks: &HashSet<usize>,
) -> Result<(CallbackKind, usize, Vec<Site>), String> {
    if search_blk == header {
        return Err("non-opaque callback inside loop header block".to_owned());
    }
    let blk = &p.blocks[search_blk];
    // Case 1: Branched callback (`ni + 1` is the block's `s_cbranch_execz` terminator).
    if ni + 2 == blk.insts.len() && blk.insts[ni + 1].name() == "s_cbranch_execz" {
        let LaneExit::Branch { taken, not_taken, .. } = st.exits[search_blk] else {
            return Err("non-opaque branch exit is not LaneExit::Branch".to_owned());
        };
        let crate::ir::Exit::Branch { taken: raw_taken, not_taken: raw_not_taken } = blk.exit else {
            return Err("raw exit of non-opaque block is not Branch".to_owned());
        };
        let _ = (taken, not_taken);
        let merge_block = raw_taken;
        let cb_entry = raw_not_taken;
        if !loop_blocks.contains(&cb_entry) || !loop_blocks.contains(&merge_block) {
            return Err("callback entry or merge outside loop".to_owned());
        }
        // BFS from `cb_entry` stopping at `merge_block`.
        let mut cb_set = HashSet::new();
        let mut work = vec![cb_entry];
        while let Some(b) = work.pop() {
            if b == merge_block {
                continue;
            }
            if b == header || b == latch || b == search_blk || !loop_blocks.contains(&b) {
                return Err(format!("callback block B{b} escapes callback region"));
            }
            if !cb_set.insert(b) {
                continue;
            }
            match st.exits[b] {
                LaneExit::Jump(t) => work.push(t),
                LaneExit::Branch { taken: t, not_taken: f, .. } => {
                    work.push(t);
                    work.push(f);
                }
                _ => return Err(format!("callback block B{b} has unsupported exit")),
            }
        }
        let blocks =
            validate_cb_blocks(p, ir, header, latch, search_blk, cb_entry, merge_block, &cb_set)?;
        let mut sites = Vec::new();
        for &b in &blocks {
            for i in 0..p.blocks[b].insts.len() {
                sites.push((b, i));
            }
        }
        return Ok((
            CallbackKind::Blocks {
                entry_block: search_blk,
                blocks,
                merge_block,
            },
            merge_block,
            sites,
        ));
    }

    // Helper: finds the saved EXEC register & exact SSA value just before `ni` (in `search_blk`,
    // or unique predecessor tail if split right before `v_cmpx_ne_u32`).
    let expected_mov = if p.wave64 { "s_mov_b64" } else { "s_mov_b32" };
    let expected_and_saveexec = if p.wave64 {
        "s_and_saveexec_b64"
    } else {
        "s_and_saveexec_b32"
    };
    let expected_andn1_saveexec = if p.wave64 {
        "s_andn1_saveexec_b64"
    } else {
        "s_andn1_saveexec_b32"
    };
    let saved_dst_of = |ins: &Inst| -> Option<(u8, Value, Option<Value>)> {
        let Fields::Sop {
            dst: Some(Operand::Scalar { code: sr, .. }),
            ..
        } = &ins.fields
        else {
            return None;
        };
        if *sr == EXEC || *sr == EXEC + 1 || *sr == crate::gfx10::NULL {
            return None;
        }
        let lo = ins.write(Reg::S(*sr))?;
        let hi = if p.wave64 {
            Some(ins.write(Reg::S(*sr + 1))?)
        } else {
            None
        };
        Some((*sr, lo, hi))
    };
    let find_saved_exec = |insts: &[Inst]| -> Option<(u8, Value, Option<Value>)> {
        for ins in insts.iter().rev() {
            if (ins.name() == expected_mov || ins.name() == expected_and_saveexec)
                && ins.read(Reg::S(EXEC)).is_some()
                && (!p.wave64 || ins.read(Reg::S(EXEC + 1)).is_some())
                && let Some(saved) = saved_dst_of(ins)
            {
                return Some(saved);
            }
            // If EXEC was written by an instruction that did not save it, stop looking further back.
            if ins
                .writes
                .iter()
                .any(|&(r, _)| r == Reg::S(EXEC) || (p.wave64 && r == Reg::S(EXEC + 1)))
            {
                break;
            }
        }
        None
    };

    // Case 1b: `without_execz_skips` (wave64->wave32 lowering) removed
    // `s_cbranch_execz` after `v_cmpx_ne_u32`, turning `Branch` into `Jump(cb_entry)`.
    if ni + 1 == blk.insts.len()
        && let crate::ir::Exit::Jump(cb_entry) = blk.exit
        && loop_blocks.contains(&cb_entry)
        && let Some((saved_sr, saved_val, saved_hi)) = find_saved_exec(&blk.insts[..ni])
    {
        let is_restore_block = |b: usize| -> bool {
            p.blocks[b].insts.iter().any(|ins| {
                ins.name() == expected_mov
                    && ins.write(Reg::S(EXEC)).is_some()
                    && (!p.wave64 || ins.write(Reg::S(EXEC + 1)).is_some())
                    && ins.read(Reg::S(saved_sr)) == Some(saved_val)
                    && (!p.wave64 || ins.read(Reg::S(saved_sr + 1)) == saved_hi)
            })
        };
        let mut merge_found: Option<usize> = None;
        let mut cb_set = HashSet::new();
        let mut work = vec![cb_entry];
        let mut ok = true;
        while let Some(b) = work.pop() {
            if !loop_blocks.contains(&b) {
                ok = false;
                break;
            }
            if is_restore_block(b) {
                match merge_found {
                    None => merge_found = Some(b),
                    Some(prev) if prev == b => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                }
                continue;
            }
            if b == header || b == latch || b == search_blk {
                ok = false;
                break;
            }
            if !cb_set.insert(b) {
                continue;
            }
            match st.exits[b] {
                LaneExit::Jump(t) => work.push(t),
                LaneExit::Branch { taken: t, not_taken: f, .. } => {
                    work.push(t);
                    work.push(f);
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && let Some(merge_block) = merge_found {
            let blocks = validate_cb_blocks(
                p,
                ir,
                header,
                latch,
                search_blk,
                cb_entry,
                merge_block,
                &cb_set,
            )?;
            let mut sites = Vec::new();
            for &b in &blocks {
                for i in 0..p.blocks[b].insts.len() {
                    sites.push((b, i));
                }
            }
            return Ok((
                CallbackKind::Blocks {
                    entry_block: search_blk,
                    blocks,
                    merge_block,
                },
                merge_block,
                sites,
            ));
        }
    }

    // Case 2: Inline predicated callback inside `search_blk` up to the matching
    // `s_mov_b32/b64 exec, saved` (strictly matching nested inner saved EXEC pairs!).
    if search_blk == latch {
        return Err("inline non-opaque callback inside loop latch block".to_owned());
    }
    let saved_exec = find_saved_exec(&blk.insts[..ni]).or_else(|| {
        if p.blocks[search_blk].preds.len() == 1 {
            let pr = p.blocks[search_blk].preds[0];
            find_saved_exec(&p.blocks[pr].insts)
        } else {
            None
        }
    });
    let expected_xor = if p.wave64 { "s_xor_b64" } else { "s_xor_b32" };
    let expected_andn2 = if p.wave64 { "s_andn2_b64" } else { "s_andn2_b32" };
    let mut exec_stack: Vec<(u8, Value, Option<Value>)> = Vec::new();
    let mut end_idx = None;
    for i in ni + 1..blk.insts.len() {
        let inst = &blk.insts[i];
        let writes_exec = inst
            .writes
            .iter()
            .any(|&(r, _)| r == Reg::S(EXEC) || (p.wave64 && r == Reg::S(EXEC + 1)));
        if !writes_exec {
            continue;
        }
        if inst.name() == expected_and_saveexec || inst.name() == expected_andn1_saveexec {
            let Some(saved_entry) = saved_dst_of(inst) else {
                return Err(
                    "inner saveexec in inline callback has no saved register".to_owned(),
                );
            };
            exec_stack.push(saved_entry);
            continue;
        }
        let reads_saved = |reg: u8, lo: Value, hi: Option<Value>| -> bool {
            inst.read(Reg::S(reg)) == Some(lo)
                && (!p.wave64 || inst.read(Reg::S(reg + 1)) == hi)
        };
        if inst.name() == expected_mov {
            if inst.write(Reg::S(EXEC)).is_none()
                || (p.wave64 && inst.write(Reg::S(EXEC + 1)).is_none())
            {
                return Err("partial EXEC write inside inline callback".to_owned());
            }
            let Some((sr, sv, sv_hi)) = saved_exec else {
                return Err(
                    "EXEC restored inside inline callback without an identified outer save register"
                        .to_owned(),
                );
            };
            if reads_saved(sr, sv, sv_hi) {
                if !exec_stack.is_empty() {
                    return Err(
                        "outer EXEC restored before inner EXEC save/restore closed".to_owned(),
                    );
                }
                end_idx = Some(i);
                break;
            }
            let Some(&(inner_sr, inner_sv, inner_hi)) = exec_stack.last() else {
                return Err(
                    "EXEC overwritten inside inline callback without restoring outer saved EXEC"
                        .to_owned(),
                );
            };
            if !reads_saved(inner_sr, inner_sv, inner_hi) {
                return Err(
                    "inner EXEC restore in inline callback does not match saved inner EXEC"
                        .to_owned(),
                );
            }
            exec_stack.pop();
        } else if (inst.name() == expected_xor || inst.name() == expected_andn2)
            && let Some(&(inner_sr, inner_sv, inner_hi)) = exec_stack.last()
            && let Fields::Sop { src, .. } = &inst.fields
            && src.len() >= 2
        {
            let is_exec_op = |op: &Operand| {
                matches!(*op, Operand::Scalar { code, .. } if code == EXEC)
            };
            let is_inner_op = |op: &Operand| {
                matches!(*op, Operand::Scalar { code, .. } if code == inner_sr)
                    && reads_saved(inner_sr, inner_sv, inner_hi)
            };
            let valid_else_flip = if inst.name() == expected_andn2 {
                is_inner_op(&src[0]) && is_exec_op(&src[1])
            } else {
                (is_inner_op(&src[0]) && is_exec_op(&src[1]))
                    || (is_exec_op(&src[0]) && is_inner_op(&src[1]))
            };
            if !valid_else_flip {
                return Err(format!(
                    "untracked EXEC write {} inside inline callback",
                    inst.name()
                ));
            }
        } else if !inst.name().starts_with("v_cmpx") {
            return Err(format!(
                "untracked EXEC write {} inside inline callback",
                inst.name()
            ));
        }
    }
    let end = end_idx.ok_or("cannot find matching exec restore ending inline non-opaque callback")?;
    let sites: Vec<Site> = (ni + 1..end).map(|i| (search_blk, i)).collect();
    Ok((
        CallbackKind::Inline {
            block: search_blk,
            start: ni + 1,
            end,
        },
        search_blk,
        sites,
    ))
}

/// Proves inductively that a callback lane mask `(lo, hi)` stays within the
/// non-opaque callback entry mask `ce`, using `st.bools` first and falling back
/// to structural co-induction over callback-internal PHIs and narrowing/subset-
/// preserving scalar EXEC ops (e.g., inner waterfall loops).
#[allow(clippy::too_many_arguments)]
fn cb_mask_within_ce(
    p: &Program,
    st: &crate::structure::Structured,
    ir: &IrIndex<'_>,
    cb_site_set: &HashSet<Site>,
    cb_block_set: &HashSet<usize>,
    ce: Bool,
    lo: Value,
    hi: Option<Value>,
    on_stack: &mut Vec<(Value, Option<Value>)>,
    steps: &mut usize,
) -> bool {
    if *steps >= 128 {
        return false;
    }
    *steps += 1;
    let hi = if p.wave64 {
        let Some(hv) = hi else {
            return false;
        };
        Some(hv)
    } else {
        None
    };
    if let Some(mb) = st.mask_bits(lo, hi)
        && !st.bools.meet(&[(mb, true), (ce, false)])
    {
        return true;
    }
    let key = (lo, hi);
    if on_stack.contains(&key) {
        return true;
    }
    on_stack.push(key);
    let res = 'eval: {
        // 1. Callback-internal PHI (e.g. inner waterfall loop EXEC / remaining-lanes PHI).
        if let Some(&(pb, pi)) = ir.def_phi.get(&lo) {
            if !cb_block_set.contains(&pb) {
                break 'eval false;
            }
            let hi_phi = if let Some(hv) = hi {
                let Some(&(hpb, hpi)) = ir.def_phi.get(&hv) else {
                    break 'eval false;
                };
                if hpb != pb {
                    break 'eval false;
                }
                Some(&p.blocks[pb].phis[hpi])
            } else {
                None
            };
            let lo_phi = &p.blocks[pb].phis[pi];
            let mut checked_any = false;
            for (idx, (&pred, &lo_arg)) in p.blocks[pb].preds.iter().zip(&lo_phi.args).enumerate()
            {
                if ir.rpo[pred] == usize::MAX {
                    continue;
                }
                checked_any = true;
                let hi_arg = if let Some(hp) = hi_phi {
                    let Some(&ha) = hp.args.get(idx) else {
                        break 'eval false;
                    };
                    Some(ha)
                } else {
                    None
                };
                if !cb_mask_within_ce(
                    p,
                    st,
                    ir,
                    cb_site_set,
                    cb_block_set,
                    ce,
                    lo_arg,
                    hi_arg,
                    on_stack,
                    steps,
                ) {
                    break 'eval false;
                }
            }
            break 'eval checked_any;
        }

        // 2. Callback-internal instruction writing a lane mask.
        let Some(&ds) = ir.def_inst.get(&lo) else {
            break 'eval false;
        };
        if !cb_site_set.contains(&ds) {
            break 'eval false;
        }
        if let Some(hv) = hi
            && ir.def_inst.get(&hv) != Some(&ds)
        {
            break 'eval false;
        }
        let inst = ir.inst(ds);
        let width = if p.wave64 { "_b64" } else { "_b32" };
        let is_exec_write = inst.write(Reg::S(EXEC)) == Some(lo)
            && (!p.wave64 || inst.write(Reg::S(EXEC + 1)) == hi);
        let exec_in = || -> Option<(Value, Option<Value>)> {
            let elo = inst.read(Reg::S(EXEC))?;
            let ehi = if p.wave64 {
                Some(inst.read(Reg::S(EXEC + 1))?)
            } else {
                None
            };
            Some((elo, ehi))
        };
        let read_scalar_mask = |op: &Operand| -> Option<(Value, Option<Value>)> {
            match *op {
                Operand::Scalar { code, .. } if code != crate::gfx10::NULL => {
                    let slo = inst.read(Reg::S(code))?;
                    let shi = if p.wave64 {
                        Some(inst.read(Reg::S(code + 1))?)
                    } else {
                        None
                    };
                    Some((slo, shi))
                }
                _ => None,
            }
        };
        let mut recurse = |pair: (Value, Option<Value>)| -> bool {
            cb_mask_within_ce(
                p,
                st,
                ir,
                cb_site_set,
                cb_block_set,
                ce,
                pair.0,
                pair.1,
                on_stack,
                steps,
            )
        };

        if inst.name().starts_with("v_cmpx") {
            if !is_exec_write {
                break 'eval false;
            }
            break 'eval exec_in().is_some_and(&mut recurse);
        }

        let Fields::Sop { dst, src, .. } = &inst.fields else {
            break 'eval false;
        };
        let Some(op) = inst
            .name()
            .strip_prefix("s_")
            .and_then(|s| s.strip_suffix(width))
        else {
            break 'eval false;
        };
        let is_dst_write = !is_exec_write
            && matches!(dst, Some(Operand::Scalar { code, .. }) if *code != crate::gfx10::NULL
                && inst.write(Reg::S(*code)) == Some(lo)
                && (!p.wave64 || inst.write(Reg::S(*code + 1)) == hi));

        if let Some(stem) = op.strip_suffix("_saveexec") {
            if is_dst_write {
                // `dst` receives the previous `EXEC`.
                break 'eval exec_in().is_some_and(&mut recurse);
            }
            if !is_exec_write {
                break 'eval false;
            }
            break 'eval match stem {
                "and" | "andn1" => exec_in().is_some_and(&mut recurse),
                "andn2" => src.first().and_then(read_scalar_mask).is_some_and(&mut recurse),
                "or" | "xor" => {
                    exec_in().is_some_and(&mut recurse)
                        && src.first().and_then(read_scalar_mask).is_some_and(&mut recurse)
                }
                _ => false,
            };
        }
        if let Some(stem) = op.strip_suffix("_wrexec") {
            if !is_exec_write && !is_dst_write {
                break 'eval false;
            }
            break 'eval match stem {
                "andn1" => exec_in().is_some_and(&mut recurse),
                "andn2" => src.first().and_then(read_scalar_mask).is_some_and(&mut recurse),
                _ => false,
            };
        }

        if !is_exec_write && !is_dst_write {
            break 'eval false;
        }
        match op {
            "mov" => src.first().and_then(read_scalar_mask).is_some_and(&mut recurse),
            "and" => {
                src.first().and_then(read_scalar_mask).is_some_and(&mut recurse)
                    || src.get(1).and_then(read_scalar_mask).is_some_and(&mut recurse)
            }
            "andn2" => src.first().and_then(read_scalar_mask).is_some_and(&mut recurse),
            "xor" | "or" | "cselect" => {
                src.first().and_then(read_scalar_mask).is_some_and(&mut recurse)
                    && src.get(1).and_then(read_scalar_mask).is_some_and(&mut recurse)
            }
            _ => false,
        }
    };
    on_stack.pop();
    res
}

fn callback_sites(p: &Program, cb: &Callback) -> Vec<Site> {
    match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks
            .iter()
            .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
            .collect(),
        CallbackKind::Inline { block, start, end } => {
            (*start..*end).map(|i| (*block, i)).collect()
        }
    }
}

// ---------------------------------------------------------------------------
// Step 8: Live-Out & User Accumulator Classification
// ---------------------------------------------------------------------------

/// Returns true if `inst` explicitly reads `reg` as a source operand (not merely
/// as the implicit old-destination VGPR preserved for inactive lanes).
pub(super) fn is_explicit_read(inst: &Inst, reg: Reg) -> bool {
    let op_reads = |op: &Operand| match (*op, reg) {
        (Operand::Vector { reg: r, dwords }, Reg::V(q)) => q >= r && q < r + u16::from(dwords),
        (Operand::Scalar { code: c, dwords }, Reg::S(q)) if c != crate::gfx10::NULL => {
            q >= c && q < c + dwords
        }
        _ => false,
    };
    let op_reads_indexed = |op: &Operand| match (*op, reg) {
        (Operand::Vector { reg: r, .. }, Reg::V(q)) => q >= r,
        _ => false,
    };
    let name = inst.name();
    let src_indexed = matches!(
        name,
        "v_movrels_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"
    );
    let dst_indexed = matches!(
        name,
        "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32"
    );
    // Read-modify-write instructions read their dst as an operand too.
    let rmw = matches!(
        name,
        "v_fmac_f32"
            | "v_mac_f32"
            | "v_mac_legacy_f32"
            | "v_fmac_f16"
            | "v_mac_f16"
            | "v_pk_fmac_f16"
            | "v_dot2c_f32_f16"
            | "v_dot4c_i32_i8"
            | "v_writelane_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
            | "v_swap_b32"
    ) || name.starts_with("v_interp_p2")
        || name.contains("atomic")
        || name.contains("wrxchg")
        || name.contains("inc_rtn")
        || name.contains("dec_rtn")
        || name.contains("movrel")
        || name.contains("swaprel");
    match &inst.fields {
        Fields::Valu(v) => {
            v.src.iter().enumerate().any(|(idx, op)| {
                if idx == 0 && src_indexed {
                    op_reads_indexed(op)
                } else {
                    op_reads(op)
                }
            }) || (rmw
                && v.dst.as_ref().is_some_and(|op| {
                    if dst_indexed {
                        op_reads_indexed(op)
                    } else {
                        op_reads(op)
                    }
                }))
        }
        Fields::Sop { src, .. } => src.iter().any(op_reads),
        Fields::Smem { base, soffset, data, .. } => {
            op_reads(base)
                || op_reads(soffset)
                || (name.contains("store") && data.as_ref().is_some_and(op_reads))
        }
        Fields::Flat { addr, data, saddr, .. } => {
            addr.as_ref().is_some_and(op_reads)
                || saddr.as_ref().is_some_and(op_reads)
                || data.as_ref().is_some_and(op_reads)
        }
        Fields::Buffer { data, addr, rsrc, soffset, .. } => {
            op_reads(addr)
                || op_reads(rsrc)
                || op_reads(soffset)
                || ((name.contains("store") || name.contains("atomic"))
                    && data.as_ref().is_some_and(op_reads))
        }
        Fields::Image { data, addr, rsrc, sampler, .. } => {
            addr.iter().any(op_reads)
                || op_reads(rsrc)
                || sampler.as_ref().is_some_and(op_reads)
                || ((name.contains("store") || name.contains("atomic")) && op_reads(data))
        }
        Fields::Ds { dst, addr, data, .. } => {
            addr.as_ref().is_some_and(op_reads)
                || data.iter().any(op_reads)
                || (rmw && dst.as_ref().is_some_and(op_reads))
        }
        Fields::Vintrp { dst, src, .. } => {
            op_reads(src) || (name.starts_with("v_interp_p2") && op_reads(dst))
        }
        Fields::Exp { src, .. } => src.iter().flatten().any(op_reads),
        Fields::Sopp { .. } => false,
    }
}

/// Returns true if `inst` uses `val` purely as a lane-mask operand (handled by
/// `Structured::masks`, never lowered via `Lower::i32_of`), OR if `inst` is a
/// pure lane-mask instruction (`s_mov_b32/64 exec`, `s_and/or/xor/andn2` whose
/// result is itself a tracked lane mask).
fn is_lane_mask_only_read(
    st: &crate::structure::Structured,
    inst: &Inst,
    reg: Reg,
    val: Value,
) -> bool {
    let is_mask_val = st.masks.contains_key(&val) || st.highs.contains_key(&val);
    if !is_mask_val {
        return false;
    }
    let name = inst.name();
    // `v_cndmask_b32` src[2] and `v_add/sub_co_ci` src[2] are lane masks!
    if matches!(name, "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32")
        && let Fields::Valu(v) = &inst.fields
        && let Some(op) = v.src.get(2)
        && matches!((*op, reg), (Operand::Scalar { code, dwords }, Reg::S(q)) if q >= code && q < code + dwords)
    {
        return true;
    }
    // Pure scalar lane-mask operations whose outputs are ALL EXEC/SCC/tracked masks.
    if matches!(
        name,
        "s_mov_b32"
            | "s_mov_b64"
            | "s_and_b32"
            | "s_and_b64"
            | "s_or_b32"
            | "s_or_b64"
            | "s_xor_b32"
            | "s_xor_b64"
            | "s_andn2_b32"
            | "s_andn2_b64"
            | "s_orn2_b32"
            | "s_orn2_b64"
            | "s_nand_b32"
            | "s_nand_b64"
            | "s_nor_b32"
            | "s_nor_b64"
            | "s_xnor_b32"
            | "s_xnor_b64"
            | "s_not_b32"
            | "s_not_b64"
            | "s_and_saveexec_b32"
            | "s_and_saveexec_b64"
            | "s_or_saveexec_b32"
            | "s_or_saveexec_b64"
            | "s_xor_saveexec_b32"
            | "s_xor_saveexec_b64"
            | "s_andn2_saveexec_b32"
            | "s_andn2_saveexec_b64"
            | "s_andn2_wrexec_b32"
            | "s_andn2_wrexec_b64"
            | "s_cselect_b32"
            | "s_cselect_b64"
            | "s_wqm_b32"
            | "s_wqm_b64"
    ) {
        let all_mask_writes = inst.writes.iter().all(|&(r, w)| {
            matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                || r == Reg::Scc
                || st.masks.contains_key(&w)
                || st.highs.contains_key(&w)
        });
        if all_mask_writes {
            return true;
        }
    }
    false
}

/// A conjunction of `(Bool, polarity)` clauses holding at an observation site
/// (capped at 24 literals; fewer literals = strictly weaker = 100% sound).
#[derive(Debug, Clone, PartialEq, Eq)]
struct ClauseSet(Vec<(Bool, bool)>);

impl ClauseSet {
    fn from_pair(a: Bool, b: Bool) -> Self {
        let mut v = Vec::with_capacity(2);
        if a != Bool::TRUE {
            v.push((a, true));
        }
        if b != Bool::TRUE && b != a {
            v.push((b, true));
        }
        Self(v)
    }

    fn with_lit(&self, b: Bool, pol: bool) -> Self {
        if (b == Bool::TRUE && pol) || (b == Bool::FALSE && !pol) {
            return self.clone();
        }
        if self.0.contains(&(b, pol)) || self.0.len() >= 24 {
            return self.clone();
        }
        let mut v = self.0.clone();
        v.push((b, pol));
        Self(v)
    }

    fn meets_with(
        &self,
        st: &crate::structure::Structured,
        extra: &[(Bool, bool)],
        meets: &mut crate::structure::Meets,
    ) -> bool {
        let mut all = Vec::with_capacity(self.0.len() + extra.len());
        all.extend_from_slice(&self.0);
        for &(b, p) in extra {
            if !((b == Bool::TRUE && p) || (b == Bool::FALSE && !p)) {
                all.push((b, p));
            }
        }
        if all.is_empty() {
            return true;
        }
        st.bools.meet_seen(&all, meets)
    }
}

/// Disjunctive observation-condition lattice per SSA value:
/// - `Disj(sets)`: every live observation of `v` so far satisfies at least one
///   conjunction in `sets` (capped at 6 distinct sets before widening to `Any`).
/// - `Any`: `v` may be observed unconditionally.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ObsState {
    Disj(Vec<ClauseSet>),
    Any,
}

impl ObsState {
    fn single(cs: ClauseSet) -> Self {
        if cs.0.is_empty() {
            Self::Any
        } else {
            Self::Disj(vec![cs])
        }
    }

    /// Merges `cs` into `self`; returns `true` if `self` grew.
    fn merge_clause(&mut self, cs: ClauseSet) -> bool {
        if cs.0.is_empty() {
            if matches!(self, Self::Any) {
                return false;
            }
            *self = Self::Any;
            return true;
        }
        match self {
            Self::Any => false,
            Self::Disj(sets) => {
                if sets.contains(&cs) {
                    return false;
                }
                if sets.len() >= 16 {
                    *self = Self::Any;
                    return true;
                }
                sets.push(cs);
                true
            }
        }
    }
}

/// Computes the exact set of SSA values that are genuinely read by live
/// instructions outside `loop_blocks`, using `Structured`'s BDD (`st.bools`) to:
/// 1. Prune dead implicit old-dst VGPR reads on guarded overwrites whose results
///    are never observed by inactive lanes (recording `!def_g` on `old_v`!); and
/// 2. Prune impossible incoming PHI edges (e.g. `s_andn2` else-branch reads
///    after a merge PHI whose `then` arm ran the BVH loop!).
fn compute_live_outside(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
) -> HashSet<Value> {
    let mut obs: HashMap<Value, ObsState> = HashMap::new();
    let mut work: Vec<Value> = Vec::new();
    let mut meets = crate::structure::Meets::default();

    let mark = |obs: &mut HashMap<Value, ObsState>, work: &mut Vec<Value>, val: Value, cs: ClauseSet| {
        match obs.get_mut(&val) {
            None => {
                obs.insert(val, ObsState::single(cs));
                work.push(val);
            }
            Some(prev) => {
                if prev.merge_clause(cs) {
                    work.push(val);
                }
            }
        }
    };

    // 1. Seed with genuine explicit data reads of reachable instructions outside
    //    `loop_blocks` and `other_skipped`, PLUS entry inputs of other lifted queries!
    for &(sv, sb) in other_seeds {
        if !loop_blocks.contains(&sb) && ir.rpo[sb] != usize::MAX {
            mark(&mut obs, &mut work, sv, ClauseSet::from_pair(st.reach[sb], Bool::TRUE));
        }
    }
    for (b, block) in ir.p.blocks.iter().enumerate() {
        if loop_blocks.contains(&b) || other_skipped.contains(&b) || ir.rpo[b] == usize::MAX {
            continue;
        }
        let reach = st.reach[b];
        for (i, inst) in block.insts.iter().enumerate() {
            if other_dead_sites.contains(&(b, i)) {
                continue;
            }
            if matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().all(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1))
            {
                continue;
            }
            let guard = st.guards[b][i].unwrap_or(Bool::TRUE);
            let cs = ClauseSet::from_pair(reach, guard);
            for &(reg, val) in &inst.reads {
                if matches!(reg, Reg::S(c) if c == EXEC || c == EXEC + 1) || reg == Reg::Scc {
                    continue;
                }
                if is_lane_mask_only_read(st, inst, reg, val) {
                    continue;
                }
                if is_explicit_read(inst, reg) {
                    mark(&mut obs, &mut work, val, cs.clone());
                }
            }
        }
    }

    // Helper: returns true if `b`'s BDD support contains any atom defined at RPO >= `min_rpo`
    // (redefined inside a loop headed at `min_rpo`, so it must be forgotten across backedges).
    let bool_has_atom_at_or_after = |b: Bool, min_rpo: usize| -> bool {
        st.bools.support(b).into_iter().any(|atom| match atom {
            Atom::Lane(av)
            | Atom::Uniform(av)
            | Atom::Phi(av)
            | Atom::Quad(av)
            | Atom::Opaque(av) => ir.def_block.get(&av).is_some_and(|&db| ir.rpo[db] >= min_rpo),
            Atom::Constant(_) => false,
        })
    };

    // 2. Fixed-point backward propagation through:
    //    (a) PHIs outside `loop_blocks` (checking BDD satisfiability of each
    //        disjunct of `v_obs` against the incoming edge condition!), and
    //    (b) Guarded overwrites outside `loop_blocks` whose written value CAN be
    //        observed when the instruction's guard is FALSE (attaching `!def_g`!).
    while let Some(v) = work.pop() {
        let Some(v_obs) = obs.get(&v).cloned() else { continue };
        if ir.def_block.get(&v).is_some_and(|b| loop_blocks.contains(b)) {
            continue;
        }
        if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            let block = &ir.p.blocks[pb];
            let phi = &block.phis[pi];
            // Skip pure lane-mask PHIs (tracked by `Structured::phi_masks`).
            if st.masks.contains_key(&v) || st.highs.contains_key(&v) {
                continue;
            }
            for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
                if ir.rpo[pred] == usize::MAX {
                    continue;
                }
                let mut edge_extra = Vec::with_capacity(2);
                if st.reach[pred] != Bool::TRUE {
                    edge_extra.push((st.reach[pred], true));
                }
                match st.exits[pred] {
                    LaneExit::Branch { when, taken, not_taken } if taken == pb && not_taken != pb => {
                        if when != Bool::TRUE
                            && (!st.wide.contains(&pred)
                                || st.wave_any.get(pred).copied().flatten() == Some(false))
                        {
                            edge_extra.push((when, true));
                        }
                    }
                    LaneExit::Branch { when, taken, not_taken } if not_taken == pb && taken != pb => {
                        if when != Bool::FALSE
                            && (!st.wide.contains(&pred)
                                || st.wave_any.get(pred).copied().flatten() == Some(true))
                        {
                            edge_extra.push((when, false));
                        }
                    }
                    _ => {}
                }
                let forward = ir.rpo[pred] < ir.rpo[pb];
                match &v_obs {
                    ObsState::Any => {
                        if edge_extra.is_empty() || st.bools.meet_seen(&edge_extra, &mut meets) {
                            mark(&mut obs, &mut work, arg, ClauseSet(edge_extra));
                        }
                    }
                    ObsState::Disj(sets) => {
                        for cs in sets {
                            if forward {
                                if !cs.meets_with(st, &edge_extra, &mut meets) {
                                    continue;
                                }
                                let mut next = cs.clone();
                                for &(b, pol) in &edge_extra {
                                    next = next.with_lit(b, pol);
                                }
                                mark(&mut obs, &mut work, arg, next);
                            } else {
                                // Across a backedge (`pred -> pb`), forget atoms born at or after
                                // `pb` (`rpo >= ir.rpo[pb]`) so cross-iteration predicates never
                                // falsely contradict (e.g., `(!stay) && stay == UNSAT`).
                                let inv_lits: Vec<(Bool, bool)> = cs
                                    .0
                                    .iter()
                                    .copied()
                                    .filter(|&(b, _)| !bool_has_atom_at_or_after(b, ir.rpo[pb]))
                                    .collect();
                                let inv_cs = ClauseSet(inv_lits);
                                if !inv_cs.meets_with(st, &edge_extra, &mut meets) {
                                    continue;
                                }
                                let mut next = inv_cs;
                                for &(b, pol) in &edge_extra {
                                    next = next.with_lit(b, pol);
                                }
                                mark(&mut obs, &mut work, arg, next);
                            }
                        }
                    }
                }
            }
        } else if let Some(&site) = ir.def_inst.get(&v) {
            // Only guarded instructions preserve an implicit old-dst VGPR!
            let Some(def_g) = st.guards[site.0][site.1] else {
                continue;
            };
            let inst = ir.inst(site);
            let mut old_vals = Vec::new();
            for &(wreg, wval) in &inst.writes {
                if wval == v
                    && let Some(old_v) = inst.read(wreg)
                    && !is_explicit_read(inst, wreg)
                {
                    old_vals.push(old_v);
                }
            }
            if old_vals.is_empty() {
                continue;
            }
            match &v_obs {
                ObsState::Any => {
                    let cs = ClauseSet(vec![(def_g, false)]);
                    for old_v in old_vals {
                        mark(&mut obs, &mut work, old_v, cs.clone());
                    }
                }
                ObsState::Disj(sets) => {
                    for cs in sets {
                        if !cs.meets_with(st, &[(def_g, false)], &mut meets) {
                            continue;
                        }
                        let next_cs = cs.with_lit(def_g, false);
                        for &old_v in &old_vals {
                            mark(&mut obs, &mut work, old_v, next_cs.clone());
                        }
                    }
                }
            }
        }
    }

    obs.into_keys().collect()
}

#[allow(clippy::too_many_arguments)]
fn classify_live_outs(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    header: usize,
    _latch: usize,
    _exit: usize,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
    other_dead_sites: &HashSet<Site>,
    other_seeds: &[(Value, usize)],
    origin_vals: &[Value; 3],
    dir_vals: &[Value; 3],
    tmax_val: Value,
    tmax_phi: Option<Value>,
    tri: &TriHitInfo,
) -> Result<
    (
        Vec<(Value, LiveOutKind, Option<Value>)>,
        Vec<Accumulator>,
        HashSet<Value>,
        HashSet<Value>,
    ),
    String,
> {
    let p = ir.p;
    let live_outside = compute_live_outside(
        ir,
        st,
        loop_blocks,
        other_skipped,
        other_dead_sites,
        other_seeds,
    );

    // Collect EVERY SSA value defined inside `loop_blocks` that is referenced
    // anywhere outside `loop_blocks` (genuine reads go through full classification;
    // dead PHI-only args get `LiveOutKind::DeadZero` so `fill_phis` stays happy!).
    let mut live_out_vals: BTreeSet<Value> = BTreeSet::new();
    let mut dead_phi_args: BTreeSet<Value> = BTreeSet::new();
    for &b in loop_blocks {
        for phi in &p.blocks[b].phis {
            if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                continue;
            }
            if live_outside.contains(&phi.value) {
                live_out_vals.insert(phi.value);
            } else if is_used_outside(ir, phi.value, loop_blocks) {
                dead_phi_args.insert(phi.value);
            }
        }
        for inst in &p.blocks[b].insts {
            for &(r, w) in &inst.writes {
                if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || r == Reg::Scc {
                    continue;
                }
                if live_outside.contains(&w) {
                    live_out_vals.insert(w);
                } else if is_used_outside(ir, w, loop_blocks) {
                    dead_phi_args.insert(w);
                }
            }
        }
    }

    // Build sets of values inside `loop_blocks` corresponding to each known
    // committed state slot (starting from its header PHI and following copies/PHIs
    // inside `loop_blocks` that preserve that register down to `latch`).
    let mut live_outs: Vec<(Value, LiveOutKind, Option<Value>)> = Vec::new();
    let mut accumulators: Vec<Accumulator> = Vec::new();
    let mut acc_by_phi: HashMap<Value, usize> = HashMap::new();
    let mut committed_inst_vals: HashSet<Value> = HashSet::new();
    let mut committed_tri_vals: HashSet<Value> = HashSet::new();

    // Map EVERY back-edge value (from any predecessor of `header` inside `loop_blocks`) -> `header_phi`.
    let back_edge_indices: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .enumerate()
        .filter(|&(_, q)| loop_blocks.contains(q))
        .map(|(i, _)| i)
        .collect();
    if back_edge_indices.is_empty() {
        return Err("no back-edge pred in header preds".to_owned());
    }
    let mut back_to_header_phi: HashMap<Value, Value> = HashMap::new();
    for phi in &p.blocks[header].phis {
        for &bi in &back_edge_indices {
            back_to_header_phi.insert(phi.args[bi], phi.value);
        }
        back_to_header_phi.insert(phi.value, phi.value);
    }

    // Identify iteration-overflow flag & counter values:
    //  - `v_cndmask_b32(..., 0, -1, ...)`
    //  - `s_add_i32 s_iter, s_iter, 1`
    //  - `v_add_nc_u32 v_iter, 1, v_iter` (Template B per-lane iteration counter!)
    let is_iter_inst = |v: Value| -> bool {
        let vs = strip_plain_mov(ir, st, v);
        let Some(&site) = ir.def_inst.get(&vs) else {
            return false;
        };
        let inst = ir.inst(site);
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() >= 2
            && is_plain_valu(val)
            && const_u32(&val.src[0]) == Some(0)
            && const_u32(&val.src[1]) == Some(u32::MAX)
        {
            return true;
        }
        if inst.name() == "s_add_i32"
            && let Fields::Sop { src, .. } = &inst.fields
            && src.len() >= 2
            && const_u32(&src[1]) == Some(1)
        {
            return true;
        }
        if inst.name() == "v_add_nc_u32"
            && let Fields::Valu(val) = &inst.fields
            && val.src.len() >= 2
            && is_plain_valu(val)
            && (const_u32(&val.src[0]) == Some(1) || const_u32(&val.src[1]) == Some(1))
        {
            return true;
        }
        false
    };
    let cb_site_set: HashSet<Site> = tri
        .callback
        .as_ref()
        .map(|cb| callback_sites(p, cb).into_iter().collect())
        .unwrap_or_default();
    let mut iter_counter_phis: HashSet<Value> = HashSet::new();
    for phi in &p.blocks[header].phis {
        if back_edge_indices
            .iter()
            .any(|&bi| is_iter_inst(phi.args[bi]))
        {
            iter_counter_phis.insert(phi.value);
        }
    }
    // Also detect loop-carried iteration counters whose back-edge passes through
    // inner-loop / box-join merge PHIs (`v_add_nc_u32 v_iter, 1, v_iter` or
    // `s_add_i32 s_iter, s_iter, 1` outside callback, reading & feeding the same header PHI)!
    for &b in loop_blocks {
        if b != header && tri.hit_and_cb_blocks.contains(&b) {
            continue;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if cb_site_set.contains(&(b, i)) {
                continue;
            }
            let src_val = match (inst.name(), &inst.fields) {
                ("v_add_nc_u32", Fields::Valu(val)) if val.src.len() >= 2 => {
                    if const_u32(&val.src[0]) == Some(1) {
                        read_op(inst, &val.src[1])
                    } else if const_u32(&val.src[1]) == Some(1) {
                        read_op(inst, &val.src[0])
                    } else {
                        None
                    }
                }
                ("s_add_i32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    if const_u32(&src[1]) == Some(1) {
                        read_op(inst, &src[0])
                    } else if const_u32(&src[0]) == Some(1) {
                        read_op(inst, &src[1])
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(sv) = src_val
                && let Some(w) = primary_write(inst)
                && let Some(hp) = ir.trace_to_header_phi(sv, header, loop_blocks)
                && find_updated_header_phis(ir, st, w, header, loop_blocks).contains(&hp)
            {
                iter_counter_phis.insert(hp);
            }
        }
    }

    for v in live_out_vals {
        // Resolve `v` to a header PHI if it's carried around the loop.
        let header_phi = back_to_header_phi
            .get(&v)
            .copied()
            .or_else(|| {
                // Check if `v` is a PHI at a merge inside `loop_blocks` that feeds a header PHI.
                find_updated_header_phi(ir, st, v, header, loop_blocks)
            });

        if is_iter_inst(v) || header_phi.is_some_and(|hp| iter_counter_phis.contains(&hp)) {
            live_outs.push((v, LiveOutKind::IterOverflowZero, None));
            continue;
        }

        if let Some(hp) = header_phi {
            if tmax_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedRayT, Some(hp)));
                continue;
            }
            if tri.hit_tri_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedHitSentinel, Some(hp)));
                committed_tri_vals.insert(v);
                continue;
            }
            if tri.hit_inst_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedHitSentinel, Some(hp)));
                committed_inst_vals.insert(v);
                continue;
            }
            if tri.hit_u_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedBaryU, Some(hp)));
                continue;
            }
            if tri.hit_v_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedBaryV, Some(hp)));
                continue;
            }
            if tri.hit_ff_phi == Some(hp) {
                live_outs.push((v, LiveOutKind::CommittedFrontFace, Some(hp)));
                continue;
            }
            if tri.flags_phi == Some(hp)
                && is_only_implicit_old_dst_outside(ir, v, loop_blocks, other_skipped)
            {
                live_outs.push((v, LiveOutKind::DeadZero, None));
                continue;
            }
            // Check loop-invariant header PHIs (e.g. `origin`/`dir` carried across the loop)
            // BEFORE scratch/dead classification so live ray inputs are never zeroed!
            if is_invariant_header_phi(ir, st, hp, header, &back_edge_indices, loop_blocks) {
                live_outs.push((v, LiveOutKind::PreLoopInit(hp), Some(hp)));
                continue;
            }
            // Otherwise, if there is a non-opaque callback, check if `hp` is a
            // user callback accumulator (modified inside `callback`!).
            if let Some(cb) = &tri.callback
                && let Some(next_val) =
                    find_callback_accumulator_next(ir, st, header, hp, v, cb, loop_blocks)
            {
                let acc_idx = if let Some(&idx) = acc_by_phi.get(&hp) {
                    accumulators[idx].out_vals.push(v);
                    idx
                } else {
                    let idx = accumulators.len();
                    acc_by_phi.insert(hp, idx);
                    let in_loop_vals: Vec<Value> = expand_forward_in_loop(ir, hp, header, loop_blocks)
                        .into_iter()
                        .collect();
                    accumulators.push(Accumulator {
                        header_phi: hp,
                        in_loop_vals,
                        next_val,
                        out_vals: vec![v],
                    });
                    idx
                };
                live_outs.push((v, LiveOutKind::Accumulator(acc_idx), Some(hp)));
                continue;
            }
        }

        // Also catch non-PHI copies inside `loop_blocks` of pre-loop values / invariant header PHIs!
        if let Some(init_v) = find_invariant_preloop_source(ir, st, v, header, &back_edge_indices, loop_blocks) {
            live_outs.push((v, LiveOutKind::PreLoopInit(init_v), header_phi));
            continue;
        }

        // Collect all values associated with ray inputs so `is_pure_bvh_internal_scratch`
        // can NEVER classify modified or copied ray inputs as dead BVH scratch!
        let mut ray_input_vals = HashSet::new();
        for &rv in origin_vals.iter().chain(dir_vals.iter()).chain(std::iter::once(&tmax_val)) {
            ray_input_vals.insert(rv);
            ray_input_vals.insert(ir.strip_mov(rv));
            if let Some(hp) = ir.trace_to_header_phi(rv, header, loop_blocks) {
                ray_input_vals.extend(expand_forward_in_loop(ir, hp, header, loop_blocks));
            }
        }
        // Any mutated back-edge input to a ray-input header PHI (`origin`/`dir`/`tmax`)
        // is also a live ray state value, never dead BVH-internal scratch.
        for phi in &p.blocks[header].phis {
            if ray_input_vals.contains(&phi.value) {
                for &bi in &back_edge_indices {
                    if let Some(&arg) = phi.args.get(bi) {
                        ray_input_vals.insert(arg);
                        ray_input_vals.insert(ir.strip_mov(arg));
                    }
                }
            }
        }

        // Check if `v` is a scalar lane mask / EXEC-saved register only read by
        // `Structured` (e.g. `s_andn2_b32 s_active, s_active, exec`) — skip if
        // every outside use is in a `Structured` mask or `s_mov_b32 exec, ...`.
        if is_only_exec_or_dead_outside(ir, v, loop_blocks) {
            continue;
        }

        // Check if `v` is provably BVH-internal traversal scratch (its definitions
        // inside `loop_blocks` lie strictly outside `tri.hit_and_cb_blocks` — e.g.
        // wave-stack `v_writelane_b32` or box-sort scratch VGPRs that only appear
        // live outside because a post-loop register-allocated array slot like
        // `for (i=0..4) v_cndmask(arr[1], arr[1], x, i==1)` leaves its initial
        // register value uninitialized on iteration 0!).
        if header_phi.is_none_or(|hp| !ray_input_vals.contains(&hp))
            && (is_pure_bvh_internal_scratch(
                ir,
                v,
                header,
                loop_blocks,
                &tri.hit_and_cb_blocks,
                &ray_input_vals,
            ) || is_only_implicit_old_dst_outside(ir, v, loop_blocks, other_skipped))
        {
            live_outs.push((v, LiveOutKind::DeadZero, None));
            continue;
        }

        let def_desc = match ir.def_inst.get(&v) {
            Some(&s) => format!("B{}:{} ({})", s.0, s.1, ir.inst(s).name()),
            None => match ir.def_phi.get(&v) {
                Some(&(b, pi)) => format!("PHI B{b}:{pi} ({:?})", p.blocks[b].phis[pi].reg),
                None => "unknown".to_owned(),
            },
        };
        if std::env::var("VICTORY_HW_RT_WHY").ok().as_deref() == Some("2") {
            let mut udesc = Vec::new();
            if let Some(us) = ir.inst_uses.get(&v) {
                for &(ub, ui) in us {
                    if !loop_blocks.contains(&ub) && !other_skipped.contains(&ub) {
                        udesc.push(format!("inst B{ub}:{ui}({})", ir.inst((ub, ui)).name()));
                    }
                }
            }
            if let Some(ps) = ir.phi_uses.get(&v) {
                for &(pb, pi) in ps {
                    if !loop_blocks.contains(&pb) && !other_skipped.contains(&pb) {
                        udesc.push(format!("phi B{pb}:{pi}({:?})", p.blocks[pb].phis[pi].reg));
                    }
                }
            }
            eprintln!("  HWRT-WHY2 live-out {v:?} ({def_desc}) outside uses: {udesc:?}");
        }
        return Err(format!("unrecognized live-out value {v:?} ({def_desc})"));
    }

    // Also include any user callback accumulator that is read/written inside the
    // callback even if it wasn't live-out (just in case it's carried across
    // multiple `Proceed()` calls internally).
    if let Some(cb) = &tri.callback {
        let cb_sites_set: HashSet<Site> = callback_sites(p, cb).into_iter().collect();
        let mut cb_bound_vals: HashSet<Value> = HashSet::from([cb.cand_t, cb.committed_t_old]);
        cb_bound_vals.extend(
            [
                cb.cand_inv_d,
                cb.cand_u,
                cb.cand_v,
                cb.cand_ff,
                cb.committed_tri_old,
                cb.committed_inst_old,
                cb.committed_u_old,
                cb.committed_v_old,
                cb.committed_ff_old,
            ]
            .into_iter()
            .flatten(),
        );
        cb_bound_vals.extend(&cb.cand_tris);
        cb_bound_vals.extend(&cb.cand_insts);
        cb_bound_vals.extend(&cb.cand_flags);
        for phi in &p.blocks[header].phis {
            let hp = phi.value;
            if tmax_phi == Some(hp)
                || tri.hit_tri_phi == Some(hp)
                || tri.hit_inst_phi == Some(hp)
                || tri.hit_u_phi == Some(hp)
                || tri.hit_v_phi == Some(hp)
                || tri.hit_ff_phi == Some(hp)
                || tri.flags_phi == Some(hp)
                || acc_by_phi.contains_key(&hp)
                || matches!(phi.reg, Reg::S(_))
            {
                continue;
            }
            // Check if `hp` (or any non-prebound in-loop copy / inner_header PHI of `hp`)
            // is meaningfully read inside `cb_sites_set`!
            let expanded = expand_forward_in_loop(ir, hp, header, loop_blocks);
            let read_in_cb = expanded.iter().any(|ev| {
                !cb_bound_vals.contains(ev)
                    && ir.inst_uses.get(ev).is_some_and(|uses| {
                        uses.iter().any(|&u| {
                            if !cb_sites_set.contains(&u) {
                                return false;
                            }
                            let ui = ir.inst(u);
                            ui.reads.iter().any(|&(rr, rv)| {
                                rv == *ev
                                    && (is_explicit_read(ui, rr)
                                        || st.guards[u.0][u.1].is_some()
                                        || !unconditionally_overwrites_vgpr_32_shape(ui))
                            })
                        })
                    })
            });
            if read_in_cb {
                if !val_has_explicit_read(ir, st, hp)
                    || is_invariant_header_phi(ir, st, hp, header, &back_edge_indices, loop_blocks)
                {
                    continue;
                }
                let tri_merge_block = match &cb.kind {
                    CallbackKind::Blocks { merge_block, .. } => *merge_block,
                    CallbackKind::Inline { block, .. } => *block,
                };
                let post_merge_reachable =
                    compute_post_merge_reachable(p, ir, header, tri_merge_block, loop_blocks);
                let mut found_next: Option<Value> = None;
                let mut valid_acc = true;
                let mut touches_cb = false;
                for &bi in &back_edge_indices {
                    let back_pred = p.blocks[header].preds[bi];
                    let back_val = phi.args[bi];
                    if let Some(next_val) =
                        find_callback_accumulator_next(ir, st, header, hp, back_val, cb, loop_blocks)
                    {
                        match found_next {
                            None => found_next = Some(next_val),
                            Some(prev) if prev == next_val => {}
                            Some(_) => {
                                valid_acc = false;
                                break;
                            }
                        }
                    } else {
                        if value_touches_cb_sites(
                            ir,
                            st,
                            back_val,
                            header,
                            &cb_sites_set,
                            loop_blocks,
                        ) {
                            touches_cb = true;
                        }
                        if post_merge_reachable.contains(&back_pred)
                            || strip_plain_mov(ir, st, back_val) != hp
                        {
                            valid_acc = false;
                            break;
                        }
                    }
                }
                if valid_acc && let Some(next_val) = found_next {
                    let idx = accumulators.len();
                    acc_by_phi.insert(hp, idx);
                    let in_loop_vals: Vec<Value> = expanded.into_iter().collect();
                    accumulators.push(Accumulator {
                        header_phi: hp,
                        in_loop_vals,
                        next_val,
                        out_vals: Vec::new(),
                    });
                } else if touches_cb {
                    return Err(format!(
                        "callback accumulator PHI {:?} update does not dominate callback exit",
                        hp
                    ));
                } else {
                    return Err(format!(
                        "non-invariant header PHI {:?} read inside callback is not a callback-only accumulator",
                        hp
                    ));
                }
            }
        }
    }

    // Bind dead non-pruned SSA PHI args to 0 so `fill_phis` never sees missing values.
    for dv in dead_phi_args {
        live_outs.push((dv, LiveOutKind::DeadZero, None));
    }

    Ok((live_outs, accumulators, committed_inst_vals, committed_tri_vals))
}

/// Returns true if `hp` is a `header` PHI whose every back-edge reduces cleanly
/// back to `hp` (or external entry inputs matching all entry predecessors) without
/// any in-loop mutation.
fn is_invariant_header_phi(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    hp: Value,
    header: usize,
    back_edge_indices: &[usize],
    loop_blocks: &HashSet<usize>,
) -> bool {
    let Some(&(b, pi)) = ir.def_phi.get(&hp) else {
        return false;
    };
    if b != header {
        return false;
    }
    let phi = &ir.p.blocks[b].phis[pi];
    let entry_vals: Vec<Value> = ir.p.blocks[b]
        .preds
        .iter()
        .zip(&phi.args)
        .filter(|&(pr, _)| !loop_blocks.contains(pr) && ir.rpo[*pr] != usize::MAX)
        .map(|(_, &arg)| strip_plain_mov(ir, st, arg))
        .collect();
    if entry_vals.is_empty() {
        return false;
    }
    let single_entry = entry_vals.iter().all(|&ev| ev == entry_vals[0]).then_some(entry_vals[0]);

    for &bi in back_edge_indices {
        let mut seen = HashSet::from([hp]);
        let mut work = vec![phi.args[bi]];
        while let Some(v) = work.pop() {
            if v == hp || single_entry == Some(v) || single_entry == Some(strip_plain_mov(ir, st, v)) {
                continue;
            }
            if !seen.insert(v) || seen.len() > 128 {
                return false;
            }
            if let Some(&site) = ir.def_inst.get(&v) {
                if !loop_blocks.contains(&site.0) || st.guards[site.0][site.1].is_some() {
                    return false;
                }
                let inst = ir.inst(site);
                let src = match (inst.name(), &inst.fields) {
                    ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 && is_plain_valu(val) => {
                        read_op(inst, &val.src[0])
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                        read_op(inst, &src[0])
                    }
                    _ => None,
                };
                match src {
                    Some(s) => work.push(s),
                    None => return false,
                }
            } else if let Some(&(pb, pii)) = ir.def_phi.get(&v) {
                if !loop_blocks.contains(&pb) || pb == header {
                    return false;
                }
                for &arg in &ir.p.blocks[pb].phis[pii].args {
                    work.push(arg);
                }
            } else {
                return false;
            }
        }
    }
    true
}

/// Checks if `start` inside `loop_blocks` (via moves and in-loop PHIs) resolves
/// uniquely to an invariant `header` PHI or a dominating pre-loop SSA value.
fn find_invariant_preloop_source(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    header: usize,
    back_edge_indices: &[usize],
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    let mut resolved: Option<Value> = None;
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if seen.len() > 128 {
            return None;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            if !loop_blocks.contains(&site.0) {
                if !ir.dominates(site.0, header) {
                    return None;
                }
                match resolved {
                    None => resolved = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => return None,
                }
                continue;
            }
            if st.guards[site.0][site.1].is_some() {
                return None;
            }
            let inst = ir.inst(site);
            let src = match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 && is_plain_valu(val) => {
                    read_op(inst, &val.src[0])
                }
                ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => read_op(inst, &src[0]),
                _ => None,
            }?;
            work.push(src);
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if !loop_blocks.contains(&pb) {
                if !ir.dominates(pb, header) {
                    return None;
                }
                match resolved {
                    None => resolved = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => return None,
                }
                continue;
            }
            if pb == header {
                if !is_invariant_header_phi(ir, st, v, header, back_edge_indices, loop_blocks) {
                    return None;
                }
                match resolved {
                    None => resolved = Some(v),
                    Some(prev) if prev == v => {}
                    Some(_) => return None,
                }
                continue;
            }
            for &arg in &ir.p.blocks[pb].phis[pi].args {
                work.push(arg);
            }
        } else {
            return None;
        }
    }
    resolved
}

/// Returns true if `start` (defined inside `loop_blocks`) is produced solely by
/// BVH-internal traversal instructions outside `hit_and_cb_blocks` (never written
/// inside triangle-hit commit or callback blocks, never touching live ray inputs
/// or invariant header values), proving its value is dead scratch.
fn is_pure_bvh_internal_scratch(
    ir: &IrIndex<'_>,
    start: Value,
    header: usize,
    loop_blocks: &HashSet<usize>,
    hit_and_cb_blocks: &HashSet<usize>,
    ray_input_vals: &HashSet<Value>,
) -> bool {
    let mut visited = HashSet::new();
    let mut work = vec![start];
    let mut saw_bvh_internal_def = false;
    let mut touches_preloop_or_header = false;
    while let Some(v) = work.pop() {
        if ray_input_vals.contains(&v) || ray_input_vals.contains(&ir.strip_mov(v)) {
            return false;
        }
        if !visited.insert(v) {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            if !loop_blocks.contains(&site.0) {
                touches_preloop_or_header = true;
                continue;
            }
            if hit_and_cb_blocks.contains(&site.0) {
                return false;
            }
            let inst = ir.inst(site);
            if matches!(
                inst.name(),
                "v_mov_b32" | "s_mov_b32" | "s_mov_b64" | "v_cndmask_b32" | "s_cselect_b32" | "s_cselect_b64"
            ) {
                for &(r, rv) in &inst.reads {
                    if !matches!(r, Reg::Scc)
                        && !matches!(r, Reg::S(c) if c == crate::ir::VCC || c == crate::ir::VCC + 1 || c == crate::ir::EXEC || c == crate::ir::EXEC + 1)
                    {
                        work.push(rv);
                    }
                }
            }
            saw_bvh_internal_def = true;
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if !loop_blocks.contains(&pb) {
                touches_preloop_or_header = true;
                continue;
            }
            if hit_and_cb_blocks.contains(&pb) {
                return false;
            }
            for &arg in &ir.p.blocks[pb].phis[pi].args {
                work.push(arg);
            }
            if pb == header {
                // Keep scanning back-edges; if ALL back-edges were internal, `saw_bvh_internal_def` becomes true,
                // EXCEPT if `header` PHI was mutated inside `loop_blocks`, wait: only invariant/unmutated preloop values fail above.
                let _ = touches_preloop_or_header;
            }
        }
    }
    saw_bvh_internal_def
}

/// Checks if `v` has any data use outside `loop_blocks`.
fn is_used_outside(ir: &IrIndex<'_>, v: Value, loop_blocks: &HashSet<usize>) -> bool {
    if let Some(uses) = ir.inst_uses.get(&v)
        && uses.iter().any(|&(b, _)| !loop_blocks.contains(&b))
    {
        return true;
    }
    if let Some(puses) = ir.phi_uses.get(&v)
        && puses.iter().any(|&(b, _)| !loop_blocks.contains(&b))
    {
        return true;
    }
    false
}

/// Returns true if all uses of `v` outside `loop_blocks` are dead EXEC restores
/// or dead PHIs (i.e. lane-mask bookkeeping only).
fn is_only_exec_or_dead_outside(
    ir: &IrIndex<'_>,
    v: Value,
    loop_blocks: &HashSet<usize>,
) -> bool {
    if let Some(uses) = ir.inst_uses.get(&v) {
        for &(b, i) in uses {
            if loop_blocks.contains(&b) {
                continue;
            }
            let inst = ir.inst((b, i));
            let is_exec_restore = matches!(inst.name(), "s_mov_b32" | "s_mov_b64")
                && inst.writes.iter().all(|&(r, _)| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1));
            if !is_exec_restore {
                return false;
            }
        }
    }
    if let Some(puses) = ir.phi_uses.get(&v) {
        for &(b, pi) in puses {
            if loop_blocks.contains(&b) {
                continue;
            }
            let phi = &ir.p.blocks[b].phis[pi];
            // Check if that PHI itself has any real uses!
            if ir.inst_uses.contains_key(&phi.value) || ir.phi_uses.contains_key(&phi.value) {
                return false;
            }
        }
    }
    true
}

fn value_touches_cb_sites(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    start: Value,
    header: usize,
    cb_sites: &HashSet<Site>,
    loop_blocks: &HashSet<usize>,
) -> bool {
    let mut visited = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !visited.insert(v) || visited.len() > 256 {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            if cb_sites.contains(&site) {
                return true;
            }
            if loop_blocks.contains(&site.0) {
                let inst = ir.inst(site);
                for &(r, rv) in &inst.reads {
                    if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || r == Reg::Scc {
                        continue;
                    }
                    if is_explicit_read(inst, r)
                        || st.guards[site.0][site.1].is_some()
                        || !unconditionally_overwrites_vgpr_32_shape(inst)
                    {
                        work.push(rv);
                    }
                }
            }
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v)
            && loop_blocks.contains(&pb)
            && pb != header
        {
            for &arg in &ir.p.blocks[pb].phis[pi].args {
                work.push(arg);
            }
        }
    }
    false
}

/// Returns true iff `start` computes on any synthetic/sentinel callback input
/// (`cand_tris`, `cand_insts`, `cand_flags`, `cand_inv_d`, `committed_tri_old`,
/// `committed_inst_old`) via callback VALU/SOP/DS ops (stopping at `Fields::Flat`
/// loads, lane masks, and hardware-backed candidate/committed attributes).
fn cb_acc_routes_synthetic_sentinel(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    cb: &Callback,
    cb_sites: &HashSet<Site>,
    cb_blocks: &HashSet<usize>,
    start: Value,
) -> bool {
    let is_blocks_cb = matches!(cb.kind, CallbackKind::Blocks { .. });
    let tri_merge_block = match &cb.kind {
        CallbackKind::Blocks { merge_block, .. } => *merge_block,
        CallbackKind::Inline { block, .. } => *block,
    };
    let mut synthetic: HashSet<Value> = HashSet::new();
    synthetic.extend(&cb.cand_tris);
    synthetic.extend(&cb.cand_insts);
    synthetic.extend(&cb.cand_flags);
    synthetic.extend(
        [cb.cand_inv_d, cb.committed_tri_old, cb.committed_inst_old]
            .into_iter()
            .flatten(),
    );
    let mut real_attrs: HashSet<Value> = HashSet::from([cb.cand_t, cb.committed_t_old]);
    real_attrs.extend(
        [
            cb.cand_u,
            cb.cand_v,
            cb.cand_ff,
            cb.committed_u_old,
            cb.committed_v_old,
            cb.committed_ff_old,
        ]
        .into_iter()
        .flatten(),
    );
    let start_block = ir
        .def_inst
        .get(&start)
        .map(|s| s.0)
        .or_else(|| ir.def_phi.get(&start).map(|&(b, _)| b));
    cb_val_routes_synthetic(
        ir,
        st,
        cb_sites,
        cb_blocks,
        is_blocks_cb,
        tri_merge_block,
        cb.entry_exec,
        start,
        start_block,
        &synthetic,
        &real_attrs,
    )
}

/// Given a header PHI `hp` and its loop-exit/back-edge value `out_v`, traces
/// `out_v` back into `callback` to find the SSA value computed inside the
/// callback (or merged at `merge_block` for `CallbackKind::Blocks`) that dominates
/// the callback exit/commit point.
fn find_callback_accumulator_next(
    ir: &IrIndex<'_>,
    st: &crate::structure::Structured,
    header: usize,
    hp: Value,
    out_v: Value,
    cb: &Callback,
    loop_blocks: &HashSet<usize>,
) -> Option<Value> {
    let cb_sites: HashSet<Site> = callback_sites(ir.p, cb).into_iter().collect();
    let is_blocks_cb = matches!(cb.kind, CallbackKind::Blocks { .. });
    let cb_blocks: HashSet<usize> = match &cb.kind {
        CallbackKind::Blocks { blocks, .. } => blocks.iter().copied().collect(),
        CallbackKind::Inline { block, .. } => HashSet::from([*block]),
    };
    let tri_merge_block = match &cb.kind {
        CallbackKind::Blocks { merge_block, .. } => *merge_block,
        CallbackKind::Inline { block, .. } => *block,
    };
    let ce = cb.entry_exec;
    let post_merge_reachable =
        compute_post_merge_reachable(ir.p, ir, header, tri_merge_block, loop_blocks);

    let cb_dominates_merge = |target: usize| -> bool {
        let CallbackKind::Blocks {
            entry_block,
            blocks,
            merge_block,
        } = &cb.kind
        else {
            return true;
        };
        if target == *entry_block {
            return true;
        }
        if !cb_blocks.contains(&target) {
            return false;
        }
        let cb_entry = blocks[0];
        if target == cb_entry {
            return true;
        }
        let mut vis = HashSet::new();
        let mut stk = vec![cb_entry];
        while let Some(b) = stk.pop() {
            if b == *merge_block {
                return false;
            }
            if b == target || !cb_blocks.contains(&b) || !vis.insert(b) {
                continue;
            }
            match ir.p.blocks[b].exit {
                crate::ir::Exit::Jump(t) => stk.push(t),
                crate::ir::Exit::Branch { taken, not_taken } => {
                    stk.push(taken);
                    stk.push(not_taken);
                }
                _ => {}
            }
        }
        true
    };

    let non_cb_arm_preserves_hp = |start: Value, merge_phi: Value| -> bool {
        let mut vis = HashSet::new();
        let mut stk = vec![start];
        let mut saw_hp = false;
        while let Some(cur) = stk.pop() {
            let cur = strip_plain_mov(ir, st, cur);
            if cur == hp {
                saw_hp = true;
                continue;
            }
            if cur == merge_phi || !vis.insert(cur) {
                continue;
            }
            if vis.len() > 64 {
                return false;
            }
            if let Some(&(pb, pi)) = ir.def_phi.get(&cur)
                && pb != header
                && loop_blocks.contains(&pb)
                && (!is_blocks_cb || !cb_blocks.contains(&pb))
            {
                for (&pr, &arg) in ir.p.blocks[pb].preds.iter().zip(&ir.p.blocks[pb].phis[pi].args)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    stk.push(arg);
                }
                continue;
            }
            return false;
        }
        saw_hp
    };

    let opaque_lanes_preserve_hp = |val: Value, merge_phi: Value| -> bool {
        let Some(opaque_vals) = collect_opaque_preserved_vals(
            ir.p,
            ir,
            st,
            &cb_sites,
            &cb_blocks,
            is_blocks_cb,
            ce,
            val,
        ) else {
            return false;
        };
        opaque_vals
            .into_iter()
            .all(|ov| non_cb_arm_preserves_hp(ov, merge_phi))
    };

    let mut visited = HashSet::new();
    let mut work = vec![out_v];
    let mut found = None;
    while let Some(v) = work.pop() {
        if !visited.insert(v) || v == hp {
            continue;
        }
        if let Some(&site) = ir.def_inst.get(&v) {
            if cb_sites.contains(&site) {
                let di = ir.inst(site);
                let ok_site = if !is_blocks_cb {
                    st.guards[site.0][site.1].is_some()
                        && cb_exec_within_entry_mask(ir.p, st, ce, di)
                        && opaque_lanes_preserve_hp(v, hp)
                } else {
                    cb_dominates_merge(site.0)
                        && cb_exec_within_entry_mask(ir.p, st, ce, di)
                        && ir.p.blocks[tri_merge_block]
                            .preds
                            .iter()
                            .all(|&pr| ir.rpo[pr] == usize::MAX || cb_blocks.contains(&pr))
                        && opaque_lanes_preserve_hp(v, hp)
                };
                if ok_site {
                    if let Some(prev) = found
                        && prev != v
                    {
                        return None;
                    }
                    found = Some(v);
                    continue;
                }
                return None;
            }
            // Follow plain unguarded `v_mov_b32` outside callback inside `loop_blocks`.
            if loop_blocks.contains(&site.0)
                && st.guards[site.0][site.1].is_none()
                && ir.inst(site).name() == "v_mov_b32"
                && let Fields::Valu(val) = &ir.inst(site).fields
                && val.src.len() == 1
                && is_plain_valu(val)
                && let Some(src) = read_op(ir.inst(site), &val.src[0])
            {
                work.push(src);
                continue;
            }
            // Non-callback modification inside `loop_blocks` disqualifies a callback-only accumulator!
            return None;
        } else if let Some(&(pb, pi)) = ir.def_phi.get(&v) {
            if let CallbackKind::Blocks { merge_block, .. } = &cb.kind
                && pb == *merge_block
            {
                let mut touches_cb = false;
                for (&pr, &arg) in ir.p.blocks[pb].preds.iter().zip(&ir.p.blocks[pb].phis[pi].args)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    if cb_blocks.contains(&pr) {
                        if st.bools.meet(&[(st.reach[pr], true), (ce, false)])
                            && !opaque_lanes_preserve_hp(arg, v)
                        {
                            return None;
                        }
                        if value_touches_cb_sites(ir, st, arg, header, &cb_sites, loop_blocks) {
                            touches_cb = true;
                        }
                    } else if !non_cb_arm_preserves_hp(arg, v) {
                        return None;
                    }
                }
                if touches_cb {
                    if let Some(prev) = found
                        && prev != v
                    {
                        return None;
                    }
                    found = Some(v);
                    continue;
                }
                for (&pr, &arg) in ir.p.blocks[pb].preds.iter().zip(&ir.p.blocks[pb].phis[pi].args)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    if cb_blocks.contains(&pr) && !non_cb_arm_preserves_hp(arg, v) {
                        return None;
                    }
                }
                continue;
            }
            if cb_blocks.contains(&pb) && is_blocks_cb && cb_dominates_merge(pb) {
                if !ir.p.blocks[tri_merge_block]
                    .preds
                    .iter()
                    .all(|&pr| ir.rpo[pr] == usize::MAX || cb_blocks.contains(&pr))
                    || !opaque_lanes_preserve_hp(v, hp)
                {
                    return None;
                }
                if let Some(prev) = found
                    && prev != v
                {
                    return None;
                }
                found = Some(v);
                continue;
            }
            if loop_blocks.contains(&pb) && !cb_blocks.contains(&pb) {
                for (&pr, &arg) in ir.p.blocks[pb].preds.iter().zip(&ir.p.blocks[pb].phis[pi].args)
                {
                    if ir.rpo[pr] == usize::MAX {
                        continue;
                    }
                    if post_merge_reachable.contains(&pr) {
                        if arg == hp || non_cb_arm_preserves_hp(arg, v) {
                            return None;
                        }
                        work.push(arg);
                    } else if arg != hp {
                        work.push(arg);
                    }
                }
                continue;
            }
            return None;
        } else {
            return None;
        }
    }
    if let Some(nv) = found
        && cb_acc_routes_synthetic_sentinel(ir, st, cb, &cb_sites, &cb_blocks, nv)
    {
        return None;
    }
    found
}

/// Returns true if every reachable use of `start` outside `loop_blocks ∪ other_skipped`
/// (following PHIs outside those blocks) is an implicit old-destination VGPR read
/// (`!is_explicit_read`), meaning the register is overwritten unconditionally before any
/// real read outside the loop.
fn is_only_implicit_old_dst_outside(
    ir: &IrIndex<'_>,
    start: Value,
    loop_blocks: &HashSet<usize>,
    other_skipped: &HashSet<usize>,
) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(us) = ir.inst_uses.get(&v) {
            for &u in us {
                if loop_blocks.contains(&u.0) || other_skipped.contains(&u.0) {
                    continue;
                }
                let ui = ir.inst(u);
                if ui
                    .reads
                    .iter()
                    .any(|&(reg, rv)| rv == v && is_explicit_read(ui, reg))
                {
                    return false;
                }
            }
        }
        if let Some(ps) = ir.phi_uses.get(&v) {
            for &(pb, pi) in ps {
                if loop_blocks.contains(&pb) || other_skipped.contains(&pb) {
                    continue;
                }
                work.push(ir.p.blocks[pb].phis[pi].value);
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------
