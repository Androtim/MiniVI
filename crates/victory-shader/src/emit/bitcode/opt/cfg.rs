//! [`SIMPLIFY_CFG`]: Control-Flow Graph Simplification & Guard Diamond Coalescing.
//!
//! Eliminates empty jump-through forwarding blocks, redundant single-edge
//! chains, trivial empty guard diamonds, negated branches, and adjacent
//! same-guard / complementary-guard diamonds emitted by lane-guarded lowering
//! and dynamic-heap SMEM loads.
//!
//! ## Exact Invariants Preserved
//! - **Never selects `"dx.types.Handle"`** (or any non-scalar aggregate type)
//!   when folding empty guard diamonds or coalescing guards.
//! - **Never creates a critical edge into a loop header or out of a loop**,
//!   preserving DXC dedicated preheaders/exits and `bitcode.rs` AMD empty-latch
//!   folding.
//! - **Never coalesces across `dx.op.barrier`, `dx.op.discard*`,
//!   `Effect::Lanes` / wave / quad / derivative / helper-lane / `calculateLOD`
//!   ops, or implicit-derivative `sample*` ops**, and for complementary-guard
//!   coalescing (`if (g) { T1 } if (!g) { T2 }` -> `if (g) { T1 } else { T2 }`),
//!   forbids reordering `Writes` against `Reads` or `Writes` across lanes of the
//!   same wave.

use std::collections::HashMap;

use super::super::{Bin, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors};
use super::{Effect, canonical_cmp, dominates, map_operands, opposite, resolve};

impl Module {
    /// Whether `ty` is a scalar type valid for DXIL `Op::Select` (never
    /// `"dx.types.Handle"` or any aggregate/struct/array/pointer/void).
    fn is_selectable_scalar(&self, ty: Ty) -> bool {
        matches!(
            self.types[ty.0 as usize],
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Double
        )
    }

    /// Whether instruction `i` forbids guard diamond coalescing: barriers,
    /// discards, `Effect::Lanes`, wave/quad/derivative/helper-lane/LOD ops,
    /// implicit-derivative sample ops, or `dx.op.unary.f32` derivative opcodes
    /// (`83..=86`).
    fn blocks_guard_coalescing(&self, effects: &[Effect], i: u32) -> bool {
        if self.class(effects, i) == Effect::Lanes {
            return true;
        }
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let short = self.funcs[*f as usize]
            .name
            .strip_prefix("dx.op.")
            .unwrap_or(&self.funcs[*f as usize].name);
        short == "barrier"
            || short.starts_with("discard")
            || short.starts_with("wave")
            || short.starts_with("quad")
            || short.starts_with("deriv")
            || short.starts_with("isHelperLane")
            || short.starts_with("calculateLOD")
            || (short.starts_with("sample")
                && !short.starts_with("sampleLevel")
                && !short.starts_with("sampleGrad")
                && !short.starts_with("sampleCmpLevelZero"))
            || (short == "unary.f32"
                && args
                    .first()
                    .and_then(|&v| self.int_k(v))
                    .is_some_and(|(_, code)| (83..=86).contains(&code)))
    }

    /// Whether `i1` values `a` and `b` are exact logical negations (`b == !a`):
    /// either `xor(x, true)` or opposite comparison predicates (including NaN
    /// semantics for IEEE-754 floats via `opposite(0..=15) == 15 - p`).
    fn is_logical_not(&self, a: V, b: V) -> bool {
        let is_xor_true = |cand: V, base: V| -> bool {
            let V::Inst(ci) = cand else { return false };
            let Op::Bin(Bin::Xor, u, v) = self.insts[ci as usize].op else {
                return false;
            };
            (u == base && self.int_k(v) == Some((1, 1)))
                || (v == base && self.int_k(u) == Some((1, 1)))
        };
        if is_xor_true(b, a) || is_xor_true(a, b) {
            return true;
        }
        if let (V::Inst(ai), V::Inst(bi)) = (a, b)
            && let (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) =
                (&self.insts[ai as usize].op, &self.insts[bi as usize].op)
            && ((0..=15).contains(p1) || (super::super::pred::EQ..=super::super::pred::SLE).contains(p1))
            && ((0..=15).contains(p2) || (super::super::pred::EQ..=super::super::pred::SLE).contains(p2))
        {
            return canonical_cmp(*p2, *x2, *y2) == canonical_cmp(opposite(*p1), *x1, *y1);
        }
        false
    }

    /// Computes reachable predecessor lists (once per outgoing edge) for all blocks.
    fn reachable_preds(&self, reached: &[bool]) -> Vec<Vec<usize>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        preds
    }

    /// Strips incoming edges from unreachable blocks out of all reachable PHIs
    /// and clears unreachable block contents.
    fn strip_unreachable_phi_edges(&mut self) {
        let reached = self.reached();
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if !reached[b] {
                blk.phis.clear();
                blk.body.clear();
                blk.term = None;
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (b, blk) in blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| from < reached.len() && reached[from]);
                }
            }
        }
    }

    /// [`SIMPLIFY_CFG`]: runs CFG simplifications and guard diamond coalescing
    /// to a bounded fixpoint. Returns whether anything changed.
    pub(super) fn simplify_cfg(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        self.strip_unreachable_phi_edges();
        let mut any_changed = false;
        for _ in 0..16 {
            let mut changed = false;
            changed |= self.collapse_same_target_cond_br();
            changed |= self.invert_negated_cond_br();
            changed |= self.merge_single_pred_blocks();
            changed |= self.fold_empty_guard_diamonds();
            changed |= self.bypass_empty_forwarding_blocks();
            changed |= self.coalesce_guard_diamonds();
            if !changed {
                break;
            }
            self.strip_unreachable_phi_edges();
            any_changed = true;
        }
        any_changed
    }

    /// Transform 1: `CondBr(c, T, T) -> Br(T)`, deduplicating `(v, b)` in `T`'s PHIs.
    fn collapse_same_target_cond_br(&mut self) -> bool {
        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                continue;
            };
            if t != f {
                continue;
            }
            // Verify every PHI in `t` agrees on the value from `b`.
            let all_agree = self.blocks[t].phis.iter().all(|&p| {
                let Op::Phi(incoming) = &self.insts[p as usize].op else {
                    return false;
                };
                let mut first = None;
                for &(v, from) in incoming {
                    if from == b {
                        match first {
                            None => first = Some(v),
                            Some(prev) if prev == v => {}
                            Some(_) => return false,
                        }
                    }
                }
                true
            });
            if !all_agree {
                continue;
            }
            self.blocks[b].term = Some(Term::Br(t));
            for &p in &self.blocks[t].phis {
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    let mut kept_b = false;
                    incoming.retain(|&(_, from)| {
                        if from == b {
                            if kept_b {
                                return false;
                            }
                            kept_b = true;
                        }
                        true
                    });
                }
            }
            changed = true;
        }
        changed
    }

    /// Transform 2: `CondBr(xor(c, true), t, f) -> CondBr(c, f, t)`.
    fn invert_negated_cond_br(&mut self) -> bool {
        let reached = self.reached();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let Some(Term::CondBr(mut c, mut t, mut f)) = self.blocks[b].term else {
                continue;
            };
            if t == f {
                continue;
            }
            let mut flipped = false;
            while let V::Inst(ci) = c
                && let Op::Bin(Bin::Xor, a, b_op) = self.insts[ci as usize].op
            {
                if self.int_k(b_op) == Some((1, 1)) {
                    c = a;
                    std::mem::swap(&mut t, &mut f);
                    flipped = true;
                } else if self.int_k(a) == Some((1, 1)) {
                    c = b_op;
                    std::mem::swap(&mut t, &mut f);
                    flipped = true;
                } else {
                    break;
                }
            }
            if flipped {
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
                changed = true;
            }
        }
        changed
    }

    /// Transform 3: Single-Pred / Single-Succ Merge (`A -> B`).
    /// When `A != B`, `B != 0`, `A.term == Br(B)`, reachable `preds[B] == [A]`,
    /// substitutes `B`'s 1-edge PHIs, appends `B.body` to `A.body`, copies
    /// `B.term` to `A.term`, and rewrites `B -> A` in successor PHIs.
    fn merge_single_pred_blocks(&mut self) -> bool {
        let reached = self.reached();
        let mut preds = self.reachable_preds(&reached);
        let mut dead = vec![false; self.blocks.len()];
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any_repl = false;
        let mut changed = false;

        for a in 0..self.blocks.len() {
            if !reached[a] || dead[a] {
                continue;
            }
            while let Some(Term::Br(b)) = self.blocks[a].term {
                if b == a || b == 0 || dead[b] || preds[b].as_slice() != [a] {
                    break;
                }
                // Verify every PHI in `b` has a single incoming value from `a`.
                let mut phi_vals = Vec::with_capacity(self.blocks[b].phis.len());
                let mut phis_ok = true;
                for &p in &self.blocks[b].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    let mut val = None;
                    for &(v, from) in incoming {
                        if from != a {
                            phis_ok = false;
                            break;
                        }
                        match val {
                            None => val = Some(v),
                            Some(prev) if prev == v => {}
                            Some(_) => {
                                phis_ok = false;
                                break;
                            }
                        }
                    }
                    let Some(v) = val else {
                        phis_ok = false;
                        break;
                    };
                    let resolved = resolve(&repl, v);
                    if resolved == V::Inst(p) {
                        phis_ok = false;
                        break;
                    }
                    phi_vals.push((p, resolved));
                }
                if !phis_ok {
                    break;
                }

                for (p, v) in phi_vals {
                    repl[p as usize] = Some(v);
                    any_repl = true;
                }
                self.blocks[b].phis.clear();
                let b_body = std::mem::take(&mut self.blocks[b].body);
                self.blocks[a].body.extend(b_body);
                let b_term = self.blocks[b].term.take();
                self.blocks[a].term = b_term;
                dead[b] = true;

                // Rewrite `b -> a` in every unique successor's PHIs and `preds`.
                let succs = successors(b_term);
                for (si, &s) in succs.iter().enumerate() {
                    if si > 0 && succs[..si].contains(&s) {
                        continue;
                    }
                    for pred_entry in &mut preds[s] {
                        if *pred_entry == b {
                            *pred_entry = a;
                        }
                    }
                    for &phi in &self.blocks[s].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming {
                                if *from == b {
                                    *from = a;
                                }
                            }
                        }
                    }
                }
                changed = true;
            }
        }

        if any_repl {
            let (blocks, insts) = (&mut self.blocks, &mut self.insts);
            for (b, blk) in blocks.iter_mut().enumerate() {
                if !reached[b] || dead[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                }
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        changed
    }

    /// Transform 4: Empty Guard Diamond -> `Select`.
    /// Collapses `P: CondBr(c, B, J)` (or `CondBr(c, J, B)`, or `CondBr(c, B1, B2)`
    /// with both empty `-> J`) into `Select(c, vt, vf)` in `P` + `Br(J)`.
    /// HARD INVARIANT: skips if any PHI type in `J` is `"dx.types.Handle"`, or
    /// if any differing PHI is not a DXIL-selectable scalar.
    fn fold_empty_guard_diamonds(&mut self) -> bool {
        let reached = self.reached();
        let mut preds = self.reachable_preds(&reached);
        let mut dead = vec![false; self.blocks.len()];
        let mut changed = false;

        for p in 0..self.blocks.len() {
            if !reached[p] || dead[p] {
                continue;
            }
            let Some(Term::CondBr(c, t, f)) = self.blocks[p].term else {
                continue;
            };
            if t == f {
                continue;
            }
            let is_empty_single = |b: usize, preds: &[Vec<usize>], dead: &[bool]| -> Option<usize> {
                if b == 0 || b == p || dead[b] || preds[b].as_slice() != [p] {
                    return None;
                }
                if !self.blocks[b].phis.is_empty() || !self.blocks[b].body.is_empty() {
                    return None;
                }
                match self.blocks[b].term {
                    Some(Term::Br(target)) if target != b => Some(target),
                    _ => None,
                }
            };

            // Determine `(join, true_pred, false_pred, drop1, drop2)`.
            let shape = match (
                is_empty_single(t, &preds, &dead),
                is_empty_single(f, &preds, &dead),
            ) {
                (Some(j1), Some(j2)) if j1 == j2 => Some((j1, t, f, t, Some(f))),
                (Some(j1), _) if j1 == f => Some((f, t, p, t, None)),
                (_, Some(j2)) if j2 == t => Some((t, p, f, f, None)),
                _ => None,
            };
            let Some((j, true_pred, false_pred, drop1, drop2)) = shape else {
                continue;
            };
            if dead[j] {
                continue;
            }

            // Hard guard: NEVER select `"dx.types.Handle"` or non-scalar types.
            let mut phi_pairs: Vec<(u32, V, V)> = Vec::with_capacity(self.blocks[j].phis.len());
            let mut ok = true;
            for &phi in &self.blocks[j].phis {
                let ty = self.insts[phi as usize].ty;
                if self.is_handle_ty(ty) {
                    ok = false;
                    break;
                }
                let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                    ok = false;
                    break;
                };
                let vt = incoming
                    .iter()
                    .find(|&&(_, from)| from == true_pred)
                    .map(|&(v, _)| v);
                let vf = incoming
                    .iter()
                    .find(|&&(_, from)| from == false_pred)
                    .map(|&(v, _)| v);
                let (Some(vt), Some(vf)) = (vt, vf) else {
                    ok = false;
                    break;
                };
                if vt != vf && !self.is_selectable_scalar(ty) {
                    ok = false;
                    break;
                }
                phi_pairs.push((phi, vt, vf));
            }
            if !ok {
                continue;
            }

            for (phi, vt, vf) in phi_pairs {
                let merged = if vt == vf {
                    vt
                } else {
                    self.select(p, c, vt, vf)
                };
                if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                    incoming.retain(|&(_, from)| from != drop1 && Some(from) != drop2 && from != p);
                    incoming.push((merged, p));
                }
            }
            self.blocks[p].term = Some(Term::Br(j));
            self.blocks[drop1].term = None;
            dead[drop1] = true;
            if let Some(d2) = drop2 {
                self.blocks[d2].term = None;
                dead[d2] = true;
            }
            preds[j].retain(|&x| x != drop1 && Some(x) != drop2 && x != p);
            preds[j].push(p);
            changed = true;
        }
        changed
    }

    /// Transform 5: Safe Empty Forwarding Block Bypass (`P -> B -> T`).
    /// Bypasses empty `B` ONLY when:
    /// (a) `P` does not already edge to `T` (if `T` has PHIs), and
    /// (b) NEVER creates a critical edge into a loop header or out of a loop
    ///     (preserves DXC preheaders/exits and `bitcode.rs` AMD empty-latch folding).
    fn bypass_empty_forwarding_blocks(&mut self) -> bool {
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut is_header = vec![false; n];
        for &b in &tree.order {
            if tree.preds[b]
                .iter()
                .any(|&p| dominates(&tree.idom, b, p) || tree.number[b] <= tree.number[p])
            {
                is_header[b] = true;
            }
        }
        let loops = self.natural_loops(&tree);
        let mut loops_of: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (li, lp) in loops.iter().enumerate() {
            for &b in &lp.blocks {
                loops_of[b].push(li);
            }
        }
        let exits_any_loop = |p: usize, t: usize| -> bool {
            loops_of[p].iter().any(|&li| !loops[li].in_loop[t])
        };

        let mut pred_count: Vec<usize> = tree.preds.iter().map(Vec::len).collect();
        let mut changed = false;

        for &p in &tree.order {
            // Try up to 2 outgoing arms of `p` (`Br` has 1, `CondBr` has 2).
            for arm in 0..2usize {
                let (b, other_opt) = match (arm, self.blocks[p].term) {
                    (0, Some(Term::Br(b))) => (b, None),
                    (0, Some(Term::CondBr(_, t, f))) => (t, Some(f)),
                    (1, Some(Term::CondBr(_, t, f))) => (f, Some(t)),
                    _ => continue,
                };
                if b == 0
                    || b == p
                    || !self.blocks[b].phis.is_empty()
                    || !self.blocks[b].body.is_empty()
                {
                    continue;
                }
                let Some(Term::Br(target)) = self.blocks[b].term else {
                    continue;
                };
                if target == b {
                    continue;
                }
                let other_is_target = other_opt == Some(target);
                // Guard (a): do not create duplicate edge from `p` to `target` if `target` has PHIs.
                if other_is_target && !self.blocks[target].phis.is_empty() {
                    continue;
                }
                let is_cond_split = other_opt.is_some_and(|other| other != b && !other_is_target);
                // Guard (b): NEVER create a critical edge into a loop header or out of a loop,
                // and preserve AMD empty latches and shared preheaders.
                if is_header[target] && (is_cond_split || pred_count[b] > 1) {
                    continue;
                }
                if is_cond_split
                    && (tree.number[target] <= tree.number[b] || exits_any_loop(p, target))
                {
                    continue;
                }
                // Verify every PHI in `target` has an entry for `b`.
                let mut b_vals = Vec::with_capacity(self.blocks[target].phis.len());
                let mut phis_ok = true;
                for &phi in &self.blocks[target].phis {
                    let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                        phis_ok = false;
                        break;
                    };
                    if let Some(&(v, _)) = incoming.iter().find(|&&(_, from)| from == b) {
                        b_vals.push((phi, v));
                    } else {
                        phis_ok = false;
                        break;
                    }
                }
                if !phis_ok {
                    continue;
                }

                // Rewrite `p`'s outgoing arm `b -> target`.
                self.blocks[p].term = match (arm, self.blocks[p].term) {
                    (0, Some(Term::Br(_))) => Some(Term::Br(target)),
                    (0, Some(Term::CondBr(c, _, f))) => Some(Term::CondBr(c, target, f)),
                    (1, Some(Term::CondBr(c, t, _))) => Some(Term::CondBr(c, t, target)),
                    (_, term) => term,
                };
                pred_count[b] -= 1;
                if pred_count[b] == 0 {
                    // `b` is now unreachable: rename `b -> p` in `target`'s PHIs.
                    for (phi, _) in b_vals {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (_, from) in incoming {
                                if *from == b {
                                    *from = p;
                                }
                            }
                        }
                    }
                    self.blocks[b].term = None;
                } else {
                    // Other preds still enter `b`: keep `(v, b)` and add `(v, p)`.
                    pred_count[target] += 1;
                    for (phi, v) in b_vals {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            incoming.push((v, p));
                        }
                    }
                }
                changed = true;
            }
        }
        changed
    }

    /// Transform 6: Adjacent Same-Guard & Complementary-Guard Diamond Coalescing.
    ///
    /// - Same guard: `P: CondBr(g, T1, J1)` + empty `J1: CondBr(g, T2, J2)` ->
    ///   `P: CondBr(g, T1, J2)` + `T1: Br(T2)` (subsequent merge combines `T1`/`T2`).
    /// - Complementary guard (`g2 == !g`): collapses 4-block double diamond
    ///   (including dynamic-heap SMEM loads where `J1` computes `cmp(EQ, stride, 0)`)
    ///   into a single `if (g) { T1 } else { T2 }` diamond, guarding against
    ///   `"dx.types.Handle"`, barriers/discards, and cross-lane side-effect reordering.
    fn coalesce_guard_diamonds(&mut self) -> bool {
        let reached = self.reached();
        let preds = self.reachable_preds(&reached);
        let effects = self.effects();

        // Single O(N) pass to count total uses of every instruction across reachable blocks.
        let mut total_uses = vec![0u32; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        total_uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                total_uses[c as usize] += 1;
            }
        }

        let mut touched = vec![false; self.blocks.len()];
        let mut changed = false;

        'outer: for p in 0..self.blocks.len() {
            if !reached[p] || touched[p] {
                continue;
            }
            let Some(Term::CondBr(g1, s1, s2)) = self.blocks[p].term else {
                continue;
            };
            if s1 == s2 {
                continue;
            }

            for (t1, j1, p1_t1) in [(s1, s2, true), (s2, s1, false)] {
                if t1 == 0
                    || j1 == 0
                    || t1 == p
                    || j1 == p
                    || touched[t1]
                    || touched[j1]
                    || preds[t1].as_slice() != [p]
                    || !self.blocks[t1].phis.is_empty()
                    || self.blocks[t1].term != Some(Term::Br(j1))
                    || preds[j1].len() != 2
                    || !((preds[j1][0] == p && preds[j1][1] == t1)
                        || (preds[j1][0] == t1 && preds[j1][1] == p))
                {
                    continue;
                }
                let Some(Term::CondBr(g2, u1, u2)) = self.blocks[j1].term else {
                    continue;
                };
                if u1 == u2 {
                    continue;
                }

                for (t2, j2, p2_t2) in [(u1, u2, true), (u2, u1, false)] {
                    // All 5 blocks must be pairwise distinct and untouched in this sweep.
                    if t2 == 0
                        || t2 == p
                        || t2 == t1
                        || t2 == j1
                        || j2 == p
                        || j2 == t1
                        || j2 == j1
                        || j2 == t2
                        || touched[t2]
                        || touched[j2]
                        || preds[t2].as_slice() != [j1]
                        || !self.blocks[t2].phis.is_empty()
                        || self.blocks[t2].term != Some(Term::Br(j2))
                    {
                        continue;
                    }

                    let same_cond = g1 == g2;
                    let opp_cond = !same_cond && self.is_logical_not(g1, g2);
                    if !same_cond && !opp_cond {
                        continue;
                    }
                    let is_same_guard =
                        (same_cond && p1_t1 == p2_t2) || (opp_cond && p1_t1 != p2_t2);

                    // `J1.body` must be empty, OR (for complementary guard) contain only
                    // the pure comparison/negation `g2` with operands dominating `P`.
                    let j1_g2_inst: Option<u32> = if self.blocks[j1].body.is_empty() {
                        None
                    } else if !is_same_guard && self.blocks[j1].body.len() == 1 {
                        let gi = self.blocks[j1].body[0];
                        if V::Inst(gi) != g2
                            || !matches!(
                                self.insts[gi as usize].op,
                                Op::Cmp(..) | Op::Bin(Bin::Xor, ..)
                            )
                        {
                            continue;
                        }
                        let mut uses_j1_phi = false;
                        for_each_operand(&self.insts[gi as usize].op, |v| {
                            if let V::Inst(u) = v
                                && (u == gi || self.blocks[j1].phis.contains(&u))
                            {
                                uses_j1_phi = true;
                            }
                        });
                        if uses_j1_phi {
                            continue;
                        }
                        Some(gi)
                    } else {
                        continue;
                    };

                    // Never coalesce across barriers, discards, cross-lane/wave/quad ops,
                    // derivative/helper-lane/LOD ops, or implicit-derivative samples.
                    if self.blocks[t1]
                        .body
                        .iter()
                        .any(|&i| self.blocks_guard_coalescing(&effects, i))
                        || self.blocks[t2]
                            .body
                            .iter()
                            .any(|&i| self.blocks_guard_coalescing(&effects, i))
                    {
                        continue;
                    }

                    // Side-effect ordering guard for complementary guard (`if (g) { T1 } else { T2 }`):
                    // SIMT hardware may execute `T2` before `T1` for divergent lanes in the same wave,
                    // so forbid reordering `Writes` against `Reads` or `Writes`.
                    if !is_same_guard {
                        let mut w1 = false;
                        let mut r1 = false;
                        for &i in &self.blocks[t1].body {
                            match self.class(&effects, i) {
                                Effect::Writes => w1 = true,
                                Effect::Reads => r1 = true,
                                _ => {}
                            }
                        }
                        let mut w2 = false;
                        let mut r2 = false;
                        for &i in &self.blocks[t2].body {
                            match self.class(&effects, i) {
                                Effect::Writes => w2 = true,
                                Effect::Reads => r2 = true,
                                _ => {}
                            }
                        }
                        if (w1 && (w2 || r2)) || (w2 && (w1 || r1)) {
                            continue;
                        }
                    }

                    // Hard guard: never rewrite `"dx.types.Handle"` PHIs.
                    if self.blocks[j1]
                        .phis
                        .iter()
                        .chain(&self.blocks[j2].phis)
                        .any(|&phi| self.is_handle_ty(self.insts[phi as usize].ty))
                    {
                        continue;
                    }

                    // Extract `(v_t1, v_p)` for every PHI in `J1`.
                    let mut j1_phis: HashMap<u32, (V, V)> =
                        HashMap::with_capacity(self.blocks[j1].phis.len());
                    let mut phis_ok = true;
                    for &phi in &self.blocks[j1].phis {
                        let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                            phis_ok = false;
                            break;
                        };
                        if incoming.len() != 2 {
                            phis_ok = false;
                            break;
                        }
                        let vt1 = incoming.iter().find(|&&(_, b)| b == t1).map(|&(v, _)| v);
                        let vp = incoming.iter().find(|&&(_, b)| b == p).map(|&(v, _)| v);
                        let (Some(vt1), Some(vp)) = (vt1, vp) else {
                            phis_ok = false;
                            break;
                        };
                        j1_phis.insert(phi, (vt1, vp));
                    }
                    if !phis_ok {
                        continue;
                    }

                    // Verify every PHI in `J2` has entries for `j1` and `t2`.
                    for &phi in &self.blocks[j2].phis {
                        let Op::Phi(incoming) = &self.insts[phi as usize].op else {
                            phis_ok = false;
                            break;
                        };
                        let has_j1 = incoming.iter().any(|&(_, b)| b == j1);
                        let has_t2 = incoming.iter().any(|&(_, b)| b == t2);
                        if !has_j1 || !has_t2 {
                            phis_ok = false;
                            break;
                        }
                    }
                    if !phis_ok {
                        continue;
                    }

                    // Count local uses of each `J1` PHI inside `T2.body` and `J2.phis` (`j1`/`t2` edges).
                    let mut local_uses: HashMap<u32, u32> = HashMap::new();
                    for &i in &self.blocks[t2].body {
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(u) = v
                                && j1_phis.contains_key(&u)
                            {
                                *local_uses.entry(u).or_insert(0) += 1;
                            }
                        });
                    }
                    for &phi in &self.blocks[j2].phis {
                        if let Op::Phi(incoming) = &self.insts[phi as usize].op {
                            for &(v, from) in incoming {
                                if (from == j1 || from == t2)
                                    && let V::Inst(u) = v
                                    && j1_phis.contains_key(&u)
                                {
                                    *local_uses.entry(u).or_insert(0) += 1;
                                }
                            }
                        }
                    }

                    // Any `J1` PHI with uses outside `T2`/`J2.phis` can be moved to `J2.phis`
                    // ONLY when `J2`'s sole predecessors are `{j1, t2}`.
                    let j2_only_from_pair = preds[j2].len() == 2
                        && ((preds[j2][0] == j1 && preds[j2][1] == t2)
                            || (preds[j2][0] == t2 && preds[j2][1] == j1));
                    let mut move_to_j2 = Vec::new();
                    for &phi in &self.blocks[j1].phis {
                        let loc = local_uses.get(&phi).copied().unwrap_or(0);
                        if loc < total_uses[phi as usize] {
                            if !j2_only_from_pair {
                                phis_ok = false;
                                break;
                            }
                            move_to_j2.push(phi);
                        }
                    }
                    if !phis_ok {
                        continue;
                    }

                    // --- Commit the Coalesce Rewrite ---
                    // If `g2` lived in `J1.body` and has uses besides `J1.term`, hoist it to `P`.
                    if let Some(gi) = j1_g2_inst
                        && total_uses[gi as usize] > 1
                    {
                        self.blocks[p].body.push(gi);
                    }

                    // 1. Substitute `J1` PHIs inside `T2.body`.
                    for &i in &self.blocks[t2].body {
                        map_operands(&mut self.insts[i as usize].op, |v| {
                            if let V::Inst(u) = v
                                && let Some(&(vt1, vp)) = j1_phis.get(&u)
                            {
                                return if is_same_guard { vt1 } else { vp };
                            }
                            v
                        });
                    }

                    // 2. Rewrite `J2`'s existing PHIs.
                    for &phi in &self.blocks[j2].phis {
                        if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                            for (v, from) in incoming {
                                if *from == j1 {
                                    if let V::Inst(u) = *v
                                        && let Some(&(vt1, vp)) = j1_phis.get(&u)
                                    {
                                        *v = if is_same_guard { vp } else { vt1 };
                                    }
                                    *from = if is_same_guard { p } else { t1 };
                                } else if *from == t2
                                    && let V::Inst(u) = *v
                                    && let Some(&(vt1, vp)) = j1_phis.get(&u)
                                {
                                    *v = if is_same_guard { vt1 } else { vp };
                                }
                            }
                        }
                    }

                    // 3. Move any `J1` PHIs still live after `J2` into `J2.phis`.
                    for phi in move_to_j2 {
                        let (vt1, vp) = j1_phis[&phi];
                        let edges = if is_same_guard {
                            vec![(vt1, t2), (vp, p)]
                        } else {
                            vec![(vt1, t1), (vp, t2)]
                        };
                        self.insts[phi as usize].op = Op::Phi(edges);
                        self.blocks[j2].phis.push(phi);
                    }

                    // 4. Rewire terminators and retire `J1`.
                    if is_same_guard {
                        self.blocks[p].term = Some(if p1_t1 {
                            Term::CondBr(g1, t1, j2)
                        } else {
                            Term::CondBr(g1, j2, t1)
                        });
                        self.blocks[t1].term = Some(Term::Br(t2));
                    } else {
                        self.blocks[p].term = Some(if p1_t1 {
                            Term::CondBr(g1, t1, t2)
                        } else {
                            Term::CondBr(g1, t2, t1)
                        });
                        self.blocks[t1].term = Some(Term::Br(j2));
                    }
                    self.blocks[j1].phis.clear();
                    self.blocks[j1].body.clear();
                    self.blocks[j1].term = None;

                    for b in [p, t1, j1, t2, j2] {
                        touched[b] = true;
                    }
                    changed = true;
                    continue 'outer;
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Kit, kit, run};
    use super::super::{ALL, DEAD, SIMPLIFY_CFG};
    use super::super::super::{Attr, Bin, Op, Term, V, pred};

    #[test]
    fn simplify_cfg_branch_inversion_same_target_collapse_and_linear_merge() {
        let Kit {
            mut m,
            b: b0,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k2, k5) = (m.i32(0), m.i32(1), m.i32(2), m.i32(5));
        let tr = m.bool(true);

        let x = m.call(b0, load_input, vec![k0, k0]);
        let c = m.cmp(b0, pred::NE, x, k0);
        let nc = m.bin(b0, Bin::Xor, c, tr);
        let b_true = m.new_block();
        let b_false = m.new_block();
        let b_chain = m.new_block();
        let join = m.new_block();
        // Inverted CondBr(xor(c, true), b_true, b_false) -> CondBr(c, b_false, b_true).
        m.terminate(b0, Term::CondBr(nc, b_true, b_false));

        // b_true -> b_chain (single-pred/single-succ merge!) -> CondBr(c, join, join) (same-target collapse!)
        let v1 = m.bin(b_true, Bin::Add, x, k1);
        m.terminate(b_true, Term::Br(b_chain));
        let p_chain = m.phi(b_chain, i32t);
        m.set_phi(p_chain, vec![(v1, b_true)]);
        let v1b = m.bin(b_chain, Bin::Add, p_chain, k2);
        m.terminate(b_chain, Term::CondBr(c, join, join));

        let v2 = m.bin(b_false, Bin::Add, x, k5);
        m.terminate(b_false, Term::Br(join));

        let res = m.phi(join, i32t);
        m.set_phi(res, vec![(v1b, b_chain), (v1b, b_chain), (v2, b_false)]);
        m.call(join, writes, vec![k0, res]);
        m.terminate(join, Term::Ret);

        let before0 = run(&m, &[0]);
        let before7 = run(&m, &[7]);

        m.optimise(SIMPLIFY_CFG | DEAD);

        // b0's branch condition inverted to `c` with swapped arms `(b_false, b_true)`.
        assert!(matches!(
            m.blocks[b0].term,
            Some(Term::CondBr(cond, t, f)) if cond == c && t == b_false && f == b_true
        ));
        // `b_chain` merged into `b_true`, and `CondBr(c, join, join)` collapsed to `Br(join)`.
        assert!(matches!(m.blocks[b_true].term, Some(Term::Br(t)) if t == join));
        assert!(m.blocks[b_chain].term.is_none(), "b_chain merged into b_true");
        // `join` PHI has exactly 2 deduplicated entries: `(v1b, b_true)` and `(v2, b_false)`.
        let V::Inst(res_i) = res else { unreachable!() };
        let Op::Phi(ref inc) = m.insts[res_i as usize].op else {
            unreachable!()
        };
        assert_eq!(inc.len(), 2);
        assert_eq!(run(&m, &[0]), before0);
        assert_eq!(run(&m, &[7]), before7);
        m.write();
    }

    #[test]
    fn simplify_cfg_empty_guard_diamond_to_select_and_skips_dx_types_handle() {
        // 1. Scalar i32 empty guard diamond -> Select in P + linear merge with J.
        let Kit {
            mut m,
            b: p,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k9) = (m.i32(0), m.i32(1), m.i32(9));
        let x = m.call(p, load_input, vec![k0, k0]);
        let y = m.call(p, load_input, vec![k1, k0]);
        let c = m.cmp(p, pred::NE, x, k0);
        let empty_b = m.new_block();
        let join = m.new_block();
        m.terminate(p, Term::CondBr(c, empty_b, join));
        m.terminate(empty_b, Term::Br(join));
        let phi = m.phi(join, i32t);
        m.set_phi(phi, vec![(y, empty_b), (k9, p)]);
        m.call(join, writes, vec![k0, phi]);
        m.terminate(join, Term::Ret);

        let before0 = run(&m, &[0, 42]);
        let before1 = run(&m, &[3, 42]);

        m.optimise(SIMPLIFY_CFG);

        // Entire diamond collapsed into single block `p` with `Op::Select` and `Term::Ret`!
        assert!(matches!(m.blocks[p].term, Some(Term::Ret)));
        assert!(m.blocks[p].body.iter().any(|&i| matches!(
            m.insts[i as usize].op,
            Op::Select(cond, vt, vf) if cond == c && vt == y && vf == k9
        )));
        assert_eq!(run(&m, &[0, 42]), before0);
        assert_eq!(run(&m, &[3, 42]), before1);
        m.write();

        // 2. HARD INVARIANT: empty guard diamond with `"dx.types.Handle"` PHI MUST NOT fold to Select!
        let Kit {
            mut m,
            b: p,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let f_h_ty = m.func_ty(handle_ty, vec![i32t]);
        let f_use_ty = m.func_ty(i32t, vec![handle_ty]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let make_h = m.function("dx.op.createHandleFromHeap", f_h_ty, Some(Attr::ReadNone), false);
        let use_h = m.function("dx.op.rawBufferLoad.i32", f_use_ty, Some(Attr::ReadOnly), false);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let x = m.call(p, load_input, vec![k0, k0]);
        let h1 = m.call(p, make_h, vec![k0]);
        let h2 = m.call(p, make_h, vec![k1]);
        let c = m.cmp(p, pred::NE, x, k0);
        let empty_b = m.new_block();
        let join = m.new_block();
        m.terminate(p, Term::CondBr(c, empty_b, join));
        m.terminate(empty_b, Term::Br(join));
        let h_phi = m.phi(join, handle_ty);
        m.set_phi(h_phi, vec![(h1, empty_b), (h2, p)]);
        let loaded = m.call(join, use_h, vec![h_phi]);
        m.call(join, writes, vec![k0, loaded]);
        m.terminate(join, Term::Ret);

        m.optimise(ALL);

        // Must NEVER emit a `Select` of `"dx.types.Handle"`.
        for blk in &m.blocks {
            for &i in &blk.body {
                if matches!(m.insts[i as usize].op, Op::Select(..)) {
                    assert!(
                        !m.is_handle_ty(m.insts[i as usize].ty),
                        "HARD INVARIANT: SimplifyCFG must NEVER select dx.types.Handle"
                    );
                }
            }
        }
        assert!(matches!(m.blocks[p].term, Some(Term::CondBr(..))));
        m.write();
    }

    #[test]
    fn simplify_cfg_bypass_preserves_loop_header_exit_and_empty_latch_critical_edges() {
        // Loop with:
        // - Conditional entry into empty preheader `pre -> head` (must NOT bypass into critical edge!)
        // - Conditional exit into empty exit block `exit_edge -> after` (must NOT bypass into critical edge!)
        // - Empty back-edge latch `latch -> head` (must NOT bypass, preserving bitcode.rs AMD latch fold!)
        // - Non-loop empty forwarding block `fwd -> after` (SAFE to bypass!)
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k3, k9) = (m.i32(0), m.i32(1), m.i32(3), m.i32(9));
        let x = m.call(entry, load_input, vec![k0, k0]);
        let enter_loop = m.cmp(entry, pred::NE, x, k0);

        let pre = m.new_block();
        let skip_side = m.new_block();
        let fwd = m.new_block();
        let head = m.new_block();
        let body = m.new_block();
        let latch = m.new_block();
        let exit_edge = m.new_block();
        let after = m.new_block();

        m.terminate(entry, Term::CondBr(enter_loop, pre, skip_side));
        // Empty dedicated preheader `pre -> head`.
        m.terminate(pre, Term::Br(head));

        // Non-loop side with a conditional branch through empty forwarding block `fwd -> after`.
        let alt = m.bin(skip_side, Bin::Add, x, k9);
        let flag = m.cmp(skip_side, pred::IUGT, alt, k3);
        let skip_work = m.new_block();
        m.terminate(skip_side, Term::CondBr(flag, skip_work, fwd));
        m.call(skip_work, writes, vec![k1, alt]);
        m.terminate(skip_work, Term::Br(after));
        m.terminate(fwd, Term::Br(after));

        // Loop header -> body -> CondBr(cont, latch, exit_edge)
        let iv = m.phi(head, i32t);
        m.call(head, writes, vec![k0, iv]);
        m.terminate(head, Term::Br(body));
        let next = m.bin(body, Bin::Add, iv, k1);
        let cont = m.cmp(body, pred::IULT, next, k3);
        m.terminate(body, Term::CondBr(cont, latch, exit_edge));
        // Empty latch `latch -> head` (must stay for bitcode.rs AMD folding!).
        m.terminate(latch, Term::Br(head));
        // Empty dedicated loop exit `exit_edge -> after` (must stay: `after` has multiple preds!).
        m.terminate(exit_edge, Term::Br(after));

        m.set_phi(iv, vec![(k0, pre), (next, latch)]);
        let final_v = m.phi(after, i32t);
        m.set_phi(
            final_v,
            vec![(next, exit_edge), (alt, skip_work), (k9, fwd)],
        );
        m.call(after, writes, vec![k1, final_v]);
        m.terminate(after, Term::Ret);

        let before0 = run(&m, &[0]);
        let before1 = run(&m, &[5]);

        m.optimise(SIMPLIFY_CFG);

        // 1. `pre` MUST remain between `entry` and loop header `head` (no critical edge into header).
        assert!(matches!(
            m.blocks[entry].term,
            Some(Term::CondBr(_, t, _)) if t == pre
        ));
        // 2. `latch` and `exit_edge` MUST remain (body merged into head, ending with CondBr(cont, latch, exit_edge)).
        assert!(matches!(
            m.blocks[head].term,
            Some(Term::CondBr(_, t, f)) if t == latch && f == exit_edge
        ));
        // 3. Non-loop empty forwarding block `fwd` WAS bypassed: `skip_side` branches directly to `after`!
        assert!(matches!(
            m.blocks[skip_side].term,
            Some(Term::CondBr(_, t, f)) if t == skip_work && f == after
        ));
        assert!(m.blocks[fwd].term.is_none(), "non-loop empty fwd block bypassed");
        assert_eq!(run(&m, &[0]), before0);
        assert_eq!(run(&m, &[5]), before1);
        m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_adjacent_same_guard_diamonds_and_skips_barriers() {
        // 1. Two adjacent same-guard diamonds coalesce into one guard + merged body.
        let Kit {
            mut m,
            b: p,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k2, k7) = (m.i32(0), m.i32(1), m.i32(2), m.i32(7));
        let x = m.call(p, load_input, vec![k0, k0]);
        let g = m.cmp(p, pred::NE, x, k0);

        let t1 = m.new_block();
        let j1 = m.new_block();
        let t2 = m.new_block();
        let j2 = m.new_block();

        m.terminate(p, Term::CondBr(g, t1, j1));
        let a1 = m.bin(t1, Bin::Add, x, k1);
        m.call(t1, writes, vec![k0, a1]);
        m.terminate(t1, Term::Br(j1));

        let r1 = m.phi(j1, i32t);
        m.set_phi(r1, vec![(a1, t1), (k7, p)]);
        m.terminate(j1, Term::CondBr(g, t2, j2));

        // T2 uses `r1` from J1 (must become `a1` after coalescing!).
        let a2 = m.bin(t2, Bin::Add, r1, k2);
        m.call(t2, writes, vec![k1, a2]);
        m.terminate(t2, Term::Br(j2));

        let r2 = m.phi(j2, i32t);
        m.set_phi(r2, vec![(a2, t2), (r1, j1)]);
        // Also use `r1` directly in `j2.body` (must migrate `r1` into `j2.phis`!).
        let sum = m.bin(j2, Bin::Add, r2, r1);
        m.call(j2, writes, vec![k2, sum]);
        m.terminate(j2, Term::Ret);

        let before0 = run(&m, &[0]);
        let before5 = run(&m, &[5]);

        m.optimise(SIMPLIFY_CFG);

        // J1 and T2 are gone: `p -> CondBr(g, t1, j2)` and `t1` holds BOTH stores -> `Br(j2)`!
        assert!(matches!(
            m.blocks[p].term,
            Some(Term::CondBr(cond, t, f)) if cond == g && t == t1 && f == j2
        ));
        assert!(matches!(m.blocks[t1].term, Some(Term::Br(t)) if t == j2));
        assert!(m.blocks[j1].term.is_none());
        assert!(m.blocks[t2].term.is_none());
        assert_eq!(run(&m, &[0]), before0);
        assert_eq!(run(&m, &[5]), before5);
        m.write();

        // 2. Barrier guard: if T1 contains `dx.op.barrier`, do NOT coalesce!
        let Kit {
            mut m,
            b: p,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let void = m.void();
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let f_bar_ty = m.func_ty(void, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let barrier = m.function("dx.op.barrier", f_bar_ty, Some(Attr::NoDuplicate), false);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let x = m.call(p, load_input, vec![k0, k0]);
        let g = m.cmp(p, pred::NE, x, k0);
        let t1 = m.new_block();
        let j1 = m.new_block();
        let t2 = m.new_block();
        let j2 = m.new_block();
        m.terminate(p, Term::CondBr(g, t1, j1));
        let op80 = m.i32(80);
        m.call(t1, barrier, vec![op80, k1]);
        m.terminate(t1, Term::Br(j1));
        m.terminate(j1, Term::CondBr(g, t2, j2));
        m.call(t2, writes, vec![k0, x]);
        m.terminate(t2, Term::Br(j2));
        m.terminate(j2, Term::Ret);

        m.optimise(SIMPLIFY_CFG);
        assert!(
            matches!(m.blocks[j1].term, Some(Term::CondBr(..))),
            "same-guard diamonds must not coalesce across dx.op.barrier"
        );
        m.write();
    }

    #[test]
    fn simplify_cfg_coalesces_complementary_dynamic_smem_diamond_and_guards_side_effects() {
        // 1. Dynamic-heap SMEM double diamond (`stride != 0` then `stride == 0` in J1):
        //    collapses 4-block double diamond into single `if (stride != 0) { T1 } else { T2 }`!
        let Kit {
            mut m,
            b: p,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let cbuf = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            f_in_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let (k0, k1) = (m.i32(0), m.i32(1));
        let stride = m.call(p, load_input, vec![k0, k0]);
        let addr = m.call(p, load_input, vec![k1, k0]);
        let is_buf = m.cmp(p, pred::NE, stride, k0);

        let t1 = m.new_block();
        let j1 = m.new_block();
        let t2 = m.new_block();
        let j2 = m.new_block();

        m.terminate(p, Term::CondBr(is_buf, t1, j1));
        let v_raw = m.call(t1, reads, vec![addr, k0]);
        m.terminate(t1, Term::Br(j1));

        let raw_phi = m.phi(j1, i32t);
        m.set_phi(raw_phi, vec![(v_raw, t1), (k0, p)]);
        // Exact lower.rs:8243 pattern: `other = cmp(EQ, stride, 0)` in `J1.body`!
        let is_cbuf = m.cmp(j1, pred::EQ, stride, k0);
        m.terminate(j1, Term::CondBr(is_cbuf, t2, j2));

        let v_cbuf = m.call(t2, cbuf, vec![addr, k1]);
        m.terminate(t2, Term::Br(j2));

        let both_phi = m.phi(j2, i32t);
        m.set_phi(both_phi, vec![(v_cbuf, t2), (raw_phi, j1)]);
        m.call(j2, writes, vec![k0, both_phi]);
        m.terminate(j2, Term::Ret);

        let before0 = run(&m, &[0, 7]);
        let before1 = run(&m, &[16, 7]);

        m.optimise(SIMPLIFY_CFG | DEAD);

        // Collapsed into single `if (is_buf) { t1 } else { t2 } -> j2`!
        assert!(matches!(
            m.blocks[p].term,
            Some(Term::CondBr(cond, t, f)) if cond == is_buf && t == t1 && f == t2
        ));
        assert!(matches!(m.blocks[t1].term, Some(Term::Br(t)) if t == j2));
        assert!(matches!(m.blocks[t2].term, Some(Term::Br(t)) if t == j2));
        assert!(m.blocks[j1].term.is_none(), "intermediate J1 eliminated");
        assert_eq!(run(&m, &[0, 7]), before0);
        assert_eq!(run(&m, &[16, 7]), before1);
        m.write();

        // 2. Side-effect ordering guard: T1 writes AND T2 reads -> MUST NOT collapse!
        let Kit {
            mut m,
            b: p,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1) = (m.i32(0), m.i32(1));
        let stride = m.call(p, load_input, vec![k0, k0]);
        let is_buf = m.cmp(p, pred::NE, stride, k0);
        let t1 = m.new_block();
        let j1 = m.new_block();
        let t2 = m.new_block();
        let j2 = m.new_block();

        m.terminate(p, Term::CondBr(is_buf, t1, j1));
        m.call(t1, writes, vec![k0, k1]); // Effect::Writes
        m.terminate(t1, Term::Br(j1));

        let is_cbuf = m.cmp(j1, pred::EQ, stride, k0);
        m.terminate(j1, Term::CondBr(is_cbuf, t2, j2));
        let r = m.call(t2, reads, vec![k0, k0]); // Effect::Reads
        m.terminate(t2, Term::Br(j2));
        let out = m.phi(j2, i32t);
        m.set_phi(out, vec![(r, t2), (k0, j1)]);
        m.call(j2, writes, vec![k1, out]);
        m.terminate(j2, Term::Ret);

        m.optimise(SIMPLIFY_CFG);
        assert!(
            matches!(m.blocks[j1].term, Some(Term::CondBr(..))),
            "complementary guard must NOT reorder Writes in T1 against Reads in T2"
        );
        m.write();
    }

    #[test]
    fn simplify_cfg_skips_coalescing_cross_lane_wave_quad_and_implicit_deriv_sample_ops() {
        // Both same-guard (`if (g) { T1 } if (g) { T2 }`) and complementary-guard
        // (`if (g) { T1 } if (!g) { T2 }`) diamonds MUST NOT coalesce when T2 contains
        // wave/quad/derivative/helper-lane/calculateLOD or implicit-derivative sample ops.
        // T1 is pure so the ONLY guard preventing coalescing is `blocks_guard_coalescing`.
        let blocked_ops: &[(&str, Option<Attr>, u32)] = &[
            ("dx.op.quadReadLaneAt.i32", Some(Attr::NoUnwind), 122),
            ("dx.op.waveReadLaneAt.i32", Some(Attr::NoUnwind), 117),
            ("dx.op.sample.f32", Some(Attr::ReadOnly), 60),
            ("dx.op.unary.f32", Some(Attr::ReadNone), 83), // DerivCoarseX
            ("dx.op.calculateLOD", Some(Attr::ReadOnly), 81),
            ("dx.op.isHelperLane", Some(Attr::ReadNone), 221),
        ];

        for &(op_name, attr, opcode) in blocked_ops {
            for same_guard in [true, false] {
                let Kit {
                    mut m,
                    b: p,
                    writes,
                    ..
                } = kit();
                let i32t = m.int(32);
                let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
                let load_input =
                    m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
                let op_fn = m.function(op_name, f_in_ty, attr, false);
                let (k0, k1, op_k) = (m.i32(0), m.i32(1), m.i32(opcode));
                let x = m.call(p, load_input, vec![k0, k0]);
                let g1 = m.cmp(p, pred::NE, x, k0);

                let t1 = m.new_block();
                let j1 = m.new_block();
                let t2 = m.new_block();
                let j2 = m.new_block();

                m.terminate(p, Term::CondBr(g1, t1, j1));
                let v1 = m.bin(t1, Bin::Add, x, k1);
                m.terminate(t1, Term::Br(j1));

                let p1 = m.phi(j1, i32t);
                m.set_phi(p1, vec![(v1, t1), (k0, p)]);
                let g2 = if same_guard {
                    g1
                } else {
                    m.cmp(j1, pred::EQ, x, k0)
                };
                m.terminate(j1, Term::CondBr(g2, t2, j2));

                let v2 = m.call(t2, op_fn, vec![op_k, p1]);
                m.terminate(t2, Term::Br(j2));

                let p2 = m.phi(j2, i32t);
                m.set_phi(p2, vec![(v2, t2), (p1, j1)]);
                m.call(j2, writes, vec![k0, p2]);
                m.terminate(j2, Term::Ret);

                m.optimise(SIMPLIFY_CFG);
                assert!(
                    matches!(m.blocks[j1].term, Some(Term::CondBr(..))),
                    "{op_name} (same_guard={same_guard}) in T2 MUST NOT coalesce"
                );
                m.write();
            }
        }

        // Positive control: explicit-LOD `dx.op.sampleLevel.f32` does NOT use implicit
        // quad derivatives and MAY coalesce when T1 is pure.
        for same_guard in [true, false] {
            let Kit {
                mut m,
                b: p,
                writes,
                ..
            } = kit();
            let i32t = m.int(32);
            let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
            let load_input =
                m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
            let sample_lvl =
                m.function("dx.op.sampleLevel.f32", f_in_ty, Some(Attr::ReadOnly), false);
            let (k0, k1, op62) = (m.i32(0), m.i32(1), m.i32(62));
            let x = m.call(p, load_input, vec![k0, k0]);
            let g1 = m.cmp(p, pred::NE, x, k0);

            let t1 = m.new_block();
            let j1 = m.new_block();
            let t2 = m.new_block();
            let j2 = m.new_block();

            m.terminate(p, Term::CondBr(g1, t1, j1));
            let v1 = m.bin(t1, Bin::Add, x, k1);
            m.terminate(t1, Term::Br(j1));

            let p1 = m.phi(j1, i32t);
            m.set_phi(p1, vec![(v1, t1), (k0, p)]);
            let g2 = if same_guard {
                g1
            } else {
                m.cmp(j1, pred::EQ, x, k0)
            };
            m.terminate(j1, Term::CondBr(g2, t2, j2));

            let v2 = m.call(t2, sample_lvl, vec![op62, p1]);
            m.terminate(t2, Term::Br(j2));

            let p2 = m.phi(j2, i32t);
            m.set_phi(p2, vec![(v2, t2), (p1, j1)]);
            m.call(j2, writes, vec![k0, p2]);
            m.terminate(j2, Term::Ret);

            m.optimise(SIMPLIFY_CFG);
            assert!(
                m.blocks[j1].term.is_none(),
                "explicit-LOD sampleLevel (same_guard={same_guard}) should still coalesce"
            );
            m.write();
        }
    }

    #[cfg(windows)]
    #[test]
    fn simplify_cfg_and_licm_emit_valid_dxil_containers() {
        use crate::emit::shader::{SLOT_MEMORY, Shader};
        use crate::emit::validator::Validator;

        let mut s = Shader::new(false);
        s.threads = Some([64, 1, 1]);
        let b0 = s.entry;
        let dir = s.root_srv_handle(SLOT_MEMORY);
        let out_uav = s.root_uav_handle(0);
        let (i32t, void) = (s.t.i32, s.t.void);
        let (iu, mask1, align4) = (s.m.undef(i32t), s.m.i8(1), s.m.i32(4));
        let (k0, k1, k4) = (s.m.i32(0), s.m.i32(1), s.m.i32(4));

        // 1. Complementary double diamond + empty forwarding block before loop.
        let flat = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let is_nz = s.m.cmp(b0, pred::NE, flat, k0);
        let t1 = s.m.new_block();
        let j1 = s.m.new_block();
        let t2 = s.m.new_block();
        let j2 = s.m.new_block();
        let pre = s.m.new_block();
        let head = s.m.new_block();
        let latch = s.m.new_block();
        let exit = s.m.new_block();

        s.m.terminate(b0, Term::CondBr(is_nz, t1, j1));
        let a1 = s.m.bin(t1, Bin::Add, flat, k1);
        s.m.terminate(t1, Term::Br(j1));
        let p1 = s.m.phi(j1, i32t);
        s.m.set_phi(p1, vec![(a1, t1), (k0, b0)]);
        let is_z = s.m.cmp(j1, pred::EQ, flat, k0);
        s.m.terminate(j1, Term::CondBr(is_z, t2, j2));
        let a2 = s.m.bin(t2, Bin::Add, flat, k4);
        s.m.terminate(t2, Term::Br(j2));
        let p2 = s.m.phi(j2, i32t);
        s.m.set_phi(p2, vec![(a2, t2), (p1, j1)]);
        s.m.terminate(j2, Term::Br(pre));
        s.m.terminate(pre, Term::Br(head));

        // 2. Loop with pure SLOT_MEMORY load (hoists via LICM!) + empty latch.
        let iv = s.m.phi(head, i32t);
        let acc = s.m.phi(head, i32t);
        let pure_dir = s.op(
            head,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            s.t.res_ret,
            139,
            &[dir, k0, iu, mask1, align4],
        );
        s.m.mark_pure(pure_dir);
        let d_f = s.m.extract(head, pure_dir, 0);
        let d_i = s.m.cast(head, super::super::super::Cast::Bitcast, d_f, i32t);
        let next_acc = s.m.bin(head, Bin::Add, acc, d_i);
        let next_iv = s.m.bin(head, Bin::Add, iv, k1);
        let cont = s.m.cmp(head, pred::IULT, next_iv, k4);
        s.m.terminate(head, Term::CondBr(cont, latch, exit));
        s.m.terminate(latch, Term::Br(head));
        s.m.set_phi(iv, vec![(k0, pre), (next_iv, latch)]);
        s.m.set_phi(acc, vec![(p2, pre), (next_acc, latch)]);

        s.op(
            exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[out_uav, k0, iu, next_acc, iu, iu, iu, mask1, align4],
        );
        s.m.terminate(exit, Term::Ret);

        let mut dxil = s.finish();
        if let Ok(mut validator) = Validator::load(Validator::default_path().as_deref()) {
            validator
                .validate(&mut dxil)
                .expect("dxil.dll validates SimplifyCFG + LICM optimized shader");
        }
    }
}
