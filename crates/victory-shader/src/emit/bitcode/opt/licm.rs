//! [`LICM`]: Loop-Invariant Code Motion over reducible natural loops.
//!
//! Computes natural loops from [`Module::dominator_tree`] back-edges, verifies
//! reducibility (every predecessor of every non-header block lies inside the
//! loop), and processes loops **innermost-first**. Each loop reuses an existing
//! dedicated unconditional preheader `Br(H)` when one exists, or lazily
//! synthesizes a preheader (splitting header PHIs into outside/inside) only
//! when at least one instruction actually hoists.
//!
//! ## Exact Soundness Rules
//! - **Safe in `must_exec` (header + linear prefix before any `discard`) AND
//!   speculatively:** pure non-trapping `Bin` (`Add`/`Sub`/`Mul`/`And`/`Or`/
//!   `Xor`), `Cast`, `Cmp`, `Select`, `Extract`, `Gep`, `Attr::ReadNone` math
//!   and clamps (`dx.op.binary.i32` / `Tag::Clamp`), and
//!   `createHandleFromBinding` with `annotateHandle` (of a binding handle).
//! - **Safe in `must_exec` ONLY (strictly NO speculative hoist out of
//!   conditional branches):** `createHandleFromHeap` + `annotateHandle`
//!   (preserves wave-uniformity and branch-specific handle annotations),
//!   `cbufferLoadLegacy`, `getDimensions`, `self.pure_loads` (`SLOT_MEMORY`,
//!   `SLOT_STRIDES`), constant-global `Op::Load` (`space == 0`,
//!   `init.is_some()` — prevents OOB speculative LUT reads from guarded
//!   branches), `Shl`/`LShr`/`AShr` (only when RHS is a constant `< bits`),
//!   and `UDiv`/`SDiv`/`URem` (only when divisor is a non-zero constant, and
//!   `!= -1` for `SDiv`).
//! - **NEVER HOIST (hard deadlock / UB invariant):** non-pure `rawBufferLoad`
//!   SRVs, `textureLoad`, `sample*`, LDS/TGSM `Op::Load` (`space == 3`) —
//!   shaders contain cross-wave spin-polling loops with zero writes inside the
//!   loop — plus `Effect::Lanes` (`wave*`/`quad*`/derivatives), `Op::Phi`, and
//!   `Effect::Writes`.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::super::{Bin, Module, Op, Term, V, for_each_operand};
use super::{Effect, Tree, dominates, signed};

/// A natural loop detected from back-edges `(latch -> header)`.
pub(super) struct NaturalLoop {
    pub(super) header: usize,
    pub(super) blocks: Vec<usize>,
    pub(super) in_loop: Vec<bool>,
    pub(super) reducible: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HoistSafety {
    Never,
    MustExecOnly,
    Speculative,
}

impl Module {
    /// Computes all natural loops from dominator-tree back-edges `(latch -> H)`,
    /// ordered innermost-first (`(blocks.len(), header)`).
    pub(super) fn natural_loops(&self, tree: &Tree) -> Vec<NaturalLoop> {
        let n = self.blocks.len();
        let mut latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &h in &tree.order {
            for &p in &tree.preds[h] {
                if dominates(&tree.idom, h, p) {
                    latches.entry(h).or_default().push(p);
                }
            }
        }
        let mut loops = Vec::with_capacity(latches.len());
        for (header, h_latches) in latches {
            let mut in_loop = vec![false; n];
            let mut blocks = vec![header];
            in_loop[header] = true;
            let mut stack = Vec::new();
            for l in h_latches {
                if !in_loop[l] {
                    in_loop[l] = true;
                    blocks.push(l);
                    stack.push(l);
                }
            }
            while let Some(b) = stack.pop() {
                for &p in &tree.preds[b] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        blocks.push(p);
                        stack.push(p);
                    }
                }
            }
            // Sort loop blocks in RPO order so dominating blocks precede dominated ones.
            blocks.sort_unstable_by_key(|&b| tree.number[b]);
            // Reducible iff every reachable predecessor of every non-header block is in the loop.
            let reducible = blocks
                .iter()
                .all(|&b| b == header || tree.preds[b].iter().all(|&p| in_loop[p]));
            loops.push(NaturalLoop {
                header,
                blocks,
                in_loop,
                reducible,
            });
        }
        loops.sort_unstable_by_key(|lp| (lp.blocks.len(), lp.header));
        loops
    }

    /// Whether instruction `i` is `dx.op.discard`.
    pub(super) fn is_discard(&self, i: u32) -> bool {
        matches!(
            &self.insts[i as usize].op,
            Op::Call(f, _)
                if self.funcs[*f as usize]
                    .name
                    .strip_prefix("dx.op.")
                    .unwrap_or(&self.funcs[*f as usize].name)
                    .starts_with("discard")
        )
    }

    /// Exact hoisting safety classification for instruction `i`.
    fn hoist_safety(&self, effects: &[Effect], i: u32) -> HoistSafety {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Phi(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => HoistSafety::Never,
            Op::Bin(op, _, b) => match op {
                Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor => {
                    HoistSafety::Speculative
                }
                Bin::Shl | Bin::LShr | Bin::AShr => {
                    if let Some(bits) = self.int_bits(inst.ty)
                        && self.int_k(*b).is_some_and(|(_, k)| k < u64::from(bits))
                    {
                        HoistSafety::MustExecOnly
                    } else {
                        HoistSafety::Never
                    }
                }
                Bin::UDiv | Bin::URem => {
                    if self.int_k(*b).is_some_and(|(_, k)| k != 0) {
                        HoistSafety::MustExecOnly
                    } else {
                        HoistSafety::Never
                    }
                }
                Bin::SDiv => {
                    if let Some(bits) = self.int_bits(inst.ty)
                        && self
                            .int_k(*b)
                            .is_some_and(|(_, k)| k != 0 && signed(bits, k) != -1)
                    {
                        HoistSafety::MustExecOnly
                    } else {
                        HoistSafety::Never
                    }
                }
            },
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => {
                HoistSafety::Speculative
            }
            Op::Load(p) => {
                // Follow GEP chains to the underlying base pointer.
                let mut cur = *p;
                while let V::Inst(g) = cur {
                    if let Op::Gep(_, base, _) = self.insts[g as usize].op {
                        cur = base;
                    } else {
                        break;
                    }
                }
                match cur {
                    V::Global(g)
                        if self.globals[g as usize].space == 0
                            && self.globals[g as usize].init.is_some() =>
                    {
                        // MustExecOnly: conditional LUT loads inside branches
                        // must never be speculatively executed out-of-bounds.
                        HoistSafety::MustExecOnly
                    }
                    // NEVER hoist LDS/TGSM (`space == 3`) or non-constant loads!
                    _ => HoistSafety::Never,
                }
            }
            Op::Call(f, args) => {
                if self.pure_loads.contains(&i) {
                    return HoistSafety::MustExecOnly;
                }
                let func = &self.funcs[*f as usize];
                let short = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                // Hard guard: never hoist wave/quad/derivative/helper-lane ops.
                if short.starts_with("wave")
                    || short.starts_with("quad")
                    || short.starts_with("deriv")
                    || short.starts_with("isHelperLane")
                {
                    return HoistSafety::Never;
                }
                if short == "unary.f32"
                    && args
                        .first()
                        .and_then(|&v| self.int_k(v))
                        .is_some_and(|(_, code)| (83..=86).contains(&code))
                {
                    return HoistSafety::Never;
                }
                match effects[*f as usize] {
                    // Hard deadlock/UB guard: never hoist non-pure memory reads,
                    // cross-lane ops, or side-effecting calls.
                    Effect::Writes | Effect::Lanes | Effect::Reads => HoistSafety::Never,
                    Effect::Pure => {
                        if short == "createHandleFromHeap" {
                            // Wave-uniformity invariant: must_exec only!
                            HoistSafety::MustExecOnly
                        } else if short == "annotateHandle" {
                            // Speculative ONLY when annotating a `createHandleFromBinding`;
                            // heap handles (or other handles) stay `MustExecOnly`.
                            let from_binding = matches!(
                                args.get(1),
                                Some(&V::Inst(hi))
                                    if matches!(
                                        self.insts[hi as usize].op,
                                        Op::Call(hf, _)
                                            if self.funcs[hf as usize].name
                                                == "dx.op.createHandleFromBinding"
                                    )
                            );
                            if from_binding {
                                HoistSafety::Speculative
                            } else {
                                HoistSafety::MustExecOnly
                            }
                        } else if short.starts_with("cbufferLoadLegacy")
                            || short.starts_with("getDimensions")
                        {
                            HoistSafety::MustExecOnly
                        } else {
                            // `createHandleFromBinding`, `Attr::ReadNone` math,
                            // `Tag::Clamp` (`binary.i32`), `unaryBits.i32`, etc.
                            HoistSafety::Speculative
                        }
                    }
                }
            }
        }
    }

    /// [`LICM`]: hoists loop-invariant instructions out of reducible natural
    /// loops (innermost-first) into reused or lazily synthesized preheaders.
    pub(super) fn licm(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let mut loops = self.natural_loops(&tree);
        if !loops.iter().any(|lp| lp.reducible && lp.header != 0) {
            return false;
        }

        let effects = self.effects();
        let mut preds = tree.preds;
        let mut reached: Vec<bool> = tree.number.iter().map(|&n| n != usize::MAX).collect();
        let mut any_hoisted = false;

        for idx in 0..loops.len() {
            if !loops[idx].reducible || loops[idx].header == 0 {
                continue;
            }
            let h = loops[idx].header;
            let outside_preds: Vec<usize> = preds[h]
                .iter()
                .copied()
                .filter(|&p| p < loops[idx].in_loop.len() && !loops[idx].in_loop[p])
                .collect();
            if outside_preds.is_empty() {
                continue;
            }

            // Compute `must_exec` linear prefix starting at header `h`, stopping
            // before any `dx.op.discard` so active lane masks stay identical.
            let mut must_exec_limit: HashMap<usize, usize> = HashMap::new();
            let mut cur = h;
            loop {
                let limit = self.blocks[cur]
                    .body
                    .iter()
                    .position(|&i| self.is_discard(i))
                    .unwrap_or(self.blocks[cur].body.len());
                must_exec_limit.insert(cur, limit);
                if limit < self.blocks[cur].body.len() {
                    break;
                }
                if let Some(Term::Br(next)) = self.blocks[cur].term
                    && next != h
                    && next < loops[idx].in_loop.len()
                    && loops[idx].in_loop[next]
                    && !must_exec_limit.contains_key(&next)
                    && preds[next].len() == 1
                    && preds[next][0] == cur
                {
                    cur = next;
                } else {
                    break;
                }
            }

            // Mark every instruction currently defined inside this loop.
            let mut def_in_loop = vec![false; self.insts.len()];
            for &b in &loops[idx].blocks {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_in_loop[i as usize] = true;
                }
            }

            // Fixpoint discovery of hoistable instructions in topological order.
            let mut hoisted_order: Vec<u32> = Vec::new();
            let mut hoisted_set: HashSet<u32> = HashSet::new();
            loop {
                let mut found = false;
                for &b in &loops[idx].blocks {
                    let must_limit = must_exec_limit.get(&b).copied().unwrap_or(0);
                    for (pos, &i) in self.blocks[b].body.iter().enumerate() {
                        if !def_in_loop[i as usize] {
                            continue;
                        }
                        let safety = self.hoist_safety(&effects, i);
                        let allowed = match safety {
                            HoistSafety::Never => false,
                            HoistSafety::MustExecOnly => pos < must_limit,
                            HoistSafety::Speculative => true,
                        };
                        if !allowed {
                            continue;
                        }
                        let mut invariant = true;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(op_i) = v
                                && def_in_loop[op_i as usize]
                            {
                                invariant = false;
                            }
                        });
                        if invariant {
                            def_in_loop[i as usize] = false;
                            hoisted_order.push(i);
                            hoisted_set.insert(i);
                            found = true;
                        }
                    }
                }
                if !found {
                    break;
                }
            }

            if hoisted_order.is_empty() {
                continue;
            }
            any_hoisted = true;

            // Reuse an existing dedicated `Br(H)` outside predecessor, or lazily
            // synthesize a preheader `PH` and split `H`'s PHIs into outside/inside.
            let reuse_ph = if outside_preds.len() == 1
                && self.blocks[outside_preds[0]].term == Some(Term::Br(h))
            {
                Some(outside_preds[0])
            } else {
                None
            };

            if let Some(ph) = reuse_ph {
                self.blocks[ph].body.extend_from_slice(&hoisted_order);
            } else {
                let ph = self.new_block();
                self.blocks[ph].term = Some(Term::Br(h));

                let mut outside_unique = outside_preds.clone();
                outside_unique.sort_unstable();
                outside_unique.dedup();
                for p in outside_unique {
                    match self.blocks[p].term {
                        Some(Term::Br(t)) if t == h => {
                            self.blocks[p].term = Some(Term::Br(ph));
                        }
                        Some(Term::CondBr(c, t, f)) => {
                            let nt = if t == h { ph } else { t };
                            let nf = if f == h { ph } else { f };
                            self.blocks[p].term = Some(Term::CondBr(c, nt, nf));
                        }
                        _ => {}
                    }
                }

                // Split `H`'s PHIs into outside (moved to `ph` if >1 distinct value)
                // and inside (kept in `H`, receiving one entry from `ph`).
                let h_phis = self.blocks[h].phis.clone();
                for phi in h_phis {
                    let ty = self.insts[phi as usize].ty;
                    let Op::Phi(incoming) =
                        std::mem::replace(&mut self.insts[phi as usize].op, Op::Phi(Vec::new()))
                    else {
                        unreachable!();
                    };
                    let mut outside = Vec::new();
                    let mut inside = Vec::new();
                    for (v, from) in incoming {
                        if from < loops[idx].in_loop.len() && loops[idx].in_loop[from] {
                            inside.push((v, from));
                        } else if from < reached.len() && reached[from] {
                            outside.push((v, from));
                        }
                    }
                    if !outside.is_empty() {
                        let first = outside[0].0;
                        let all_same = outside.iter().all(|&(v, _)| v == first);
                        let ph_val = if all_same {
                            first
                        } else {
                            let ph_phi = self.phi(ph, ty);
                            self.set_phi(ph_phi, outside);
                            ph_phi
                        };
                        inside.push((ph_val, ph));
                    }
                    self.insts[phi as usize].op = Op::Phi(inside);
                }

                self.blocks[ph].body.extend_from_slice(&hoisted_order);

                reached.push(true);
                preds.push(outside_preds);
                preds[h].retain(|&p| p < loops[idx].in_loop.len() && loops[idx].in_loop[p]);
                preds[h].push(ph);

                // Any enclosing outer loop containing `h` (with `outer.header != h`)
                // also contains the newly synthesized preheader `ph`.
                let total_blocks = self.blocks.len();
                for outer in &mut loops[idx + 1..] {
                    outer.in_loop.resize(total_blocks, false);
                    if outer.header != h && outer.in_loop[h] {
                        outer.in_loop[ph] = true;
                        outer.blocks.push(ph);
                    }
                }
            }

            // Remove hoisted instructions from their original loop blocks.
            for &b in &loops[idx].blocks {
                self.blocks[b].body.retain(|i| !hoisted_set.contains(i));
            }
        }

        any_hoisted
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{Kit, kit, run};
    use super::super::{ALL, LICM};
    use super::super::super::{Attr, Bin, Cast, Op, Term, V, pred};

    /// Helper: builds a simple 1-preheader loop `entry -> head -> latch -> head / exit`
    /// where `head` has an induction counter `0..limit`.
    #[test]
    fn licm_hoists_pure_math_clamp_cbv_pure_load_and_binding_handle_from_header() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let f_bin3_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, i32t]);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i32t]);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let f_cbuf_ty = m.func_ty(cbuf_ty, vec![i32t, handle_ty, i32t]);
        let f_dim_ty = m.func_ty(i32t, vec![i32t, handle_ty]);
        let f_raw_ty = m.func_ty(i32t, vec![i32t, handle_ty, i32t]);

        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let bin_i32 = m.function("dx.op.binary.i32", f_bin3_ty, Some(Attr::ReadNone), false);
        let from_binding = m.function(
            "dx.op.createHandleFromBinding",
            f_bind_ty,
            Some(Attr::ReadNone),
            false,
        );
        let from_heap = m.function(
            "dx.op.createHandleFromHeap",
            f_heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let annotate = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let cbuf_load = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            f_cbuf_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let get_dims = m.function("dx.op.getDimensions", f_dim_ty, Some(Attr::ReadOnly), false);
        let raw_load = m.function(
            "dx.op.rawBufferLoad.i32",
            f_raw_ty,
            Some(Attr::ReadOnly),
            false,
        );

        let (k0, k1, k4, k11, k40, k100) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(11),
            m.i32(40),
            m.i32(100),
        );
        let props = m.aggregate(props_ty, &[k11, k0]);
        let base_in = m.call(entry, load_input, vec![k0, k0]);

        // Constant global table (`space == 0`, `init.is_some()`).
        let arr_ty = m.array(4, i32t);
        let (t10, t20, t30, t40) = (m.i32(10), m.i32(20), m.i32(30), m.i32(40));
        let tbl_init = m.aggregate(arr_ty, &[t10, t20, t30, t40]);
        let tbl = m.constant_global("lut", tbl_init);

        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(head));

        let iv = m.phi(head, i32t);
        // Loop-invariant chain inside `head` (`must_exec`):
        let inv_add = m.bin(head, Bin::Add, base_in, k1);
        let inv_shl = m.bin(head, Bin::Shl, inv_add, k4);
        let inv_div = m.bin(head, Bin::UDiv, inv_shl, k4);
        let inv_clamp = m.call(head, bin_i32, vec![k40, inv_div, k100]);
        let inv_bind = m.call(head, from_binding, vec![k0, k1]);
        let inv_bind_ann = m.call(head, annotate, vec![k0, inv_bind, props]);
        let inv_heap = m.call(head, from_heap, vec![k0, inv_clamp, k0]);
        let inv_heap_ann = m.call(head, annotate, vec![k0, inv_heap, props]);
        let inv_cbuf = m.call(head, cbuf_load, vec![k0, inv_bind_ann, k0]);
        let inv_cbuf_w = m.extract(head, inv_cbuf, 0);
        let inv_dim = m.call(head, get_dims, vec![k0, inv_heap_ann]);
        let inv_pure_dir = m.call(head, raw_load, vec![k0, inv_bind_ann, k0]);
        m.mark_pure(inv_pure_dir);
        let tbl_ptr = m.element(head, tbl, k1);
        let inv_tbl_val = m.load(head, tbl_ptr);

        // Combine with loop-variant `iv` and store.
        let s1 = m.bin(head, Bin::Add, inv_cbuf_w, inv_dim);
        let s2 = m.bin(head, Bin::Add, inv_pure_dir, inv_tbl_val);
        let s3 = m.bin(head, Bin::Add, s1, s2);
        let out = m.bin(head, Bin::Add, s3, iv);
        m.call(head, writes, vec![iv, out]);

        let next = m.bin(head, Bin::Add, iv, k1);
        let cont = m.cmp(head, pred::IULT, next, k4);
        m.terminate(head, Term::CondBr(cont, head, exit));
        m.set_phi(iv, vec![(k0, entry), (next, head)]);
        m.terminate(exit, Term::Ret);

        let blocks_before = m.blocks.len();
        m.optimise(LICM);

        // Existing `entry -> Br(head)` must be REUSED (no new preheader block synthesized).
        assert_eq!(m.blocks.len(), blocks_before, "dedicated Br(H) preheader reused");
        let in_entry = |v: V| match v {
            V::Inst(i) => m.blocks[entry].body.contains(&i),
            _ => false,
        };
        for (name, v) in [
            ("inv_add", inv_add),
            ("inv_shl", inv_shl),
            ("inv_div", inv_div),
            ("inv_clamp", inv_clamp),
            ("inv_bind", inv_bind),
            ("inv_bind_ann", inv_bind_ann),
            ("inv_heap", inv_heap),
            ("inv_heap_ann", inv_heap_ann),
            ("inv_cbuf", inv_cbuf),
            ("inv_cbuf_w", inv_cbuf_w),
            ("inv_dim", inv_dim),
            ("inv_pure_dir", inv_pure_dir),
            ("tbl_ptr", tbl_ptr),
            ("inv_tbl_val", inv_tbl_val),
            ("s1", s1),
            ("s2", s2),
            ("s3", s3),
        ] {
            assert!(in_entry(v), "{name} should hoist into reused preheader");
        }
        // Only loop-variant instructions (`out`, `writes`, `next`, `cont`) remain in `head`.
        assert_eq!(m.blocks[head].body.len(), 4);
        m.write();
    }

    #[test]
    fn licm_never_speculatively_hoists_heap_handle_cbv_or_pure_load_from_cond_branch() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i32t]);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, i32t]);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let f_cbuf_ty = m.func_ty(cbuf_ty, vec![i32t, handle_ty, i32t]);
        let f_raw_ty = m.func_ty(i32t, vec![i32t, handle_ty, i32t]);

        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let from_heap = m.function(
            "dx.op.createHandleFromHeap",
            f_heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let from_binding = m.function(
            "dx.op.createHandleFromBinding",
            f_bind_ty,
            Some(Attr::ReadNone),
            false,
        );
        let annotate = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let cbuf_load = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            f_cbuf_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let raw_load = m.function(
            "dx.op.rawBufferLoad.i32",
            f_raw_ty,
            Some(Attr::ReadOnly),
            false,
        );

        let (k0, k1, k2, k4, k11) = (m.i32(0), m.i32(1), m.i32(2), m.i32(4), m.i32(11));
        let props = m.aggregate(props_ty, &[k11, k0]);
        let base = m.call(entry, load_input, vec![k0, k0]);

        let head = m.new_block();
        let cond_then = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(head));

        let iv = m.phi(head, i32t);
        let is_odd = m.bin(head, Bin::And, iv, k1);
        let take = m.cmp(head, pred::NE, is_odd, k0);
        m.terminate(head, Term::CondBr(take, cond_then, latch));

        // Inside conditional branch (NOT `must_exec`):
        // - `spec_add` and `spec_bind`/`spec_bind_ann`: MAY speculatively hoist!
        // - `cond_heap`, `cond_heap_ann`, `cond_cbuf`, `cond_pure`, `cond_shl`, `cond_div`:
        //   MUST STAY inside `cond_then`!
        let spec_add = m.bin(cond_then, Bin::Add, base, k2);
        let spec_bind = m.call(cond_then, from_binding, vec![k0, k1]);
        let spec_bind_ann = m.call(cond_then, annotate, vec![k0, spec_bind, props]);
        let cond_heap = m.call(cond_then, from_heap, vec![k0, spec_add, k0]);
        let cond_heap_ann = m.call(cond_then, annotate, vec![k0, cond_heap, props]);
        let cond_cbuf = m.call(cond_then, cbuf_load, vec![k0, spec_bind_ann, k0]);
        let cond_cbuf_w = m.extract(cond_then, cond_cbuf, 0);
        let cond_pure = m.call(cond_then, raw_load, vec![k0, cond_heap_ann, k0]);
        m.mark_pure(cond_pure);
        let cond_shl = m.bin(cond_then, Bin::Shl, base, k2);
        let cond_div = m.bin(cond_then, Bin::UDiv, base, k2);
        let sum1 = m.bin(cond_then, Bin::Add, cond_cbuf_w, cond_pure);
        let sum2 = m.bin(cond_then, Bin::Add, cond_shl, cond_div);
        let sum3 = m.bin(cond_then, Bin::Add, sum1, sum2);
        m.call(cond_then, writes, vec![iv, sum3]);
        m.terminate(cond_then, Term::Br(latch));

        let next = m.bin(latch, Bin::Add, iv, k1);
        let cont = m.cmp(latch, pred::IULT, next, k4);
        m.terminate(latch, Term::CondBr(cont, head, exit));
        m.set_phi(iv, vec![(k0, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        m.optimise(LICM);

        let in_blk = |blk: usize, v: V| match v {
            V::Inst(i) => m.blocks[blk].body.contains(&i),
            _ => false,
        };
        assert!(in_blk(entry, spec_add), "pure Add speculatively hoists");
        assert!(in_blk(entry, spec_bind), "createHandleFromBinding speculatively hoists");
        assert!(
            in_blk(entry, spec_bind_ann),
            "annotateHandle(fromBinding) speculatively hoists"
        );
        for (name, v) in [
            ("cond_heap", cond_heap),
            ("cond_heap_ann", cond_heap_ann),
            ("cond_cbuf", cond_cbuf),
            ("cond_pure", cond_pure),
            ("cond_shl", cond_shl),
            ("cond_div", cond_div),
        ] {
            assert!(
                in_blk(cond_then, v),
                "{name} MUST NOT speculatively hoist out of conditional branch"
            );
            assert!(!in_blk(entry, v), "{name} must not appear in preheader");
        }
        m.write();
    }

    #[test]
    fn licm_never_hoists_spin_polling_srv_texture_lds_or_wave_ops() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, i32t]);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let f_srv_ty = m.func_ty(i32t, vec![i32t, handle_ty, i32t]);
        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);

        let from_binding = m.function(
            "dx.op.createHandleFromBinding",
            f_bind_ty,
            Some(Attr::ReadNone),
            false,
        );
        let annotate = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let raw_srv = m.function(
            "dx.op.rawBufferLoad.i32",
            f_srv_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let tex_load = m.function(
            "dx.op.textureLoad.i32",
            f_srv_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let sample = m.function("dx.op.sample.f32", f_srv_ty, Some(Attr::ReadOnly), false);
        let wave_first = m.function(
            "dx.op.waveReadLaneFirst.i32",
            f_wave_ty,
            Some(Attr::NoUnwind),
            false,
        );

        // LDS/TGSM global (`space == 3`, `init == None`).
        let lds_arr = m.array(16, i32t);
        let lds = m.global("tgsm", lds_arr, 3);
        let (k0, k1, k11) = (m.i32(0), m.i32(1), m.i32(11));
        let props = m.aggregate(props_ty, &[k11, k0]);
        let h_raw = m.call(entry, from_binding, vec![k0, k0]);
        let h = m.call(entry, annotate, vec![k0, h_raw, props]);

        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(head));

        // Cross-wave spin-polling loop with ZERO writes inside the loop!
        // NONE of these loads or wave ops may EVER hoist!
        let srv_v = m.call(head, raw_srv, vec![k0, h, k0]);
        let tex_v = m.call(head, tex_load, vec![k0, h, k0]);
        let smp_v = m.call(head, sample, vec![k0, h, k0]);
        let lds_ptr = m.element(head, lds, k0);
        let lds_v = m.load(head, lds_ptr);
        let wave_v = m.call(head, wave_first, vec![k0, k1]);

        let s1 = m.bin(head, Bin::Or, srv_v, tex_v);
        let s2 = m.bin(head, Bin::Or, smp_v, lds_v);
        let s3 = m.bin(head, Bin::Or, s1, s2);
        let s4 = m.bin(head, Bin::Or, s3, wave_v);
        let keep_spinning = m.cmp(head, pred::EQ, s4, k0);
        m.terminate(head, Term::CondBr(keep_spinning, head, exit));
        m.call(exit, writes, vec![k0, s4]);
        m.terminate(exit, Term::Ret);

        m.optimise(ALL);

        let in_head = |v: V| match v {
            V::Inst(i) => m.blocks[head].body.contains(&i),
            _ => false,
        };
        for (name, v) in [
            ("non-pure rawBufferLoad SRV", srv_v),
            ("textureLoad", tex_v),
            ("sample*", smp_v),
            ("LDS Op::Load (space == 3)", lds_v),
            ("waveReadLaneFirst", wave_v),
        ] {
            assert!(in_head(v), "HARD INVARIANT: {name} must NEVER hoist out of spin-poll loop");
        }
        // Note: pure `lds_ptr` (Gep) CAN hoist; the `Op::Load` itself stays in `head`.
        m.write();
    }

    #[test]
    fn licm_lazily_synthesizes_preheader_splitting_phis_and_handles_nested_loops() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k3, k7) = (m.i32(0), m.i32(1), m.i32(3), m.i32(7));

        let x = m.call(entry, load_input, vec![k0, k0]);
        let y = m.call(entry, load_input, vec![k1, k0]);
        let c = m.cmp(entry, pred::NE, x, k0);

        // Two outside entries (`p1`, `p2`) into outer loop header `outer_h`, which
        // contains inner loop `inner_h` (nested).
        let p1 = m.new_block();
        let p2 = m.new_block();
        let outer_h = m.new_block();
        let inner_h = m.new_block();
        let outer_latch = m.new_block();
        let exit = m.new_block();

        m.terminate(entry, Term::CondBr(c, p1, p2));
        let init1 = m.bin(p1, Bin::Add, x, k1);
        m.terminate(p1, Term::Br(outer_h));
        let init2 = m.bin(p2, Bin::Add, y, k3);
        m.terminate(p2, Term::Br(outer_h));

        let outer_i = m.phi(outer_h, i32t);
        let outer_acc = m.phi(outer_h, i32t);
        m.terminate(outer_h, Term::Br(inner_h));

        let inner_j = m.phi(inner_h, i32t);
        // `inv_both` depends only on `x` and `y` -> hoists out of inner AND outer!
        let inv_both = m.bin(inner_h, Bin::Add, x, y);
        // `inv_inner_only` depends on `outer_i` -> hoists out of inner into `outer_h`, stays in outer!
        let inv_inner_only = m.bin(inner_h, Bin::Mul, outer_i, k7);
        let val = m.bin(inner_h, Bin::Add, inv_both, inv_inner_only);
        let val2 = m.bin(inner_h, Bin::Add, val, outer_acc);
        let val3 = m.bin(inner_h, Bin::Add, val2, inner_j);
        m.call(inner_h, writes, vec![inner_j, val3]);
        let next_j = m.bin(inner_h, Bin::Add, inner_j, k1);
        let cont_j = m.cmp(inner_h, pred::IULT, next_j, k3);
        m.terminate(inner_h, Term::CondBr(cont_j, inner_h, outer_latch));
        m.set_phi(inner_j, vec![(k0, outer_h), (next_j, inner_h)]);

        let next_i = m.bin(outer_latch, Bin::Add, outer_i, k1);
        let next_acc = m.bin(outer_latch, Bin::Add, outer_acc, k1);
        let cont_i = m.cmp(outer_latch, pred::IULT, next_i, k3);
        m.terminate(outer_latch, Term::CondBr(cont_i, outer_h, exit));
        m.set_phi(
            outer_i,
            vec![(k0, p1), (k0, p2), (next_i, outer_latch)],
        );
        m.set_phi(
            outer_acc,
            vec![(init1, p1), (init2, p2), (next_acc, outer_latch)],
        );
        m.terminate(exit, Term::Ret);

        let before0 = run(&m, &[0, 5]);
        let before1 = run(&m, &[4, 9]);
        let blocks_before = m.blocks.len();

        m.optimise(LICM);

        // Exactly ONE synthesized preheader for `outer_h` (`inner_h` reused `outer_h`).
        assert_eq!(m.blocks.len(), blocks_before + 1);
        let ph = blocks_before;
        let V::Inst(inv_both_i) = inv_both else { unreachable!() };
        let V::Inst(inv_inner_i) = inv_inner_only else { unreachable!() };
        assert!(
            m.blocks[ph].body.contains(&inv_both_i),
            "fully invariant op hoists through inner AND outer loop into synthesized outer preheader"
        );
        assert!(
            m.blocks[outer_h].body.contains(&inv_inner_i),
            "outer-variant op hoists out of inner loop into outer_h"
        );
        // `outer_acc` had 2 distinct outside values -> 1 PHI in `ph`; `outer_i` had same `k0` -> no PHI needed!
        assert_eq!(m.blocks[ph].phis.len(), 1);
        assert_eq!(run(&m, &[0, 5]), before0);
        assert_eq!(run(&m, &[4, 9]), before1);
        m.write();
    }

    #[test]
    fn licm_skips_irreducible_loops_and_non_const_shift_or_div_zero() {
        // 1. Non-const shift & div-by-0 stay in loop header (never hoisted).
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k32) = (m.i32(0), m.i32(1), m.i32(32));
        let a = m.call(entry, load_input, vec![k0, k0]);
        let b_in = m.call(entry, load_input, vec![k1, k0]);

        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(head));

        let iv = m.phi(head, i32t);
        let shl_var = m.bin(head, Bin::Shl, a, b_in);
        let shl_oob = m.bin(head, Bin::Shl, a, k32);
        let div_var = m.bin(head, Bin::UDiv, a, b_in);
        let div_zero = m.bin(head, Bin::UDiv, a, k0);
        let k_neg1 = m.i32(u32::MAX);
        let sdiv_neg1 = m.bin(head, Bin::SDiv, a, k_neg1);
        let s = m.bin(head, Bin::Add, shl_var, shl_oob);
        let s = m.bin(head, Bin::Add, s, div_var);
        let s = m.bin(head, Bin::Add, s, div_zero);
        let s = m.bin(head, Bin::Add, s, sdiv_neg1);
        m.call(head, writes, vec![iv, s]);
        let next = m.bin(head, Bin::Add, iv, k1);
        let cont = m.cmp(head, pred::IULT, next, k1);
        m.terminate(head, Term::CondBr(cont, head, exit));
        m.set_phi(iv, vec![(k0, entry), (next, head)]);
        m.terminate(exit, Term::Ret);

        m.optimise(LICM);
        for (name, v) in [
            ("shl_var", shl_var),
            ("shl_oob", shl_oob),
            ("div_var", div_var),
            ("div_zero", div_zero),
            ("sdiv_neg1", sdiv_neg1),
        ] {
            let V::Inst(i) = v else { unreachable!() };
            assert!(m.blocks[head].body.contains(&i), "{name} must not hoist");
        }
        m.write();

        // 2. Irreducible 2-entry loop: must not hoist or crash, and stays bit-exact.
        let Kit {
            mut m,
            b: b0,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let h1 = m.new_block();
        let h2 = m.new_block();
        let exit = m.new_block();
        let x = m.call(b0, load_input, vec![k0, k0]);
        let c = m.cmp(b0, pred::NE, x, k0);
        m.terminate(b0, Term::CondBr(c, h1, h2));

        let cnt1 = m.phi(h1, i32t);
        let inv = m.bin(h1, Bin::Add, x, k1);
        let o1 = m.bin(h1, Bin::Add, inv, cnt1);
        m.call(h1, writes, vec![cnt1, o1]);
        let next1 = m.bin(h1, Bin::Add, cnt1, k1);
        let go2 = m.cmp(h1, pred::IULT, next1, k2);
        m.terminate(h1, Term::CondBr(go2, h2, exit));

        let cnt2 = m.phi(h2, i32t);
        let next2 = m.bin(h2, Bin::Add, cnt2, k1);
        let go1 = m.cmp(h2, pred::IULT, next2, k2);
        m.terminate(h2, Term::CondBr(go1, h1, exit));

        m.set_phi(cnt1, vec![(k0, b0), (next2, h2)]);
        m.set_phi(cnt2, vec![(k0, b0), (next1, h1)]);
        m.terminate(exit, Term::Ret);

        let b_res0 = run(&m, &[0]);
        let b_res1 = run(&m, &[5]);
        m.optimise(LICM);
        assert_eq!(run(&m, &[0]), b_res0);
        assert_eq!(run(&m, &[5]), b_res1);
        m.write();
    }

    #[test]
    fn licm_stops_must_exec_at_discard_in_header() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let f_disc_ty = m.func_ty(void, vec![i32t, i1t]);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i32t]);
        let f_raw_ty = m.func_ty(i32t, vec![i32t, handle_ty, i32t]);
        let discard = m.function("dx.op.discard", f_disc_ty, Some(Attr::NoUnwind), false);
        let from_heap = m.function(
            "dx.op.createHandleFromHeap",
            f_heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let raw_load = m.function(
            "dx.op.rawBufferLoad.i32",
            f_raw_ty,
            Some(Attr::ReadOnly),
            false,
        );

        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let head = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(head));

        let iv = m.phi(head, i32t);
        let kill = m.cmp(head, pred::EQ, iv, k1);
        let op82 = m.i32(82);
        m.call(head, discard, vec![op82, kill]);
        // After `discard`, active lane mask may differ from entry -> MustExecOnly must NOT hoist!
        let h_after = m.call(head, from_heap, vec![k0, k0, k0]);
        let v = m.call(head, raw_load, vec![k0, h_after, iv]);
        m.call(head, writes, vec![iv, v]);
        let next = m.bin(head, Bin::Add, iv, k1);
        let cont = m.cmp(head, pred::IULT, next, k2);
        m.terminate(head, Term::CondBr(cont, head, exit));
        m.set_phi(iv, vec![(k0, entry), (next, head)]);
        m.terminate(exit, Term::Ret);

        let _ = Cast::Bitcast;
        let _ = Op::Phi(Vec::new());
        m.optimise(LICM);

        let V::Inst(h_i) = h_after else { unreachable!() };
        assert!(
            m.blocks[head].body.contains(&h_i),
            "createHandleFromHeap after discard must stay in loop header"
        );
        m.write();
    }

    #[test]
    fn licm_constant_global_load_hoists_from_must_exec_but_not_cond_branch() {
        let Kit {
            mut m,
            b: entry,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f_in_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", f_in_ty, Some(Attr::ReadNone), false);
        let (k0, k1, k4) = (m.i32(0), m.i32(1), m.i32(4));
        let base_idx = m.call(entry, load_input, vec![k0, k0]);

        // Constant global LUT (`space == 0`, `init.is_some()`).
        let arr_ty = m.array(4, i32t);
        let (t10, t20, t30, t40) = (m.i32(10), m.i32(20), m.i32(30), m.i32(40));
        let tbl_init = m.aggregate(arr_ty, &[t10, t20, t30, t40]);
        let tbl = m.constant_global("lut", tbl_init);

        let head = m.new_block();
        let cond_then = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        m.terminate(entry, Term::Br(head));

        let iv = m.phi(head, i32t);
        // `must_exec` constant-global load in header -> MUST hoist into `entry`!
        let must_ptr = m.element(head, tbl, k1);
        let must_lut = m.load(head, must_ptr);

        // Guard `base_idx < 4` protects `cond_lut` from OOB access when `base_idx >= 4`.
        let in_bounds = m.cmp(head, pred::IULT, base_idx, k4);
        m.terminate(head, Term::CondBr(in_bounds, cond_then, latch));

        // Conditional constant-global load inside `if` -> MUST NOT speculatively hoist!
        let cond_ptr = m.element(cond_then, tbl, base_idx);
        let cond_lut = m.load(cond_then, cond_ptr);
        let sum = m.bin(cond_then, Bin::Add, must_lut, cond_lut);
        m.call(cond_then, writes, vec![iv, sum]);
        m.terminate(cond_then, Term::Br(latch));

        let next = m.bin(latch, Bin::Add, iv, k1);
        let cont = m.cmp(latch, pred::IULT, next, k4);
        m.terminate(latch, Term::CondBr(cont, head, exit));
        m.set_phi(iv, vec![(k0, entry), (next, latch)]);
        m.terminate(exit, Term::Ret);

        m.optimise(LICM);

        let in_blk = |blk: usize, v: V| match v {
            V::Inst(i) => m.blocks[blk].body.contains(&i),
            _ => false,
        };
        assert!(
            in_blk(entry, must_lut),
            "must_exec constant-global load in header MUST hoist to preheader"
        );
        assert!(
            !in_blk(head, must_lut),
            "hoisted must_exec constant-global load removed from header"
        );
        assert!(
            in_blk(cond_then, cond_lut),
            "conditional constant-global load MUST NOT speculatively hoist out of branch"
        );
        assert!(
            !in_blk(entry, cond_lut),
            "conditional constant-global load must not appear in preheader"
        );
        m.write();
    }
}
