//! Cross-block reuse of uniform heap descriptors and raw SRV loads.

use std::collections::{HashMap, VecDeque};

use super::opt::{Effect, WriteKind, map_operands, write_kind};
use super::uniformity::{Control, uniform};
use super::{Bin, Const, Module, Op, V, pred};
use crate::emit::shader::CONSTANTS_REACH;

/// A descriptor index made of group-uniform values. Keep the leaves as SSA
/// values, so different reads or different dynamic definitions never match.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Index {
    Value(V),
    Binary(Bin, Box<[Index; 2]>),
    Minimum(u32, V, Box<[Index; 2]>),
}

impl Index {
    fn parse(m: &Module, v: V, depth: u32) -> Self {
        if depth != 0
            && let V::Inst(i) = v
        {
            match &m.insts[i as usize].op {
                Op::Bin(op @ (Bin::Add | Bin::And | Bin::Or | Bin::Shl | Bin::LShr), a, b)
                    if m.int_bits(m.type_of(v)) == Some(32) =>
                {
                    return Self::Binary(
                        *op,
                        Box::new([*a, *b].map(|v| Self::parse(m, v, depth - 1))),
                    );
                }
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.binary.i32" => {
                    if let [code, a, b] = args[..]
                        && m.int_k(code) == Some((32, 40))
                    {
                        return Self::Minimum(
                            *f,
                            code,
                            Box::new([a, b].map(|v| Self::parse(m, v, depth - 1))),
                        );
                    }
                }
                _ => {}
            }
        }
        Self::Value(v)
    }

    fn available(&self, dominates: &impl Fn(V) -> bool) -> bool {
        match self {
            Self::Value(v) => dominates(*v),
            Self::Binary(_, args) | Self::Minimum(_, _, args) => {
                args.iter().all(|arg| arg.available(dominates))
            }
        }
    }

    fn emit(&self, m: &mut Module, b: usize) -> V {
        match self {
            Self::Value(v) => *v,
            Self::Binary(op, args) => {
                let [a, c] = args.each_ref().map(|arg| arg.emit(m, b));
                m.bin(b, *op, a, c)
            }
            Self::Minimum(f, code, args) => {
                let [a, c] = args.each_ref().map(|arg| arg.emit(m, b));
                m.call(b, V::Func(*f), vec![*code, a, c])
            }
        }
    }
}

fn substitute(m: &mut Module, replacements: &HashMap<V, V>) {
    if replacements.is_empty() {
        return;
    }
    for blk in &mut m.blocks {
        if let Some(super::Term::CondBr(c, t, f)) = blk.term
            && let Some(&v) = replacements.get(&c)
        {
            blk.term = Some(super::Term::CondBr(v, t, f));
        }
        for &i in blk.body.iter().chain(&blk.phis) {
            map_operands(&mut m.insts[i as usize].op, |v| {
                replacements.get(&v).copied().unwrap_or(v)
            });
        }
    }
}

#[derive(PartialEq, Eq, Hash)]
struct Descriptor {
    annotate: u32,
    create: u32,
    code: V,
    annotation_code: V,
    sampler: V,
    nonuniform: V,
    properties: V,
    index: Index,
}

/// Reuse structurally identical handle pairs on disjoint paths. At the new
/// point every path must encounter the same pair, so an untaken path never
/// starts accessing a descriptor it did not name. The index must also be
/// uniform before the split and all its leaves available there.
pub(super) fn descriptors(m: &mut Module) -> bool {
    if m.blocks.is_empty() {
        return false;
    }
    let control = Control::new(m);
    let tree = &control.tree;
    let mut groups = HashMap::<Descriptor, Vec<(usize, u32)>>::new();
    let mut invariant = control.uniform_phis(m);
    let mut blocked = vec![false; m.blocks.len()];
    for &b in &tree.order {
        for &i in &m.blocks[b].body {
            // Stores don't change bound descriptors. A discard can
            // change whether the indexing instruction ever executes.
            blocked[b] |= matches!(
                &m.insts[i as usize].op,
                Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.discard"
            );
            if blocked[b] {
                continue;
            }
            let Op::Call(annotate, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
                continue;
            }
            let [annotation_code, V::Inst(h), properties] = args[..] else {
                continue;
            };
            if control.owner[h as usize] != b {
                continue;
            }
            let Op::Call(create, args) = &m.insts[h as usize].op else {
                continue;
            };
            let [code, index, sampler, nonuniform] = args[..] else {
                continue;
            };
            if m.funcs[*create as usize].name != "dx.op.createHandleFromHeap"
                || m.int_k(nonuniform) != Some((1, 0))
                || !uniform(m, index, &mut invariant, 48)
            {
                continue;
            }
            let key = Descriptor {
                annotate: *annotate,
                create: *create,
                code,
                annotation_code,
                sampler,
                nonuniform,
                properties,
                index: Index::parse(m, index, 8),
            };
            groups.entry(key).or_default().push((b, i));
        }
    }

    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(_, occurrences)| occurrences[0].1);
    if groups.is_empty() {
        return false;
    }
    let dominates = |a, b| control.dominates(a, b);
    let mut replacements = HashMap::new();
    let mut shared_index = false;
    let mut preheaders = vec![Vec::new(); m.blocks.len()];
    for lp in &control.loops {
        if !matches!(m.blocks[lp.entry].term, Some(super::Term::Br(b)) if b == lp.header) {
            continue;
        }
        let mut b = lp.header;
        while lp.body.contains(&b) {
            preheaders[b].push(lp.entry);
            if blocked[b] {
                break;
            }
            // A conditional body may run zero times. Stay in the prefix
            // every iteration enters before any branch or side effect.
            let Some(super::Term::Br(next)) = m.blocks[b].term else {
                break;
            };
            if next == b || next == lp.header || !control.dominates(b, next) {
                break;
            }
            b = next;
        }
    }
    for (key, group) in groups {
        let available = |b| {
            key.index.available(&|v| control.available(v, b))
                && [
                    key.code,
                    key.annotation_code,
                    key.sampler,
                    key.nonuniform,
                    key.properties,
                ]
                .into_iter()
                .all(|v| control.available(v, b))
        };
        let emit_pair = |m: &mut Module, b| {
            let index = key.index.emit(m, b);
            let handle = m.call(
                b,
                V::Func(key.create),
                vec![key.code, index, key.sampler, key.nonuniform],
            );
            m.call(
                b,
                V::Func(key.annotate),
                vec![key.annotation_code, handle, key.properties],
            )
        };
        let mut hoisted = HashMap::new();
        for &(block, instruction) in &group {
            if let Some(preheader) = preheaders[block].iter().copied().find(|&b| available(b)) {
                let value = *hoisted
                    .entry(preheader)
                    .or_insert_with(|| emit_pair(m, preheader));
                replacements.insert(V::Inst(instruction), value);
            }
        }
        if group.len() < 2 {
            continue;
        }
        let mut anticipated = vec![false; m.blocks.len()];
        let mut queue = VecDeque::new();
        let mut in_group = vec![false; m.blocks.len()];
        for &(b, _) in &group {
            anticipated[b] = true;
            in_group[b] = true;
            queue.push_back(b);
        }
        // Least fixed point. A loop with an exit or cycle avoiding the
        // descriptor does not become anticipated from that cycle alone.
        while let Some(b) = queue.pop_front() {
            for &p in &tree.preds[b] {
                if !anticipated[p]
                    && !blocked[p]
                    && super::successors(m.blocks[p].term)
                        .iter()
                        .all(|&s| anticipated[s])
                {
                    anticipated[p] = true;
                    queue.push_back(p);
                }
            }
        }
        for &b in &tree.order {
            if !anticipated[b] || in_group[b] || !available(b) {
                continue;
            }
            let covered: Vec<_> = group
                .iter()
                .filter(|&&(s, i)| dominates(b, s) && !replacements.contains_key(&V::Inst(i)))
                .collect();
            if covered.len() < 2 {
                continue;
            }
            let annotated = emit_pair(m, b);
            for &&(_, i) in &covered {
                replacements.insert(V::Inst(i), annotated);
            }
        }
        // These paths may skip the descriptor itself. Share only the
        // bounded index math of frequently repeated pairs. The actual
        // heap access stays in its original block.
        if matches!(key.index, Index::Value(_)) {
            continue;
        }
        let remaining: Vec<_> = group
            .iter()
            .copied()
            .filter(|&(_, i)| !replacements.contains_key(&V::Inst(i)))
            .collect();
        if remaining.len() < 3 {
            continue;
        }
        let Some(&common) = tree.order.iter().rev().find(|&&b| {
            !in_group[b] && available(b) && remaining.iter().all(|&(s, _)| dominates(b, s))
        }) else {
            continue;
        };
        let index = key.index.emit(m, common);
        for (_, i) in remaining {
            let Op::Call(_, args) = &m.insts[i as usize].op else {
                unreachable!()
            };
            let V::Inst(h) = args[1] else { unreachable!() };
            let Op::Call(_, args) = &mut m.insts[h as usize].op else {
                unreachable!()
            };
            args[1] = index;
        }
        shared_index = true;
    }
    substitute(m, &replacements);
    shared_index || !replacements.is_empty()
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum RawBase {
    Const,
    Value(V),
}

struct RawLoadCand {
    inst: u32,
    pos: usize,
    delta: u64,
    width: u64,
    offset: V,
}

fn add_const_parts(m: &Module, v: V) -> Option<(V, u64)> {
    let V::Inst(i) = v else { return None };
    let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op else {
        return None;
    };
    if let Some((32, k)) = m.int_k(b) {
        Some((a, k))
    } else if let Some((32, k)) = m.int_k(a) {
        Some((b, k))
    } else {
        None
    }
}

fn is_biased_raw_base(m: &Module, v: V) -> bool {
    let V::Inst(i) = v else { return false };
    let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op else {
        return false;
    };
    let ok = |aligned: V, bias: V| {
        m.even_low_bits(aligned, 8) >= 4
            && m.u32_max_bound(bias, 8).is_some_and(|max_b| max_b <= 12)
    };
    ok(a, b) || ok(b, a)
}

fn is_bounded_4b_raw_base(m: &Module, v: V) -> bool {
    m.even_low_bits(v, 8) >= 2 && m.u32_max_bound(v, 8).is_some_and(|b| b <= CONSTANTS_REACH as u32)
}

fn decompose_raw_offset(m: &Module, mut offset: V) -> Option<(RawBase, u64)> {
    for _ in 0..8 {
        if let Some((inner, 0)) = add_const_parts(m, offset) {
            offset = inner;
        } else {
            break;
        }
    }
    if let Some((32, k)) = m.int_k(offset) {
        return Some((RawBase::Const, k));
    }
    if m.even_low_bits(offset, 8) >= 4 || is_bounded_4b_raw_base(m, offset) {
        return Some((RawBase::Value(offset), 0));
    }
    let mut cur = offset;
    let mut delta = 0u64;
    for _ in 0..8 {
        let Some((inner, k)) = add_const_parts(m, cur) else {
            break;
        };
        delta = delta.checked_add(k)?;
        if m.even_low_bits(inner, 8) >= 4 || is_bounded_4b_raw_base(m, inner) {
            return Some((RawBase::Value(inner), delta));
        }
        if is_biased_raw_base(m, inner) && add_const_parts(m, inner).is_none() {
            return Some((RawBase::Value(inner), delta));
        }
        cur = inner;
    }
    if is_biased_raw_base(m, offset) {
        return Some((RawBase::Value(offset), 0));
    }
    None
}

/// Unwraps `Lower::shifted`'s wrap-guarded view shift:
/// `select(icmp ult(add(x, shift), shift), x, add(x, shift))`
/// when `shift` is provably `<= CONSTANTS_REACH` (`0x7fff_0000`, i.e., `listed_shift`
/// or `SLOT_SHIFTS`). Combined with a `0x7fff_ffc0` `UMin` clamp and a 16-byte-aligned
/// base `B`, every dword `B + 16*k + r` (`r in {0, 4, 8, 12}`) in the same 16-byte block
/// agrees bit-for-bit on both in-bounds and out-of-bounds outcomes.
fn unwrap_raw_shift(m: &Module, v: V) -> (V, Option<V>) {
    let V::Inst(id) = v else { return (v, None) };
    let Op::Select(c, t, f) = m.insts[id as usize].op else {
        return (v, None);
    };
    let (V::Inst(cid), V::Inst(fid)) = (c, f) else {
        return (v, None);
    };
    let Op::Bin(Bin::Add, a1, a2) = m.insts[fid as usize].op else {
        return (v, None);
    };
    let shift = if a1 == t {
        a2
    } else if a2 == t {
        a1
    } else {
        return (v, None);
    };
    let is_wrap_cmp = match m.insts[cid as usize].op {
        Op::Cmp(pred::IULT, x, y) => x == f && (y == shift || y == t),
        Op::Cmp(pred::IUGT, x, y) => y == f && (x == shift || x == t),
        _ => false,
    };
    if is_wrap_cmp && m.u32_max_bound(shift, 8).is_some_and(|b| b <= CONSTANTS_REACH as u32) {
        (t, Some(shift))
    } else {
        (v, None)
    }
}

/// Unwraps `dx.op.binary.i32(40 /* UMin */, inner, limit)` when `limit` is a
/// 64-byte-aligned buffer clamp (`Shader::op`'s `0x7fff_ffc0` MMU-fault guard)
/// below `u32::MAX - 16`. For any 16-byte-aligned base (or biased base staying
/// within its 16-byte block), `UMin(base + delta, limit)` and
/// `UMin(base, limit) + delta` agree both in-bounds (`base < limit`) and
/// out-of-bounds (`base >= limit`, past every host buffer without wrapping).
fn unwrap_raw_umin(m: &Module, v: V) -> (V, Option<(u32, u32)>) {
    let V::Inst(id) = v else { return (v, None) };
    let Op::Call(f, args) = &m.insts[id as usize].op else {
        return (v, None);
    };
    if m.funcs[*f as usize].name != "dx.op.binary.i32" || args.len() != 3 {
        return (v, None);
    }
    if m.int_k(args[0]).map(|k| k.1) != Some(40) {
        return (v, None);
    }
    if let Some((32, limit)) = m.int_k(args[2])
        && limit >= 64
        && limit <= u64::from(u32::MAX - 16)
        && limit % 64 == 0
    {
        return (args[1], Some((*f, limit as u32)));
    }
    if let Some((32, limit)) = m.int_k(args[1])
        && limit >= 64
        && limit <= u64::from(u32::MAX - 16)
        && limit % 64 == 0
    {
        return (args[2], Some((*f, limit as u32)));
    }
    (v, None)
}

type RawLoadKey = (u32, V, RawBase, Option<V>, Option<(u32, u32)>);

fn coalesce_raw_run(
    m: &mut Module,
    body: &[u32],
    key: RawLoadKey,
    cands: &mut [RawLoadCand],
    max_end: u64,
    moved: &mut HashMap<u32, (u32, u32)>,
    inserts: &mut Vec<(usize, u32)>,
) {
    if cands.len() < 2 {
        return;
    }
    cands.sort_by_key(|c| (c.delta, c.pos));
    let mut run_start_idx = 0usize;
    while run_start_idx < cands.len() {
        let run_start = cands[run_start_idx].delta;
        let mut run_end = run_start + cands[run_start_idx].width;
        let mut run_end_idx = run_start_idx + 1;
        while run_end_idx < cands.len() {
            let next = &cands[run_end_idx];
            let next_end = next.delta + next.width;
            let merged_end = run_end.max(next_end);
            if next.delta <= run_end && merged_end - run_start <= 16 && merged_end <= max_end {
                run_end = merged_end;
                run_end_idx += 1;
            } else {
                break;
            }
        }
        let run = &cands[run_start_idx..run_end_idx];
        if run.len() >= 2 {
            let mut target = &run[0];
            for c in &run[1..] {
                if c.pos < target.pos {
                    target = c;
                }
            }
            let width_dwords = ((run_end - run_start) / 4) as u8;
            let shift_v = key.3;
            let clamp = key.4;
            let mut can_emit = true;
            let new_offset = match key.2 {
                RawBase::Const => {
                    let off = match clamp {
                        Some((_, limit)) => (run_start as u32).min(limit),
                        None => run_start as u32,
                    };
                    m.i32(off)
                }
                RawBase::Value(base_v) => {
                    let reusable = match run[0].offset {
                        V::Inst(oi) => !body[target.pos..].contains(&oi),
                        _ => true,
                    };
                    if reusable {
                        run[0].offset
                    } else {
                        let base_ok = !matches!(base_v, V::Inst(bi) if body[target.pos..].contains(&bi));
                        let shift_ok =
                            !matches!(shift_v, Some(V::Inst(si)) if body[target.pos..].contains(&si));
                        if !base_ok || !shift_ok {
                            can_emit = false;
                            base_v
                        } else {
                            let ty = m.type_of(base_v);
                            let mut cur_off = if run_start == 0 {
                                base_v
                            } else {
                                let k = m.i32(run_start as u32);
                                let new_id = m.insts.len() as u32;
                                m.insts.push(super::Inst {
                                    ty,
                                    op: Op::Bin(Bin::Add, base_v, k),
                                });
                                inserts.push((target.pos, new_id));
                                V::Inst(new_id)
                            };
                            if let Some(sv) = shift_v {
                                let sum_id = m.insts.len() as u32;
                                m.insts.push(super::Inst {
                                    ty,
                                    op: Op::Bin(Bin::Add, cur_off, sv),
                                });
                                inserts.push((target.pos, sum_id));
                                let i1t = m.int(1);
                                let cmp_id = m.insts.len() as u32;
                                m.insts.push(super::Inst {
                                    ty: i1t,
                                    op: Op::Cmp(pred::IULT, V::Inst(sum_id), sv),
                                });
                                inserts.push((target.pos, cmp_id));
                                let sel_id = m.insts.len() as u32;
                                m.insts.push(super::Inst {
                                    ty,
                                    op: Op::Select(V::Inst(cmp_id), cur_off, V::Inst(sum_id)),
                                });
                                inserts.push((target.pos, sel_id));
                                cur_off = V::Inst(sel_id);
                            }
                            if let Some((umin_f, limit)) = clamp {
                                let op_k = m.i32(40);
                                let lim_k = m.i32(limit);
                                let clamp_id = m.insts.len() as u32;
                                m.insts.push(super::Inst {
                                    ty,
                                    op: Op::Call(umin_f, vec![op_k, cur_off, lim_k]),
                                });
                                inserts.push((target.pos, clamp_id));
                                cur_off = V::Inst(clamp_id);
                            }
                            cur_off
                        }
                    }
                }
            };
            if can_emit {
                let new_mask = m.i8((1u8 << width_dwords) - 1);
                let Op::Call(_, target_args) = &mut m.insts[target.inst as usize].op else {
                    unreachable!()
                };
                target_args[2] = new_offset;
                target_args[4] = new_mask;
                for c in run {
                    let shift = ((c.delta - run_start) / 4) as u32;
                    if c.inst != target.inst || shift != 0 {
                        moved.insert(c.inst, (target.inst, shift));
                    }
                }
            }
        }
        run_start_idx = run_end_idx;
    }
}

fn flush_raw_loads(
    m: &mut Module,
    body: &[u32],
    group_order: &mut Vec<RawLoadKey>,
    groups: &mut HashMap<RawLoadKey, Vec<RawLoadCand>>,
    moved: &mut HashMap<u32, (u32, u32)>,
    inserts: &mut Vec<(usize, u32)>,
) {
    for key in group_order.drain(..) {
        let Some(mut cands) = groups.remove(&key) else {
            continue;
        };
        if cands.len() < 2 {
            continue;
        }
        match key.2 {
            RawBase::Const => {
                if key.3.is_some() {
                    continue;
                }
                coalesce_raw_run(m, body, key, &mut cands, 1u64 << 32, moved, inserts);
            }
            RawBase::Value(base_v) => {
                // Case 1: Unshifted, unclamped bounded base (`base_v <= CONSTANTS_REACH`, e.g.,
                // `listed_shift` after `opt::simplify` stripped `UMin`): `base_v + delta` cannot
                // wrap 2^32 for any `delta <= u32::MAX - max_bound`, so any contiguous 16-byte
                // run at any offset coalesces freely.
                if key.3.is_none()
                    && key.4.is_none()
                    && let Some(max_b) = m.u32_max_bound(base_v, 8)
                {
                    let max_end = (1u64 << 32) - u64::from(max_b);
                    cands.retain(|c| c.delta + c.width <= max_end);
                    coalesce_raw_run(m, body, key, &mut cands, max_end, moved, inserts);
                    continue;
                }
                // Case 2: 16-byte-aligned base (with or without `Lower::shifted` wrap guard and/or
                // `UMin(..., 0x7fff_ffc0)` clamp): every 16-byte block `16*k + r` (`r in {0,4,8,12}`)
                // has an aligned block start `(base_v + 16*k) % 16 == 0`, so coalescing within
                // each 16-byte block is bit-exact for both in-bounds and out-of-bounds offsets.
                if m.even_low_bits(base_v, 8) >= 4 {
                    cands.retain(|c| (c.delta % 16) + c.width <= 16);
                    cands.sort_by_key(|c| (c.delta / 16, c.delta, c.pos));
                    let mut start = 0usize;
                    while start < cands.len() {
                        let blk = cands[start].delta / 16;
                        let mut end = start + 1;
                        while end < cands.len() && cands[end].delta / 16 == blk {
                            end += 1;
                        }
                        if end - start >= 2 {
                            let blk_end = (blk + 1) * 16;
                            coalesce_raw_run(m, body, key, &mut cands[start..end], blk_end, moved, inserts);
                        }
                        start = end;
                    }
                    continue;
                }
                // Case 3: Biased aligned base (`aligned + bias`, `bias <= 12`, unshifted).
                if key.3.is_some() {
                    continue;
                }
                let max_end = raw_base_bound(m, key.2).min(16);
                cands.retain(|c| c.delta + c.width <= max_end);
                coalesce_raw_run(m, body, key, &mut cands, max_end, moved, inserts);
            }
        }
    }
}

fn raw_base_bound(m: &Module, base: RawBase) -> u64 {
    match base {
        RawBase::Const => 1u64 << 32,
        RawBase::Value(v) => {
            let bound_headroom = m
                .u32_max_bound(v, 8)
                .map_or(0, |b| (1u64 << 32) - u64::from(b));
            let align = m.even_low_bits(v, 8);
            if align >= 4 {
                return (1u64 << align.min(31)).max(bound_headroom);
            }
            if let V::Inst(i) = v
                && let Op::Bin(Bin::Add, a, b) = m.insts[i as usize].op
            {
                let headroom = |aligned: V, bias: V| {
                    let al = m.even_low_bits(aligned, 8);
                    if al >= 4
                        && let Some(max_b) = m.u32_max_bound(bias, 8)
                        && max_b <= 12
                    {
                        (1u64 << al.min(31)).saturating_sub(u64::from(max_b))
                    } else {
                        0
                    }
                };
                return headroom(a, b).max(headroom(b, a)).max(bound_headroom);
            }
            bound_headroom
        }
    }
}

fn raw_load_components(m: &Module) -> Vec<Option<u32>> {
    let mut components = vec![Some(0u32); m.insts.len()];
    for block in &m.blocks {
        for &i in block.phis.iter().chain(&block.body) {
            match &m.insts[i as usize].op {
                Op::Extract(V::Inst(load), component) if *component < 4 => {
                    if let Some(mask) = &mut components[*load as usize] {
                        *mask |= 1 << component;
                    }
                }
                op => super::for_each_operand(op, |v| {
                    if let V::Inst(i) = v {
                        components[i as usize] = None;
                    }
                }),
            }
        }
    }
    components
}

fn splice_inserts(body: Vec<u32>, mut inserts: Vec<(usize, u32)>) -> Vec<u32> {
    if inserts.is_empty() {
        return body;
    }
    inserts.sort_by_key(|&(pos, id)| (pos, id));
    let mut new_body = Vec::with_capacity(body.len() + inserts.len());
    let mut next_ins = 0;
    for (pos, &inst_id) in body.iter().enumerate() {
        while next_ins < inserts.len() && inserts[next_ins].0 == pos {
            new_body.push(inserts[next_ins].1);
            next_ins += 1;
        }
        new_body.push(inst_id);
    }
    new_body
}

/// Narrow `dx.op.rawBufferLoad.f32` masks to cover only extracted lanes:
/// trailing dead lanes shrink unconditionally for all SRV/UAV raw and structured
/// views; leading dead lanes advance the byte/element offset and remap extracts
/// only when non-wrapping is proven.
fn narrow_raw_loads(m: &mut Module) {
    let components = raw_load_components(m);
    let mut shift_extract = HashMap::<u32, u32>::new();
    for b in 0..m.blocks.len() {
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*f as usize].name != "dx.op.rawBufferLoad.f32" {
                continue;
            }
            let [_, _, offset, element, mask, alignment] = args[..] else {
                continue;
            };
            let Some((8, old_mask)) = m.int_k(mask) else {
                continue;
            };
            if !matches!(old_mask, 1 | 3 | 7 | 15) {
                continue;
            }
            let Some(used) = components[i as usize] else {
                continue;
            };
            if used == 0 || (u64::from(used) & !old_mask) != 0 {
                continue;
            }
            let lo = used.trailing_zeros();
            let hi = 31 - used.leading_zeros();
            if lo > 0 {
                let shift_bytes = lo * 4;
                let new_count = hi - lo + 1;
                let new_mask = (1u8 << new_count) - 1;
                let is_raw = matches!(
                    element,
                    V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef)
                );
                if is_raw {
                    if m.int_k(alignment) == Some((32, 4))
                        && let Some((base, delta)) = decompose_raw_offset(m, offset)
                    {
                        let new_width = u64::from(new_count) * 4;
                        let bound = raw_base_bound(m, base);
                        if delta.saturating_add(u64::from(shift_bytes) + new_width) <= bound {
                            let new_offset = match base {
                                RawBase::Const => m.i32((delta + u64::from(shift_bytes)) as u32),
                                RawBase::Value(_) => {
                                    let ty = m.type_of(offset);
                                    let op = if let Some((inner, k)) = add_const_parts(m, offset)
                                        && let Ok(k32) = u32::try_from(k)
                                        && let Some(sum) = k32.checked_add(shift_bytes)
                                    {
                                        let k_val = m.i32(sum);
                                        Op::Bin(Bin::Add, inner, k_val)
                                    } else {
                                        let k_val = m.i32(shift_bytes);
                                        Op::Bin(Bin::Add, offset, k_val)
                                    };
                                    let new_id = m.insts.len() as u32;
                                    m.insts.push(super::Inst { ty, op });
                                    inserts.push((pos, new_id));
                                    V::Inst(new_id)
                                }
                            };
                            let new_mask_v = m.i8(new_mask);
                            let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                                unreachable!()
                            };
                            args[2] = new_offset;
                            args[4] = new_mask_v;
                            shift_extract.insert(i, lo);
                            continue;
                        }
                    }
                } else if let Some((32, e)) = m.int_k(element)
                    && let Ok(e32) = u32::try_from(e)
                    && let Some(new_e) = e32.checked_add(shift_bytes)
                {
                    let new_align = m.int_k(alignment).and_then(|(bits, al)| {
                        (bits == 32 && al > 4 && !u64::from(shift_bytes).is_multiple_of(al)).then_some(4u32)
                    });
                    let new_elem_v = m.i32(new_e);
                    let new_mask_v = m.i8(new_mask);
                    let new_align_v = new_align.map(|a| m.i32(a));
                    let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                        unreachable!()
                    };
                    args[3] = new_elem_v;
                    args[4] = new_mask_v;
                    if let Some(a) = new_align_v {
                        args[5] = a;
                    }
                    shift_extract.insert(i, lo);
                    continue;
                }
            }
            let trailing_mask = (1u8 << (hi + 1)) - 1;
            if u64::from(trailing_mask) < old_mask {
                let new_mask_v = m.i8(trailing_mask);
                let Op::Call(_, args) = &mut m.insts[i as usize].op else {
                    unreachable!()
                };
                args[4] = new_mask_v;
            }
        }
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    if !shift_extract.is_empty() {
        for blk in &m.blocks {
            for &i in &blk.body {
                if let Op::Extract(V::Inst(load), component) = &mut m.insts[i as usize].op
                    && let Some(&shift) = shift_extract.get(load)
                {
                    *component -= shift;
                }
            }
        }
    }
}

/// Join adjacent constant-offset or aligned-base raw SRV reads of the same
/// view within one block and between writes/barriers, sorting contiguous runs
/// into `mask = 3/7/15` loads. A raw view bounds each dword individually.
/// Residency/status and structured reads have different rules.
pub(super) fn raw_loads(m: &mut Module) {
    narrow_raw_loads(m);
    let effects = m.effects();
    let components = raw_load_components(m);
    let mut moved = HashMap::new();
    for b in 0..m.blocks.len() {
        let mut group_order = Vec::new();
        let mut groups = HashMap::<RawLoadKey, Vec<RawLoadCand>>::new();
        let mut inserts = Vec::new();
        let body = std::mem::take(&mut m.blocks[b].body);
        for (pos, &i) in body.iter().enumerate() {
            if m.class(&effects, i) == Effect::Writes {
                let output_only = matches!(
                    m.insts[i as usize].op,
                    Op::Call(f, _) if write_kind(&m.funcs[f as usize]) == WriteKind::OutputOnly
                );
                if !output_only {
                    flush_raw_loads(m, &body, &mut group_order, &mut groups, &mut moved, &mut inserts);
                    continue;
                }
            }
            let Op::Call(f, args) = &m.insts[i as usize].op else {
                continue;
            };
            if m.funcs[*f as usize].name != "dx.op.rawBufferLoad.f32" {
                continue;
            }
            let [_, handle, offset, V::Const(element), mask, alignment] = args[..] else {
                continue;
            };
            let (Some((8, mask)), Some((32, 4))) = (m.int_k(mask), m.int_k(alignment)) else {
                continue;
            };
            if !is_srv(m, handle)
                || !matches!(m.consts[element as usize].1, Const::Undef)
                || !matches!(mask, 1 | 3 | 7 | 15)
                || !components[i as usize]
                    .is_some_and(|used| used != 0 && u64::from(used) & !mask == 0)
            {
                continue;
            }
            let (inner_offset, clamp) = unwrap_raw_umin(m, offset);
            let (base_off, shift_v) = if clamp.is_some() {
                unwrap_raw_shift(m, inner_offset)
            } else {
                (inner_offset, None)
            };
            let Some((base, delta)) = decompose_raw_offset(m, base_off) else {
                continue;
            };
            if !delta.is_multiple_of(4) {
                continue;
            }
            let width = u64::from(mask.count_ones()) * 4;
            let key = (*f, handle, base, shift_v, clamp);
            let list = groups.entry(key).or_insert_with(|| {
                group_order.push(key);
                Vec::new()
            });
            list.push(RawLoadCand { inst: i, pos, delta, width, offset });
        }
        flush_raw_loads(m, &body, &mut group_order, &mut groups, &mut moved, &mut inserts);
        m.blocks[b].body = splice_inserts(body, inserts);
    }
    for blk in &m.blocks {
        for &i in &blk.body {
            if let Op::Extract(V::Inst(load), component) = &mut m.insts[i as usize].op
                && let Some(&(base, shift)) = moved.get(load)
            {
                *load = base;
                *component += shift;
            }
        }
    }
}

fn is_srv(m: &Module, handle: V) -> bool {
    let V::Inst(id) = handle else { return false };
    let Op::Call(f, args) = &m.insts[id as usize].op else {
        return false;
    };
    if m.funcs[*f as usize].name != "dx.op.annotateHandle" {
        return false;
    }
    let [_, _, V::Const(props)] = args[..] else {
        return false;
    };
    let Const::Aggregate(parts) = &m.consts[props as usize].1 else {
        return false;
    };
    parts
        .first()
        .is_some_and(|&kind| matches!(m.int_k(V::Const(kind)), Some((32, 10..=12))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Term};

    fn function(m: &mut Module, name: &str, args: Vec<super::super::Ty>, opaque: bool) -> V {
        let t = m.int(32);
        let signature = m.func_ty(t, args);
        m.ptr(signature);
        m.function(
            name,
            signature,
            if opaque { None } else { Some(Attr::ReadNone) },
            false,
        )
    }

    #[test]
    fn descriptor_pair_moves_only_to_a_point_that_must_use_it() {
        for skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let group = function(&mut m, "dx.op.groupId.i32", vec![i32t; 2], false);
            let create = function(
                &mut m,
                "dx.op.createHandleFromHeap",
                vec![i32t, i32t, i1t, i1t],
                false,
            );
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let left = m.new_block();
            let right = m.new_block();
            let right_use = m.new_block();
            let end = m.new_block();
            let k = m.i32(0);
            let offset = m.i32(32);
            let yes = m.bool(false);
            let condition = m.undef(i1t);
            let base = m.call(entry, group, vec![k, k]);
            m.terminate(entry, Term::CondBr(condition, left, right));
            for b in [left, right_use] {
                let index = m.bin(b, Bin::Add, base, offset);
                let h = m.call(b, create, vec![k, index, yes, yes]);
                let h = m.call(b, annotate, vec![k, h, k]);
                m.call(b, sink, vec![h]);
                m.terminate(b, Term::Br(end));
            }
            let next = if skip {
                Term::CondBr(condition, right_use, end)
            } else {
                Term::Br(right_use)
            };
            m.terminate(right, next);
            m.terminate(end, Term::Ret);
            assert_eq!(descriptors(&mut m), !skip);
            assert_eq!(m.blocks[entry].body.len(), if skip { 1 } else { 4 });
        }
    }

    #[test]
    fn loop_handle_moves_to_entry_only_if_the_first_iteration_uses_it() {
        for may_skip in [false, true] {
            let mut m = Module::default();
            let i32t = m.int(32);
            let i1t = m.int(1);
            let create = function(
                &mut m,
                "dx.op.createHandleFromHeap",
                vec![i32t, i32t, i1t, i1t],
                false,
            );
            let annotate = function(&mut m, "dx.op.annotateHandle", vec![i32t; 3], false);
            let sink = function(&mut m, "sink", vec![i32t], true);
            let entry = m.new_block();
            let head = m.new_block();
            let body = m.new_block();
            let exit = m.new_block();
            let code = m.i32(0);
            let slot = m.i32(15);
            let flag = m.bool(false);
            let condition = m.undef(i1t);
            m.terminate(entry, Term::Br(head));
            m.terminate(
                head,
                if may_skip {
                    Term::CondBr(condition, body, exit)
                } else {
                    Term::Br(body)
                },
            );
            let handle = m.call(body, create, vec![code, slot, flag, flag]);
            let annotated = m.call(body, annotate, vec![code, handle, code]);
            m.call(body, sink, vec![annotated]);
            m.terminate(body, Term::CondBr(condition, head, exit));
            m.terminate(exit, Term::Ret);
            assert_eq!(descriptors(&mut m), !may_skip);
            assert_eq!(m.blocks[entry].body.len(), if may_skip { 0 } else { 2 });
        }
    }

    #[test]
    fn raw_components_coalesce_up_to_but_not_across_a_write() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let ret = m.named_struct("test.load", vec![f32t; 4]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let fence = function(&mut m, "fence", vec![], true);
        let sink = function(&mut m, "sink", vec![f32t; 3], true);
        let b = m.new_block();
        let k = m.i32(0);
        let u = m.undef(i32t);
        let mask = m.i8(1);
        let align = m.i32(4);
        let second = m.i32(4);
        let third = m.i32(8);
        let property_type = m.named_struct("test.properties", vec![i32t; 2]);
        let kind = m.i32(11);
        let props = m.aggregate(property_type, &[kind, k]);
        let annotate = function(
            &mut m,
            "dx.op.annotateHandle",
            vec![i32t, i32t, property_type],
            false,
        );
        let opcode = m.i32(216);
        let handle = m.call(b, annotate, vec![opcode, k, props]);
        let a = m.call(b, raw, vec![k, handle, k, u, mask, align]);
        let x = m.extract(b, a, 0);
        let c = m.call(b, raw, vec![k, handle, second, u, mask, align]);
        let y = m.extract(b, c, 0);
        m.call(b, fence, vec![]);
        let d = m.call(b, raw, vec![k, handle, third, u, mask, align]);
        let z = m.extract(b, d, 0);
        m.call(b, sink, vec![x, y, z]);
        m.terminate(b, Term::Ret);
        raw_loads(&mut m);
        let V::Inst(y) = y else { panic!() };
        let V::Inst(z) = z else { panic!() };
        assert!(matches!(m.insts[y as usize].op, Op::Extract(base, 1) if base == a));
        assert!(matches!(m.insts[z as usize].op, Op::Extract(base, 0) if base == d));
    }

    #[test]
    fn raw_loads_sort_and_coalesce_aligned_and_biased_dynamic_offsets() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ret = m.named_struct("test.load", vec![f32t; 4]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let input = function(&mut m, "input", vec![], false);
        let fence = function(&mut m, "fence", vec![], true);
        let sink = function(&mut m, "sink", vec![f32t; 4], true);
        let b = m.new_block();
        let (k0, k4, k8, k12, k28, k216) = (
            m.i32(0), m.i32(4), m.i32(8), m.i32(12), m.i32(28), m.i32(216),
        );
        let u = m.undef(i32t);
        let mask1 = m.i8(1);
        let align = m.i32(4);
        let property_type = m.named_struct("test.properties", vec![i32t; 2]);
        let kind = m.i32(11);
        let props = m.aggregate(property_type, &[kind, k0]);
        let annotate = function(
            &mut m,
            "dx.op.annotateHandle",
            vec![i32t, i32t, property_type],
            false,
        );
        let handle = m.call(b, annotate, vec![k216, k0, props]);

        // 1. Out-of-order 16-byte aligned base loads (delta 8, 0, 12, 4 via Add(4, aligned) defined late).
        let idx = m.call(b, input, vec![]);
        let aligned = m.bin(b, Bin::Shl, idx, k4);
        let off8 = m.bin(b, Bin::Add, aligned, k8);
        let l8 = m.call(b, raw, vec![k0, handle, off8, u, mask1, align]);
        let e8 = m.extract(b, l8, 0);
        let l0 = m.call(b, raw, vec![k0, handle, aligned, u, mask1, align]);
        let e0 = m.extract(b, l0, 0);
        let off12 = m.bin(b, Bin::Add, aligned, k12);
        let l12 = m.call(b, raw, vec![k0, handle, off12, u, mask1, align]);
        let e12 = m.extract(b, l12, 0);
        let off4 = m.bin(b, Bin::Add, k4, aligned);
        let l4 = m.call(b, raw, vec![k0, handle, off4, u, mask1, align]);
        let e4 = m.extract(b, l4, 0);
        m.call(b, sink, vec![e0, e4, e8, e12]);

        // 2. Biased base = Add(aligned32, bias) with dynamic bias <= 12 (headroom = 32 - 12 = 20 >= 16):
        //    delta 4 + delta 0 + delta 8 coalesce, while 16-byte aligned + bias <= 12 (headroom = 4)
        //    must NOT coalesce (+4/+8 may wrap 32-bit).
        let k5 = m.i32(5);
        let aligned32 = m.bin(b, Bin::Shl, idx, k5);
        let raw_bias = m.call(b, input, vec![]);
        let bias = m.bin(b, Bin::And, raw_bias, k12);
        let biased = m.bin(b, Bin::Add, aligned32, bias);
        let b_off8 = m.bin(b, Bin::Add, biased, k8);
        let bl8 = m.call(b, raw, vec![k0, handle, b_off8, u, mask1, align]);
        let be8 = m.extract(b, bl8, 0);
        let bl0 = m.call(b, raw, vec![k0, handle, biased, u, mask1, align]);
        let be0 = m.extract(b, bl0, 0);
        let b_off4 = m.bin(b, Bin::Add, k4, biased);
        let bl4 = m.call(b, raw, vec![k0, handle, b_off4, u, mask1, align]);
        let be4 = m.extract(b, bl4, 0);
        m.call(b, sink, vec![be0, be4, be8, be0]);

        let wrap_biased = m.bin(b, Bin::Add, aligned, bias);
        let wb_off4 = m.bin(b, Bin::Add, wrap_biased, k4);
        let wbl0 = m.call(b, raw, vec![k0, handle, wrap_biased, u, mask1, align]);
        let wbe0 = m.extract(b, wbl0, 0);
        let wbl4 = m.call(b, raw, vec![k0, handle, wb_off4, u, mask1, align]);
        let wbe4 = m.extract(b, wbl4, 0);
        m.call(b, sink, vec![wbe0, wbe4, wbe0, wbe4]);

        // 3. Unaligned base or bias > 12 must NOT coalesce.
        let unaligned_off = m.bin(b, Bin::Add, idx, k4);
        let ul0 = m.call(b, raw, vec![k0, handle, idx, u, mask1, align]);
        let ue0 = m.extract(b, ul0, 0);
        let ul4 = m.call(b, raw, vec![k0, handle, unaligned_off, u, mask1, align]);
        let ue4 = m.extract(b, ul4, 0);
        let wide_bias = m.bin(b, Bin::And, raw_bias, k28);
        let over_biased = m.bin(b, Bin::Add, aligned, wide_bias);
        let ob4 = m.bin(b, Bin::Add, over_biased, k4);
        let ol0 = m.call(b, raw, vec![k0, handle, over_biased, u, mask1, align]);
        let oe0 = m.extract(b, ol0, 0);
        let ol4 = m.call(b, raw, vec![k0, handle, ob4, u, mask1, align]);
        let oe4 = m.extract(b, ol4, 0);
        m.call(b, sink, vec![ue0, ue4, oe0, oe4]);

        // 4. Across a fence/write, late-defined delta 4 after delta 8 materializes Add(aligned, 4) before target.
        m.call(b, fence, vec![]);
        let f_off8 = m.bin(b, Bin::Add, aligned, k8);
        let fl8 = m.call(b, raw, vec![k0, handle, f_off8, u, mask1, align]);
        let fe8 = m.extract(b, fl8, 0);
        let f_off4 = m.bin(b, Bin::Add, aligned, k4);
        let fl4 = m.call(b, raw, vec![k0, handle, f_off4, u, mask1, align]);
        let fe4 = m.extract(b, fl4, 0);
        m.call(b, sink, vec![fe4, fe8, fe4, fe8]);
        m.terminate(b, Term::Ret);

        raw_loads(&mut m);

        let V::Inst(l8_i) = l8 else { panic!() };
        let V::Inst(bl8_i) = bl8 else { panic!() };
        let V::Inst(wbl4_i) = wbl4 else { panic!() };
        let V::Inst(ul4_i) = ul4 else { panic!() };
        let V::Inst(ol4_i) = ol4 else { panic!() };
        let V::Inst(fl8_i) = fl8 else { panic!() };
        assert!(matches!(
            &m.insts[l8_i as usize].op,
            Op::Call(_, args) if args[2] == aligned && m.int_k(args[4]) == Some((8, 15))
        ));
        assert!(matches!(
            &m.insts[bl8_i as usize].op,
            Op::Call(_, args) if args[2] == biased && m.int_k(args[4]) == Some((8, 7))
        ));
        assert!(matches!(
            &m.insts[fl8_i as usize].op,
            Op::Call(_, args) if m.int_k(args[4]) == Some((8, 3)) && args[2] != f_off4
        ));
        for (ext, expect_base, expect_comp) in [
            (e0, l8_i, 0),
            (e4, l8_i, 1),
            (e8, l8_i, 2),
            (e12, l8_i, 3),
            (be0, bl8_i, 0),
            (be4, bl8_i, 1),
            (be8, bl8_i, 2),
            (wbe4, wbl4_i, 0),
            (ue4, ul4_i, 0),
            (oe4, ol4_i, 0),
            (fe4, fl8_i, 0),
            (fe8, fl8_i, 1),
        ] {
            let V::Inst(ei) = ext else { panic!() };
            assert!(
                matches!(m.insts[ei as usize].op, Op::Extract(V::Inst(base), comp) if base == expect_base && comp == expect_comp),
                "unexpected extract for {ext:?}: {:?}",
                m.insts[ei as usize].op
            );
        }
        m.write();
    }

    #[test]
    fn raw_and_structured_loads_narrow_dead_lanes_and_refuse_wraps() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let i8t = m.int(8);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ret = m.named_struct("test.load", vec![f32t, f32t, f32t, f32t, i32t]);
        let sig = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(sig);
        let raw = m.function("dx.op.rawBufferLoad.f32", sig, Some(Attr::ReadOnly), false);
        let input = function(&mut m, "input", vec![], false);
        let sink_f = function(&mut m, "sink_f", vec![f32t, f32t], true);
        let sink_i = function(&mut m, "sink_i", vec![f32t, i32t], true);
        let prop_ty = m.named_struct("test.properties", vec![i32t; 2]);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, prop_ty]);
        m.ptr(ann_ty);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);

        let b = m.new_block();
        let (k0, k4, k8, k12, k16, k24, k216) = (
            m.i32(0), m.i32(4), m.i32(8), m.i32(12), m.i32(16), m.i32(24), m.i32(216),
        );
        let k_wrap = m.i32(u32::MAX - 7); // 0xFFFF_FFF8
        let (mask15, align, u) = (m.i8(15), m.i32(4), m.undef(i32t));

        let k_srv = m.i32(11);
        let k_uav = m.i32(11 | 0x1000);
        let k_struct = m.i32(12 | 0x1000);
        let p_srv = m.aggregate(prop_ty, &[k_srv, k0]);
        let p_uav = m.aggregate(prop_ty, &[k_uav, k0]);
        let p_struct = m.aggregate(prop_ty, &[k_struct, k16]);
        let h_srv = m.call(b, annotate, vec![k216, k0, p_srv]);
        let h_uav = m.call(b, annotate, vec![k216, k0, p_uav]);
        let h_struct = m.call(b, annotate, vec![k216, k0, p_struct]);

        let idx = m.call(b, input, vec![]);
        let aligned = m.bin(b, Bin::Shl, idx, k4);
        let raw_bias = m.call(b, input, vec![]);
        let bias12 = m.bin(b, Bin::And, raw_bias, k12);
        let biased = m.bin(b, Bin::Add, aligned, bias12);

        // 1. Trailing dead lanes (15 -> 3) unconditionally on raw UAV with unaligned offset.
        let l_trail = m.call(b, raw, vec![k0, h_uav, idx, u, mask15, align]);
        let t0 = m.extract(b, l_trail, 0);
        let t1 = m.extract(b, l_trail, 1);
        m.call(b, sink_f, vec![t0, t1]);

        // 2. Leading dead lanes (used = 0b1100 -> mask 3) on constant non-wrapping raw SRV.
        let l_const = m.call(b, raw, vec![k0, h_srv, k16, u, mask15, align]);
        let c2 = m.extract(b, l_const, 2);
        let c3 = m.extract(b, l_const, 3);
        m.call(b, sink_f, vec![c2, c3]);

        // 3. Leading dead lanes (used = 0b1100 -> mask 3) on 16-byte aligned dynamic raw UAV.
        let l_dyn = m.call(b, raw, vec![k0, h_uav, aligned, u, mask15, align]);
        let d2 = m.extract(b, l_dyn, 2);
        let d3 = m.extract(b, l_dyn, 3);
        m.call(b, sink_f, vec![d2, d3]);

        // 4. Leading dead lanes (used = 0b1100 -> mask 3) on structured view (elemOffset 16 -> 24).
        let l_st = m.call(b, raw, vec![k0, h_struct, idx, k16, mask15, align]);
        let s2 = m.extract(b, l_st, 2);
        let s3 = m.extract(b, l_st, 3);
        m.call(b, sink_f, vec![s2, s3]);

        // 5. Safety refusal on wrapping constant raw offset (0xFFFF_FFF8 + 8 wraps u32).
        let l_wrap = m.call(b, raw, vec![k0, h_srv, k_wrap, u, mask15, align]);
        let w2 = m.extract(b, l_wrap, 2);
        let w3 = m.extract(b, l_wrap, 3);
        m.call(b, sink_f, vec![w2, w3]);

        // 6. Wrapping leading refused, but trailing dead lane still narrows (15 -> 7).
        let l_wrap_trail = m.call(b, raw, vec![k0, h_srv, k_wrap, u, mask15, align]);
        let wt2 = m.extract(b, l_wrap_trail, 2);
        m.call(b, sink_f, vec![wt2, wt2]);

        // 7. Unaligned dynamic offset refuses leading advance (stays mask 15).
        let l_unaligned = m.call(b, raw, vec![k0, h_srv, idx, u, mask15, align]);
        let u2 = m.extract(b, l_unaligned, 2);
        let u3 = m.extract(b, l_unaligned, 3);
        m.call(b, sink_f, vec![u2, u3]);

        // 8. Biased base (aligned + bias <= 12) refuses leading advance (+4 may wrap) -> trailing (15 -> 3).
        let l_biased = m.call(b, raw, vec![k0, h_srv, biased, u, mask15, align]);
        let b1 = m.extract(b, l_biased, 1);
        m.call(b, sink_f, vec![b1, b1]);

        // 9. Status lane 4 present -> untouched (mask stays 15).
        let l_status = m.call(b, raw, vec![k0, h_srv, k8, u, mask15, align]);
        let st0 = m.extract(b, l_status, 0);
        let st4 = m.extract(b, l_status, 4);
        m.call(b, sink_i, vec![st0, st4]);

        m.terminate(b, Term::Ret);
        raw_loads(&mut m);

        fn args_of(m: &Module, v: V) -> &[V] {
            let V::Inst(id) = v else { panic!() };
            let Op::Call(_, args) = &m.insts[id as usize].op else { panic!() };
            args.as_slice()
        }
        fn ext_comp(m: &Module, v: V) -> (V, u32) {
            let V::Inst(id) = v else { panic!() };
            let Op::Extract(base, comp) = m.insts[id as usize].op else { panic!() };
            (base, comp)
        }

        assert_eq!(m.int_k(args_of(&m, l_trail)[4]), Some((8, 3)));
        assert_eq!(args_of(&m, l_const)[2], k24);
        assert_eq!(m.int_k(args_of(&m, l_const)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, c2), (l_const, 0));
        assert_eq!(ext_comp(&m, c3), (l_const, 1));

        let V::Inst(dyn_off_id) = args_of(&m, l_dyn)[2] else { panic!() };
        assert!(matches!(m.insts[dyn_off_id as usize].op, Op::Bin(Bin::Add, base, k) if base == aligned && k == k8));
        assert_eq!(m.int_k(args_of(&m, l_dyn)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, d2), (l_dyn, 0));
        assert_eq!(ext_comp(&m, d3), (l_dyn, 1));

        assert_eq!(args_of(&m, l_st)[3], k24);
        assert_eq!(m.int_k(args_of(&m, l_st)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, s2), (l_st, 0));
        assert_eq!(ext_comp(&m, s3), (l_st, 1));

        assert_eq!(args_of(&m, l_wrap)[2], k_wrap);
        assert_eq!(m.int_k(args_of(&m, l_wrap)[4]), Some((8, 15)));
        assert_eq!(ext_comp(&m, w2), (l_wrap, 2));
        assert_eq!(ext_comp(&m, w3), (l_wrap, 3));

        assert_eq!(args_of(&m, l_wrap_trail)[2], k_wrap);
        assert_eq!(m.int_k(args_of(&m, l_wrap_trail)[4]), Some((8, 7)));
        assert_eq!(ext_comp(&m, wt2), (l_wrap_trail, 2));

        assert_eq!(args_of(&m, l_unaligned)[2], idx);
        assert_eq!(m.int_k(args_of(&m, l_unaligned)[4]), Some((8, 15)));
        assert_eq!(ext_comp(&m, u2), (l_unaligned, 2));

        assert_eq!(args_of(&m, l_biased)[2], biased);
        assert_eq!(m.int_k(args_of(&m, l_biased)[4]), Some((8, 3)));
        assert_eq!(ext_comp(&m, b1), (l_biased, 1));

        assert_eq!(m.int_k(args_of(&m, l_status)[4]), Some((8, 15)));
        m.write();
    }

    #[test]
    fn umin_clamped_raw_loads_coalesce_preserving_clamp() {
        let mut m = Module::default();
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let props_ty = m.named_struct("test.properties", vec![i32t; 2]);
        let ret_ty = m.named_struct("test.load", vec![f32t, f32t, f32t, f32t, i32t]);

        let annotate_ty = m.func_ty(i32t, vec![i32t, i32t, props_ty]);
        m.ptr(annotate_ty);
        let annotate = m.function("dx.op.annotateHandle", annotate_ty, Some(Attr::ReadNone), false);
        let umin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(umin_ty);
        let umin_fn = m.function("dx.op.binary.i32", umin_ty, Some(Attr::ReadNone), false);
        let raw_ty = m.func_ty(ret_ty, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(raw_ty);
        let raw_fn = m.function("dx.op.rawBufferLoad.f32", raw_ty, Some(Attr::ReadOnly), false);
        let input = function(&mut m, "input", vec![], false);
        let sink = function(&mut m, "sink4", vec![f32t, f32t, f32t, f32t], true);

        let b = m.new_block();
        let (k0, k4, k11, k139, k216) = (m.i32(0), m.i32(4), m.i32(11), m.i32(139), m.i32(216));
        let props = m.aggregate(props_ty, &[k11, k0]);
        let h = m.call(b, annotate, vec![k216, k0, props]);
        let tid = m.call(b, input, vec![]);
        let aligned = m.bin(b, Bin::Shl, tid, k4);
        let limit = m.i32(0x7fff_ffc0);
        let umin_op = m.i32(40);
        let iu = m.undef(i32t);
        let m1 = m.i8(1);
        let a4 = m.i32(4);

        let mut loads = Vec::new();
        let mut exts = Vec::new();
        for d in [0u32, 4, 8, 12] {
            let off = if d == 0 {
                aligned
            } else {
                let kd = m.i32(d);
                m.bin(b, Bin::Add, aligned, kd)
            };
            let clamped = m.call(b, umin_fn, vec![umin_op, off, limit]);
            let l = m.call(b, raw_fn, vec![k139, h, clamped, iu, m1, a4]);
            loads.push((l, clamped));
            exts.push(m.extract(b, l, 0));
        }
        m.call(b, sink, exts.clone());
        m.terminate(b, Term::Ret);

        raw_loads(&mut m);

        let V::Inst(l0_id) = loads[0].0 else { panic!() };
        let Op::Call(_, args) = &m.insts[l0_id as usize].op else { panic!() };
        assert_eq!(args[2], loads[0].1, "coalesced load must preserve UMin clamp");
        assert_eq!(m.int_k(args[4]), Some((8, 15)), "4 scalar UMin-clamped loads must coalesce into mask=15");
        for (idx, e) in exts.iter().enumerate() {
            let V::Inst(eid) = *e else { panic!() };
            let Op::Extract(base, comp) = m.insts[eid as usize].op else { panic!() };
            assert_eq!((base, comp), (loads[0].0, idx as u32));
        }
        m.write();
    }
}
