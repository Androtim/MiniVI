//! Loops with statically fixed trip counts ([`constant_trip`]): exempted from
//! the stage's runaway-loop iteration cap (`Lower::loop_cap`) while keeping
//! the cap for data-dependent loops.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, VCC, Value};

/// Maximum iteration count allowed for a statically bounded constant-trip loop.
pub(super) const TRIP_CEILING: u32 = 1 << 16;

/// Definition site of each IR value: `(block, Some(inst))` or `(block, None)` for a phi.
pub(super) type Defs = HashMap<Value, (usize, Option<usize>)>;

/// Collects defining locations for all phis and instruction outputs in `p`.
pub(super) fn defs(p: &Program) -> Defs {
    let mut d = Defs::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            d.insert(phi.value, (b, None));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                d.insert(v, (b, Some(i)));
            }
        }
    }
    d
}

/// Computes the exact iteration count of single-latch loop header `h` when the
/// latch branches (`s_cbranch_scc0/1`) on an SGPR phi counter compared against a
/// constant (`s_cmp(k)_*`) and stepped by a nonzero constant across the back edge.
/// Returns `None` if bounds/starts are dynamic or exceed [`TRIP_CEILING`].
pub(super) fn constant_trip(
    p: &Program,
    defs: &Defs,
    h: usize,
    latch: usize,
    entries: &[usize],
) -> Option<u32> {
    let Exit::Branch { taken, not_taken } = p.blocks[latch].exit else {
        return None;
    };
    let branch = p.blocks[latch].insts.last()?;
    let on_set = match branch.name() {
        "s_cbranch_scc1" => true,
        "s_cbranch_scc0" => false,
        _ => return None,
    };
    let back = |scc: bool| {
        if scc == on_set {
            taken == h
        } else {
            not_taken == h
        }
    };
    if (taken == h) == (not_taken == h) {
        return None;
    }
    let cmp = def_inst(p, defs, branch.read(Reg::Scc)?)?;
    let name = cmp.name();
    let (op, counter, bound) = if let Some(op) = name.strip_prefix("s_cmpk_") {
        let Fields::Sop {
            src,
            imm: Some(imm),
            ..
        } = &cmp.fields
        else {
            return None;
        };
        let bound = if op.ends_with("_i32") {
            i32::from(*imm as i16) as u32
        } else {
            u32::from(*imm)
        };
        (op, scalar(cmp, src.first()?)?, bound)
    } else {
        let op = name.strip_prefix("s_cmp_")?;
        let Fields::Sop { src, .. } = &cmp.fields else {
            return None;
        };
        let (a, b) = (src.first()?, src.get(1)?);
        match (constant(p, defs, cmp, a), constant(p, defs, cmp, b)) {
            (None, Some(k)) => (op, scalar(cmp, a)?, k),
            (Some(k), None) => (swapped(op)?, scalar(cmp, b)?, k),
            _ => return None,
        }
    };
    let signed = op.ends_with("_i32");
    if !signed && !op.ends_with("_u32") {
        return None;
    }
    let test = |x: u32| -> Option<bool> {
        let (sx, sk) = (x as i32, bound as i32);
        Some(match &op[..2] {
            "eq" => x == bound,
            "lg" => x != bound,
            "gt" if signed => sx > sk,
            "ge" if signed => sx >= sk,
            "lt" if signed => sx < sk,
            "le" if signed => sx <= sk,
            "gt" => x > bound,
            "ge" => x >= bound,
            "lt" => x < bound,
            "le" => x <= bound,
            _ => return None,
        })
    };
    let (phi, tested) = offset(p, defs, counter)?;
    let (hb, None) = defs.get(&phi).copied()? else {
        return None;
    };
    if hb != h {
        return None;
    }
    let ph = p.blocks[h].phis.iter().find(|f| f.value == phi)?;
    if !matches!(ph.reg, Reg::S(c) if c < VCC) {
        return None;
    }
    let mut start = None;
    let mut step = None;
    for (&q, &arg) in p.blocks[h].preds.iter().zip(&ph.args) {
        if q == latch {
            let (from, k) = offset(p, defs, arg)?;
            (from == phi && k != 0).then_some(())?;
            step = Some(k);
        } else if entries.contains(&q) {
            let k = value_constant(p, defs, arg)?;
            if start.is_some_and(|s| s != k) {
                return None;
            }
            start = Some(k);
        }
    }
    let (mut x, step) = (start?, step?);
    for n in 1..=TRIP_CEILING {
        if !back(test(x.wrapping_add(tested))?) {
            return Some(n);
        }
        x = x.wrapping_add(step);
    }
    None
}

fn def_inst<'p>(p: &'p Program, defs: &Defs, v: Value) -> Option<&'p Inst> {
    let (b, Some(i)) = defs.get(&v).copied()? else {
        return None;
    };
    p.blocks[b].insts.get(i)
}

fn scalar(inst: &Inst, o: &Operand) -> Option<Value> {
    match *o {
        Operand::Scalar { code, dwords: 1 } if code < VCC => inst.read(Reg::S(code)),
        _ => None,
    }
}

fn swapped(op: &str) -> Option<&'static str> {
    Some(match op {
        "eq_i32" => "eq_i32",
        "eq_u32" => "eq_u32",
        "lg_i32" => "lg_i32",
        "lg_u32" => "lg_u32",
        "gt_i32" => "lt_i32",
        "ge_i32" => "le_i32",
        "lt_i32" => "gt_i32",
        "le_i32" => "ge_i32",
        "gt_u32" => "lt_u32",
        "ge_u32" => "le_u32",
        "lt_u32" => "gt_u32",
        "le_u32" => "ge_u32",
        _ => return None,
    })
}

fn constant(p: &Program, defs: &Defs, inst: &Inst, o: &Operand) -> Option<u32> {
    match *o {
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(k) => Some(k),
        _ => value_constant(p, defs, scalar(inst, o)?),
    }
}

fn value_constant(p: &Program, defs: &Defs, v: Value) -> Option<u32> {
    let inst = def_inst(p, defs, v)?;
    let Fields::Sop { src, imm, .. } = &inst.fields else {
        return None;
    };
    match inst.name() {
        "s_movk_i32" => Some(i32::from((*imm)? as i16) as u32),
        "s_mov_b32" => match *src.first()? {
            Operand::Const(c @ 128..=208) => crate::resource::inline(c),
            Operand::Literal(k) => Some(k),
            _ => None,
        },
        _ => None,
    }
}

fn offset(p: &Program, defs: &Defs, v: Value) -> Option<(Value, u32)> {
    let mut v = v;
    let mut sum = 0u32;
    for _ in 0..=p.blocks.iter().map(|b| b.insts.len()).sum::<usize>() {
        let Some(inst) = def_inst(p, defs, v) else {
            return matches!(defs.get(&v), Some((_, None))).then_some((v, sum));
        };
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            return None;
        };
        let name = inst.name();
        let (from, k) = match name {
            "s_addk_i32" => {
                let Fields::Sop { dst: Some(d), .. } = &inst.fields else {
                    return None;
                };
                (scalar(inst, d)?, i32::from((*imm)? as i16) as u32)
            }
            "s_add_i32" | "s_add_u32" | "s_sub_i32" | "s_sub_u32" => {
                let (a, b) = (src.first()?, src.get(1)?);
                let sub = name.starts_with("s_sub");
                match (constant(p, defs, inst, a), constant(p, defs, inst, b)) {
                    (None, Some(k)) => (scalar(inst, a)?, if sub { k.wrapping_neg() } else { k }),
                    (Some(k), None) if !sub => (scalar(inst, b)?, k),
                    _ => return None,
                }
            }
            _ => return None,
        };
        sum = sum.wrapping_add(k);
        v = from;
    }
    None
}
