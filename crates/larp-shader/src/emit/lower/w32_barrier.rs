//! Wave32 lowering-level LDS synchronization coalescing and hardened `lane_uniform`
//! first-lane read elision. Ported from upstream `larpcity/larp` PR #772 (GPL-3.0-or-later).

use std::collections::{HashMap, HashSet};

use super::{LdsLeft, LdsUse, Meetings, lds_use};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::structure::{Bool, LaneExit, Structured};

/// The LDS meetings of a split program left out (includes Wave32 same-constant full-word
/// `ds_write` and identical returnless commutative atomic run coalescing when `w32_opt` is true).
pub(super) fn lds_left_out(
    p: &Program,
    st: &Structured,
    all: &[bool],
    meet: Option<&[Meetings]>,
    w32_opt: bool,
) -> LdsLeft {
    let n = p.blocks.len().min(st.exits.len()).min(all.len());
    let none = Meetings::default();
    let meet_at = |b: usize| meet.map_or(none, |m| m.get(b).copied().unwrap_or(none));
    let own = |b: usize| meet.is_none() || all[b];
    let consts = if w32_opt {
        constant_word_values(p, st)
    } else {
        HashMap::new()
    };
    let inside: Vec<HashSet<usize>> = (0..n)
        .map(|b| {
            super::super::wave::sections(p, b)
                .iter()
                .flat_map(|(&start, sec)| start + 1..sec.end)
                .collect()
        })
        .collect();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    let walk = |b: usize, mut dirty: bool, mut left: Option<&mut LdsLeft>| -> bool {
        let m = meet_at(b);
        if m.start {
            if !dirty && let Some(l) = left.as_deref_mut() {
                l.start[b] = true;
            }
            dirty = false;
        }
        let mut last_const_write: Option<u32> = None;
        let mut last_comm_atomic: Option<&'static str> = None;
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let lowered = !inside[b].contains(&i);
            match lds_use(inst) {
                LdsUse::Write => {
                    if w32_opt && lowered && own(b) {
                        if let Some(word) = same_const_full_ds_write(b, inst, st.guards[b][i], &consts) {
                            if last_const_write == Some(word) && let Some(l) = left.as_deref_mut() {
                                l.reads.insert((b, i));
                            }
                            last_const_write = Some(word);
                            last_comm_atomic = None;
                        } else if let Some(op) = returnless_comm_lds_atomic(inst) {
                            if last_comm_atomic == Some(op) && let Some(l) = left.as_deref_mut() {
                                l.reads.insert((b, i));
                            }
                            last_comm_atomic = Some(op);
                            last_const_write = None;
                        } else {
                            last_const_write = None;
                            last_comm_atomic = None;
                        }
                    } else {
                        last_const_write = None;
                        last_comm_atomic = None;
                    }
                    dirty = true;
                }
                LdsUse::Read if lowered && own(b) => {
                    if !dirty && let Some(l) = left.as_deref_mut() {
                        l.reads.insert((b, i));
                    }
                    dirty = false;
                    last_const_write = None;
                    last_comm_atomic = None;
                }
                LdsUse::Read => {
                    last_const_write = None;
                    last_comm_atomic = None;
                }
                LdsUse::Barrier if lowered && all[b] => {
                    dirty = false;
                    last_const_write = None;
                    last_comm_atomic = None;
                }
                LdsUse::Barrier => {
                    last_const_write = None;
                    last_comm_atomic = None;
                }
                LdsUse::None => {}
            }
        }
        if m.exit {
            if !dirty && !m.exit_writes && let Some(l) = left.as_deref_mut() {
                l.exit[b] = true;
            }
            dirty = false;
        }
        dirty
    };
    let mut dirty_in = vec![false; n];
    loop {
        let mut changed = false;
        for b in 0..n {
            if !walk(b, dirty_in[b], None) {
                continue;
            }
            for t in succ(b) {
                if t < n && !dirty_in[t] {
                    dirty_in[t] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut left = LdsLeft {
        reads: HashSet::new(),
        start: vec![false; n],
        exit: vec![false; n],
    };
    for b in 0..n {
        walk(b, dirty_in[b], Some(&mut left));
    }
    left
}

/// Scalars tainted by per-lane or per-host-wave values (`waterfall.reads` and `own_bits`),
/// propagated through scalar phis and scalar instructions to a fixpoint.
pub(super) fn tainted_scalars(p: &Program, per_lane: &[Value]) -> HashSet<Value> {
    let scalar =
        |r: Reg| matches!(r, Reg::Scc) || matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1);
    let mut tainted: HashSet<Value> = per_lane.iter().copied().collect();
    let mut changed = !tainted.is_empty();
    while changed {
        changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if scalar(phi.reg) && phi.args.iter().any(|a| tainted.contains(a)) {
                    changed |= tainted.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if inst.reads.iter().any(|r| scalar(r.0) && tainted.contains(&r.1)) {
                    for w in inst.writes.iter().filter(|w| scalar(w.0)) {
                        changed |= tainted.insert(w.1);
                    }
                }
            }
        }
    }
    tainted
}

/// Compile-time constant 32-bit values held in VGPRs/SGPRs (`s_mov_b32`/`v_mov_b32` of inline
/// constants or literals, plus constant copies). Each entry records `(word, req)`:
/// - `req == None`: defined unguarded, so every lane holds `word`.
/// - `req == Some((def_block, def_guard))`: defined under `def_guard` in `def_block`, so every
///   lane executing under the exact same `(def_block, def_guard)` holds `word`.
pub(super) fn constant_word_values(
    p: &Program,
    st: &Structured,
) -> HashMap<Value, (u32, Option<(usize, Bool)>)> {
    let mut vals: HashMap<Value, (u32, Option<(usize, Bool)>)> = HashMap::new();
    let imm = |op: &Operand,
               inst: &Inst,
               def_req: Option<(usize, Bool)>,
               vals: &HashMap<Value, (u32, Option<(usize, Bool)>)>|
     -> Option<(u32, Option<(usize, Bool)>)> {
        match *op {
            Operand::Const(c) => crate::resource::inline(c).map(|k| (k, def_req)),
            Operand::Literal(k) => Some((k, def_req)),
            Operand::Scalar { code, dwords: 1 } if code != NULL => {
                let (k, src_req) = inst.read(Reg::S(code)).and_then(|v| vals.get(&v).copied())?;
                if src_req.is_none() || src_req == def_req {
                    Some((k, def_req))
                } else {
                    None
                }
            }
            Operand::Vector { reg, dwords: 1 } => {
                let (k, src_req) = inst.read(Reg::V(reg)).and_then(|v| vals.get(&v).copied())?;
                if src_req.is_none() || src_req == def_req {
                    Some((k, def_req))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        for (i, inst) in block.insts.iter().enumerate() {
            let def_req = st.guards[b][i].map(|g| (b, g));
            let name = inst.name();
            let entry = match &inst.fields {
                Fields::Sop { src, .. } if name == "s_mov_b32" => {
                    src.first().and_then(|op| imm(op, inst, def_req, &vals))
                }
                Fields::Valu(v)
                    if name == "v_mov_b32"
                        && v.dpp.is_none()
                        && v.sdwa.is_none()
                        && v.abs == 0
                        && v.neg == 0
                        && !v.clamp
                        && v.omod == 0 =>
                {
                    v.src.first().and_then(|op| imm(op, inst, def_req, &vals))
                }
                _ => None,
            };
            if let Some(val) = entry {
                for &(r, w) in &inst.writes {
                    if matches!(r, Reg::S(_) | Reg::V(_)) {
                        vals.insert(w, val);
                    }
                }
            }
        }
    }
    vals
}

/// If `inst` is a full-word plain `ds_write*` (excluding sub-dword `b8`/`b16`/`d16`) whose every
/// written dword holds the exact same compile-time constant 32-bit word `k` for every active lane
/// executing `inst` (either defined unguarded or defined under the exact same block+guard),
/// returns `Some(k)`. Two consecutive writes with the same `Some(k)` are WAW order-independent
/// across host half-waves.
pub(super) fn same_const_full_ds_write(
    block: usize,
    inst: &Inst,
    guard: Option<Bool>,
    consts: &HashMap<Value, (u32, Option<(usize, Bool)>)>,
) -> Option<u32> {
    let name = inst.name();
    if !matches!(
        name,
        "ds_write_b32"
            | "ds_write2_b32"
            | "ds_write_b64"
            | "ds_write2_b64"
            | "ds_write_b96"
            | "ds_write_b128"
    ) {
        return None;
    }
    let Fields::Ds { gds: false, ref data, .. } = inst.fields else {
        return None;
    };
    if data.is_empty() {
        return None;
    }
    let use_req = guard.map(|g| (block, g));
    let mut common: Option<u32> = None;
    for op in data {
        let Operand::Vector { reg, dwords } = *op else {
            return None;
        };
        if dwords == 0 {
            return None;
        }
        for k in 0..dwords {
            let v = inst.read(Reg::V(reg + k))?;
            let (word, def_req) = *consts.get(&v)?;
            if def_req.is_some() && def_req != use_req {
                return None;
            }
            match common {
                None => common = Some(word),
                Some(prev) if prev == word => {}
                Some(_) => return None,
            }
        }
    }
    common
}

/// Returns the exact opcode name if `inst` is a returnless commutative+associative 32-bit LDS
/// atomic. Only two immediately consecutive atomics of the exact same operation commute across
/// host half-waves.
pub(super) fn returnless_comm_lds_atomic(inst: &Inst) -> Option<&'static str> {
    if !matches!(inst.fields, Fields::Ds { gds: false, dst: None, .. }) || !inst.writes.is_empty() {
        return None;
    }
    match inst.name() {
        op @ ("ds_add_u32"
        | "ds_min_i32"
        | "ds_max_i32"
        | "ds_min_u32"
        | "ds_max_u32"
        | "ds_and_b32"
        | "ds_or_b32"
        | "ds_xor_b32") => Some(op),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{lane_uniform, lds_left_out};
    use crate::ir;
    use crate::structure::{self, Bool};

    #[test]
    fn w32_barrier_opt_coalesces_same_const_ds_writes_and_returnless_atomics_while_guarding_reads() {
        let same_const_words = [
            0x7E08_0280u32, // v_mov_b32 v4, 0
            0x7E0A_0280,    // v_mov_b32 v5, 0
            0xD838_0100,
            0x0005_0504, // ds_write2_b32 v4, v5, v5 offset0:0 offset1:1
            0xD838_0302,
            0x0005_0504, // ds_write2_b32 v4, v5, v5 offset0:2 offset1:3
            0xD838_0504,
            0x0005_0504, // ds_write2_b32 v4, v5, v5 offset0:4 offset1:5
            0xD8D8_0000,
            0x0600_0004, // ds_read_b32 v6, v4
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = same_const_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, true, 8).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let all = vec![true; p.blocks.len()];

        let left_off = lds_left_out(&p, &st, &all, None, false);
        assert!(left_off.reads.is_empty(), "w32_opt=false must keep every barrier");

        let left_on = lds_left_out(&p, &st, &all, None, true);
        assert!(!left_on.reads.contains(&(0, 2)), "1st ds_write must keep barrier (WAR)");
        assert!(left_on.reads.contains(&(0, 3)), "2nd same-const ds_write drops redundant WAW barrier");
        assert!(left_on.reads.contains(&(0, 4)), "3rd same-const ds_write drops redundant WAW barrier");
        assert!(!left_on.reads.contains(&(0, 5)), "subsequent ds_read must keep RAW barrier");

        // Different constants (0 then 1) must NOT coalesce WAW barrier.
        let diff_const_words = [
            0x7E08_0280u32,
            0x7E0A_0280,
            0x7E0C_0281,
            0xD834_0000,
            0x0000_0504,
            0xD834_0004,
            0x0000_0604,
            0xBF81_0000,
        ];
        let code_diff: Vec<u8> = diff_const_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p_diff = ir::build(&code_diff, true, 8).expect("ir::build");
        let st_diff = structure::structure(&p_diff).expect("structure");
        let all_diff = vec![true; p_diff.blocks.len()];
        assert!(lds_left_out(&p_diff, &st_diff, &all_diff, None, true).reads.is_empty());

        // Sub-dword ds_write_b8 must NEVER coalesce.
        let sub_dword_words = [
            0x7E08_0280u32,
            0x7E0A_0280,
            0xD878_0000,
            0x0000_0504,
            0xD878_0001,
            0x0000_0504,
            0xBF81_0000,
        ];
        let code_sub: Vec<u8> = sub_dword_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p_sub = ir::build(&code_sub, true, 8).expect("ir::build");
        let st_sub = structure::structure(&p_sub).expect("structure");
        let all_sub = vec![true; p_sub.blocks.len()];
        assert!(lds_left_out(&p_sub, &st_sub, &all_sub, None, true).reads.is_empty());

        // Consecutive identical returnless commutative atomics coalesce between themselves.
        let atomic_words = [
            0x7E08_0280u32,
            0x7E0A_0281,
            0xD800_0000,
            0x0000_0504,
            0xD800_0004,
            0x0000_0504,
            0xD8D8_0000,
            0x0600_0004,
            0xBF81_0000,
        ];
        let code_at: Vec<u8> = atomic_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p_at = ir::build(&code_at, true, 8).expect("ir::build");
        let st_at = structure::structure(&p_at).expect("structure");
        let all_at = vec![true; p_at.blocks.len()];
        let left_at = lds_left_out(&p_at, &st_at, &all_at, None, true);
        assert!(!left_at.reads.contains(&(0, 2)));
        assert!(left_at.reads.contains(&(0, 3)));
        assert!(!left_at.reads.contains(&(0, 4)));

        // Same-block same-guard constant def + ds_write2_b32 coalesces; mismatched guard rejected.
        let mut st_same_guard = st.clone();
        for slot in &mut st_same_guard.guards[0] {
            *slot = Some(Bool::TRUE);
        }
        let left_guarded = lds_left_out(&p, &st_same_guard, &all, None, true);
        assert!(left_guarded.reads.contains(&(0, 3)));
        let mut st_mismatch = st_same_guard;
        st_mismatch.guards[0][3] = Some(Bool::FALSE);
        assert!(!lds_left_out(&p, &st_mismatch, &all, None, true).reads.contains(&(0, 3)));

        // lane_uniform rejects scalars tainted by per-lane values and non-all-lane blocks.
        let uniform_words = [
            0xBE84_0381u32,
            0x8005_8104,
            0x7E02_0205,
            0x7E04_0282,
            0xBF81_0000,
        ];
        let code_uni: Vec<u8> = uniform_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p_uni = ir::build(&code_uni, true, 8).expect("ir::build");
        let st_uni = structure::structure(&p_uni).expect("structure");
        let s4_val = p_uni.blocks[0].insts[0].writes[0].1;
        let v1_val = p_uni.blocks[0].insts[2].writes[0].1;
        let v2_val = p_uni.blocks[0].insts[3].writes[0].1;
        let all_true = vec![true; p_uni.blocks.len()];
        let all_false = vec![false; p_uni.blocks.len()];
        let uni_tainted = lane_uniform(&p_uni, &st_uni, &all_true, &[s4_val], true);
        assert!(!uni_tainted.contains(&v1_val));
        assert!(uni_tainted.contains(&v2_val));
        assert!(lane_uniform(&p_uni, &st_uni, &all_false, &[], true).is_empty());
    }
}
