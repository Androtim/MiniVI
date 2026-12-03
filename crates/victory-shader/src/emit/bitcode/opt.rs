//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`DOM_LOADS`]: extends CSE to `RawBuffer` SRV loads across dominated
//!   blocks when every path from the dominating load is free of global buffer
//!   writes, atomics, global/group UAV barriers, and loop headers (proving
//!   non-aliasing against LDS/private/output/texture writes and
//!   thread-group-only barriers while never hoisting across polling loops).
//!   Adapted from GPL-3.0 `lobomfz/VIctory-xmem` (`fd19a20`),
//!   `ReTerryDavis/ReVIctory` (`40b5f9c`), and `washingtonrbo/ochin-nvidia`
//!   (`d0fe794`).
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// Not a pass over the module either: the lowering reads the dwords of one
/// console load (`s_buffer_load_dwordx2` to `x16` from an SRV, a
/// `global_load_dwordx2` to `x4`) by one call for every four of them, not
/// by a call each (`lower.rs`, `raw_dwords`). The same bytes are read.
/// From fxceless/victory-fork c36971b2. On an RX 7900 XTX it is worth nothing:
/// the yard's frame replayed turn by turn, dispatches and draws 18.47 -> 18.45
/// ms (12 loops) and 18.23 -> 18.16 (5 loops): the driver joins the loads.
pub const WIDE: u32 = 64;
/// Global-buffer-aware CSE for `RawBuffer` SRV loads across dominated blocks
/// while every path preserves global buffer memory and does not cross a loop
/// header. Adapted from GPL-3.0 `lobomfz/VIctory-xmem` (`fd19a20`),
/// `ReTerryDavis/ReVIctory` (`40b5f9c`), and `washingtonrbo/ochin-nvidia`
/// (`d0fe794`).
pub const DOM_LOADS: u32 = 128;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | DOM_LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// The passes that run when nothing says which: every pass including [`WIDE`]
/// and [`DOM_LOADS`] (`255`; `VICTORY_SHADER_OPT=127` omits [`DOM_LOADS`], and
/// `VICTORY_SHADER_OPT=63` omits both [`WIDE`] and [`DOM_LOADS`]).
pub const DEFAULT: u32 = ALL;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A rasterizer ordered view.
    pub rovs: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    BufferRead(usize, u32, Vec<V>),
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable; `0` for entry).
    idom: Vec<usize>,
    /// RPO position per block (`usize::MAX` if unreachable).
    number: Vec<usize>,
}

/// Whether block `a` dominates block `b` in the dominator tree `idom`.
fn dominates(idom: &[usize], a: usize, b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    let mut cur = b;
    loop {
        if cur == a {
            return true;
        }
        if cur == 0 {
            return false;
        }
        cur = idom[cur];
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | DOM_LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = false;
                if passes & FOLD != 0 {
                    changed |= self.promote_float_phis();
                }
                changed |= self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
            number,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The bits of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// For a float that is a number and not an infinity whatever the program
    /// reads: a power of two its magnitude does not pass.
    pub(crate) fn bounded(&self, v: V, depth: u32) -> Option<f32> {
        if let Some(k) = self.float_k(v) {
            return k.is_finite().then(|| k.abs().max(1e-30).log2().ceil());
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let of = |v: V| self.bounded(v, depth);
        // (A power that overflows, or might with rounding, is no bound.)
        let held = |b: f32| (b < 126.0).then_some(b);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => Some(32.0),
            Op::Cast(Cast::Bitcast, x) => match *x {
                V::Inst(j) => match self.insts[j as usize].op {
                    Op::Cast(Cast::Bitcast, y) if self.type_of(y) == self.type_of(v) => of(y),
                    _ => None,
                },
                _ => None,
            },
            Op::Bin(Bin::Mul, a, b) => held(of(*a)? + of(*b)?),
            Op::Bin(Bin::Add | Bin::Sub, a, b) => held(of(*a)?.max(of(*b)?) + 1.0),
            Op::Select(_, a, b) => Some(of(*a)?.max(of(*b)?)),
            Op::Call(_, args) => {
                let (_, code) = self.int_k(*args.first()?)?;
                match (code, &args[1..]) {
                    // Saturated, a fraction, a cosine or sine (of a number).
                    (7, [_]) => Some(0.0),
                    (6, [x]) => of(*x),
                    (22 | 12 | 13, [x]) => of(*x).map(|_| 0.0),
                    (26..=29, [x]) => held(of(*x)? + 1.0),
                    // Of two numbers; or one of them the other way round: the
                    // minimum (36) of a constant and a maximum of another.
                    (35 | 36, [a, b]) => match (of(*a), of(*b)) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => {
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, k) = if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            let k = self.float_k(k).and_then(|_| of(k))?;
                            let V::Inst(j) = inner else { return None };
                            let Op::Call(_, inner) = &self.insts[j as usize].op else { return None };
                            let (_, code) = self.int_k(*inner.first()?)?;
                            let low = inner[1..].iter().find(|x| self.float_k(**x).is_some())?;
                            (code == other).then_some(())?;
                            Some(k.max(of(*low)?))
                        }
                    },
                    (46, [a, b, c]) => held((of(*a)? + of(*b)?).max(of(*c)?) + 1.0),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Promotes `i32` PHI webs whose incoming values are `f32 -> i32` bitcasts,
    /// `i32` constants/undefs, or other promoted PHIs — and whose users are solely
    /// `i32 -> f32` bitcasts or other promoted PHIs — directly to `f32` PHIs.
    fn promote_float_phis(&mut self) -> bool {
        let f32_ty = self
            .types
            .iter()
            .position(|t| matches!(t, TypeDef::Float))
            .map(|i| Ty(i as u32));
        let Some(f32_ty) = f32_ty else {
            return false;
        };
        let reached = self.reached();
        let n = self.insts.len();
        let mut cand = vec![false; n];
        let mut any_cand = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                let idx = p as usize;
                if self.int_bits(self.insts[idx].ty) == Some(32)
                    && matches!(self.insts[idx].op, Op::Phi(ref edges) if !edges.is_empty())
                {
                    cand[idx] = true;
                    any_cand = true;
                }
            }
        }
        if !any_cand {
            return false;
        }

        let mut users: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut term_used = vec![false; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &u in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(def) = v {
                        users[def as usize].push(u);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), _, _)) = blk.term {
                term_used[c as usize] = true;
            }
        }

        let is_i32_to_float_bitcast = |u: u32| -> bool {
            self.insts[u as usize].ty == f32_ty
                && matches!(self.insts[u as usize].op, Op::Cast(Cast::Bitcast, _))
        };

        // Greatest fixpoint: eliminate any candidate PHI whose users or incoming edges
        // are not float bitcasts, 32-bit int/undef constants, or surviving candidates.
        loop {
            let mut eliminated = false;
            for i in 0..n {
                if !cand[i] {
                    continue;
                }
                if term_used[i] {
                    cand[i] = false;
                    eliminated = true;
                    continue;
                }
                let users_ok = users[i]
                    .iter()
                    .all(|&u| is_i32_to_float_bitcast(u) || cand[u as usize]);
                if !users_ok {
                    cand[i] = false;
                    eliminated = true;
                    continue;
                }
                let Op::Phi(ref edges) = self.insts[i].op else {
                    cand[i] = false;
                    eliminated = true;
                    continue;
                };
                let edges_ok = edges.iter().all(|&(v, _)| {
                    self.float_bitcast_src(f32_ty, v).is_some()
                        || matches!(v, V::Inst(src) if cand[src as usize])
                        || matches!(
                            v,
                            V::Const(c) if matches!(self.consts[c as usize].1, Const::Int(_) | Const::Undef)
                        )
                });
                if !edges_ok {
                    cand[i] = false;
                    eliminated = true;
                }
            }
            if !eliminated {
                break;
            }
        }

        // Only promote PHI webs connected to at least one actual float bitcast
        // (avoids touching pure-int constant/unused PHI cycles).
        let mut witnessed = vec![false; n];
        for i in 0..n {
            if !cand[i] {
                continue;
            }
            let has_float_user = users[i].iter().any(|&u| is_i32_to_float_bitcast(u));
            let has_float_in = matches!(
                self.insts[i].op,
                Op::Phi(ref edges) if edges.iter().any(|&(v, _)| self.float_bitcast_src(f32_ty, v).is_some())
            );
            if has_float_user || has_float_in {
                witnessed[i] = true;
            }
        }
        loop {
            let mut grew = false;
            for i in 0..n {
                if !cand[i] {
                    continue;
                }
                if let Op::Phi(ref edges) = self.insts[i].op {
                    for &(v, _) in edges {
                        if let V::Inst(src) = v {
                            let s = src as usize;
                            if cand[s] && (witnessed[i] ^ witnessed[s]) {
                                witnessed[i] = true;
                                witnessed[s] = true;
                                grew = true;
                            }
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }

        let mut promoted = false;
        for i in 0..n {
            if cand[i] && witnessed[i] {
                promoted = true;
            } else {
                cand[i] = false;
            }
        }
        if !promoted {
            return false;
        }

        for i in 0..n {
            if !cand[i] {
                continue;
            }
            self.insts[i].ty = f32_ty;
            let Op::Phi(old_edges) = std::mem::replace(&mut self.insts[i].op, Op::Phi(Vec::new()))
            else {
                unreachable!();
            };
            let mut new_edges = Vec::with_capacity(old_edges.len());
            for (v, b) in old_edges {
                let mapped = if let Some(x) = self.float_bitcast_src(f32_ty, v) {
                    x
                } else if matches!(v, V::Inst(src) if cand[src as usize]) {
                    v
                } else if let V::Const(c) = v {
                    match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        Const::Undef => self.undef(f32_ty),
                        _ => unreachable!(),
                    }
                } else {
                    unreachable!();
                };
                new_edges.push((mapped, b));
            }
            self.insts[i].op = Op::Phi(new_edges);
        }
        true
    }

    fn float_bitcast_src(&self, f32_ty: Ty, v: V) -> Option<V> {
        let V::Inst(src) = v else { return None };
        if let Op::Cast(Cast::Bitcast, x) = self.insts[src as usize].op
            && self.type_of(x) == f32_ty
        {
            Some(x)
        } else {
            None
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => {
                if self.pure_loads.contains(&i) {
                    Effect::Pure
                } else {
                    effects[*f as usize]
                }
            }
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// Whether instruction `i` can modify or synchronize global buffer memory
    /// (potentially aliasing a `RawBuffer` SRV): only buffer UAV stores,
    /// buffer atomics, and global/group UAV barriers (`dx.op.barrier` with bit
    /// value 2 or 4). LDS / private `Op::Store`, `Op::AtomicRmw`,
    /// `Op::CmpXchg`, stage outputs (`storeOutput`, `emitIndices`, etc.),
    /// `textureStore`, and group/LDS-only barriers cannot modify a `RawBuffer` SRV.
    ///
    /// Adapted from GPL-3.0 `ReTerryDavis/ReVIctory` commit `40b5f9c`.
    fn is_global_buffer_write(&self, effects: &[Effect], i: u32) -> bool {
        if self.class(effects, i) != Effect::Writes {
            return false;
        }
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let short = name.strip_prefix("dx.op.").unwrap_or(name);
                if short.starts_with("storeOutput")
                    || short.starts_with("storePatchConstant")
                    || short.starts_with("storeVertexOutput")
                    || short.starts_with("storePrimitiveOutput")
                    || short.starts_with("setMeshOutputCounts")
                    || short.starts_with("emitIndices")
                    || short.starts_with("emitStream")
                    || short.starts_with("cutStream")
                    || short.starts_with("discard")
                    || short.starts_with("textureStore")
                {
                    return false;
                }
                if short == "barrier" {
                    // DXIL barrier mode bits: 1 = SYNC_THREAD_GROUP,
                    // 2 = UAV_FENCE_GLOBAL, 4 = UAV_FENCE_THREAD_GROUP,
                    // 8 = TGSM_FENCE.
                    return args
                        .get(1)
                        .and_then(|v| self.int_k(*v))
                        .is_none_or(|(_, m)| m & 6 != 0);
                }
                true
            }
            _ => true,
        }
    }

    /// Global-buffer-only memory regions for read-only `RawBuffer` SRVs (`kind 11`).
    /// If no reachable block performs a global buffer write or UAV barrier and
    /// no loop back-edge exists, returns all zeros (enabling full cross-block
    /// CSE). Otherwise, pins every loop header (and irreducible back-edge
    /// target) to a fresh region and computes a dataflow fixpoint over
    /// reachable blocks in RPO: a non-pinned block inherits its predecessors'
    /// last global-buffer region when all known predecessors agree, or pins a
    /// fresh region (`b`) whenever predecessors disagree.
    ///
    /// Adapted from GPL-3.0 `lobomfz/VIctory-xmem` (`fd19a20`),
    /// `ReTerryDavis/ReVIctory` (`40b5f9c`), and `washingtonrbo/ochin-nvidia`
    /// (`d0fe794`).
    fn srv_memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let block_write: Vec<Option<usize>> = (0..n)
            .map(|b| {
                self.blocks[b]
                    .body
                    .iter()
                    .rev()
                    .find(|&&i| self.is_global_buffer_write(effects, i))
                    .map(|&i| n + i as usize)
            })
            .collect();
        let has_writes = tree.order.iter().any(|&b| block_write[b].is_some());
        let mut entry = vec![0usize; n];
        let mut exit = vec![None; n];
        let mut pinned = vec![false; n];
        let mut has_loops = false;
        // Every loop header starts a region of its own: a load inside a loop
        // never takes the value of one before it, nor of an earlier iteration.
        // Without this a loop with no store in it (a wait on memory other
        // waves write: `v = load(); while (v == 0) v = load();`) kept the
        // region from before the loop, its load was merged with the first and
        // the wave never left it (GPU hang, DXGI_ERROR_DEVICE_HUNG).
        // Also pin targets of irreducible RPO back-edges (`number[b] <= number[p]`).
        for &b in &tree.order {
            if b != 0
                && tree.preds[b]
                    .iter()
                    .any(|&p| dominates(&tree.idom, b, p) || tree.number[b] <= tree.number[p])
            {
                pinned[b] = true;
                entry[b] = b;
                has_loops = true;
            }
        }
        if !has_writes && !has_loops {
            return entry;
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &tree.order {
                let new_entry = if b == 0 || pinned[b] {
                    entry[b]
                } else {
                    let mut agreed = None;
                    let mut conflict = false;
                    for &p in &tree.preds[b] {
                        let Some(r) = exit[p] else {
                            continue;
                        };
                        match agreed {
                            None => agreed = Some(r),
                            Some(prev) if prev == r => {}
                            Some(_) => {
                                conflict = true;
                                break;
                            }
                        }
                    }
                    if conflict {
                        pinned[b] = true;
                        b
                    } else {
                        agreed.unwrap_or(b)
                    }
                };
                if new_entry != entry[b] {
                    entry[b] = new_entry;
                    changed = true;
                }
                let new_exit = Some(block_write[b].unwrap_or(entry[b]));
                if new_exit != exit[b] {
                    exit[b] = new_exit;
                    changed = true;
                }
            }
        }
        entry
    }

    /// Returns a CSE key for read-only `RawBuffer` SRV loads (`kind == 11`, no
    /// UAV/coherent/ROV flags) scoped by the current global-buffer `region`.
    ///
    /// Adapted from GPL-3.0 `lobomfz/VIctory-xmem` (`fd19a20`) and
    /// `ReTerryDavis/ReVIctory` (`40b5f9c`).
    fn raw_srv_key(&self, i: u32, region: usize) -> Option<Key> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") {
            return None;
        }
        let V::Inst(handle) = *args.get(1)? else {
            return None;
        };
        let Op::Call(annotate, a) = &self.insts[handle as usize].op else {
            return None;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return None;
        }
        let V::Const(props) = *a.get(2)? else {
            return None;
        };
        let Const::Aggregate(words) = &self.consts[props as usize].1 else {
            return None;
        };
        // RawBuffer SRV (kind 11), no UAV/coherent/ROV flags. Handle, offset,
        // mask and alignment must all be identical to the dominating operation.
        (self.int_k(V::Const(*words.first()?)) == Some((32, 11)))
            .then(|| Key::BufferRead(region, *f, args.clone()))
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`DOM_LOADS`]: one walk
    /// over the dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let regions = (passes & DOM_LOADS != 0).then(|| self.srv_memory_regions(&tree, &effects));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let across = if passes & REUSE != 0 && class == Effect::Pure {
                    self.key(i)
                } else if regions.is_some() && class == Effect::Reads {
                    self.raw_srv_key(i, region)
                } else {
                    None
                };
                if let Some(key) = across {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    if self.is_global_buffer_write(&effects, i) {
                        region = self.blocks.len() + i as usize;
                    }
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => {
                effects[*f as usize] == Effect::Writes && !self.pure_loads.contains(&i)
            }
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_read_marked_pure_is_reused_past_a_store_on_a_branch() {
        for marked in [true, false] {
            let Diamond {
                k:
                    Kit {
                        mut m,
                        b,
                        reads,
                        writes,
                        ..
                    },
                other,
                join,
                x,
                y,
                ..
            } = diamond();
            let first = m.call(b, reads, vec![x, y]);
            m.call(other, writes, vec![x, y]);
            let second = m.call(join, reads, vec![x, y]);
            let elsewhere = m.call(join, reads, vec![y, x]);
            if marked {
                for v in [first, second, elsewhere] {
                    m.mark_pure(v);
                }
            }
            m.call(join, writes, vec![first, second]);
            m.call(join, writes, vec![first, elsewhere]);
            m.optimise(REUSE | LOADS | DOM_LOADS);
            assert_eq!(
                stores(&m, join),
                [
                    vec![first, if marked { first } else { second }],
                    vec![first, elsewhere]
                ]
            );
            m.write();
        }
    }

    #[test]
    fn raw_srv_reuse_requires_dominance_and_an_unbroken_memory_region() {
        for (uav, write, back_edge, different_offset, same) in [
            (false, false, false, false, true),
            (false, true, false, false, false),
            (false, false, true, false, false),
            (true, false, false, false, false),
            (false, false, false, true, false),
        ] {
            let Diamond {
                k: Kit { mut m, b, writes, .. },
                then,
                other,
                join,
                x,
                y,
                c,
            } = diamond();
            let i32t = m.int(32);
            let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
            let ty = m.func_ty(i32t, vec![i32t, i32t, props]);
            let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
            let ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
            let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
            let (op, zero) = (m.i32(216), m.i32(0));
            let kind = m.i32(if uav { 0x100b } else { 11 });
            let desc = m.aggregate(props, &[kind, zero]);
            let h = m.call(b, annotate, vec![op, x, desc]);
            let op = m.i32(139);
            let first = m.call(b, load, vec![op, h, x]);
            if write {
                m.call(other, writes, vec![x, y]);
            }
            if back_edge {
                let tail = m.new_block();
                m.terminate(join, Term::CondBr(c, then, tail));
                m.terminate(tail, Term::Ret);
                // The next iteration observes this store before reaching join.
                m.call(then, writes, vec![y, x]);
            }
            let second = m.call(join, load, vec![op, h, if different_offset { y } else { x }]);
            m.call(join, writes, vec![first, second]);
            m.optimise(DOM_LOADS);
            assert_eq!(stores(&m, join), [vec![first, if same { first } else { second }]]);
        }
    }

    /// Helper that builds a RawBuffer SRV handle + `rawBufferLoad.i32` setup on `m`.
    fn raw_srv_setup(m: &mut Module, b: usize, x: V) -> (V, V) {
        let i32t = m.int(32);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ann_ty = m.func_ty(i32t, vec![i32t, i32t, props]);
        let annotate = m.function("dx.op.annotateHandle", ann_ty, Some(Attr::ReadNone), false);
        let load_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load = m.function("dx.op.rawBufferLoad.i32", load_ty, Some(Attr::ReadOnly), false);
        let (ann_op, eleven, zero) = (m.i32(216), m.i32(11), m.i32(0));
        let desc = m.aggregate(props, &[eleven, zero]);
        let h = m.call(b, annotate, vec![ann_op, x, desc]);
        (h, load)
    }

    #[test]
    fn raw_srv_reuse_across_non_aliasing_writes_and_group_barriers() {
        #[derive(Clone, Copy)]
        enum NonAliasWrite {
            LdsStore,
            LdsAtomic,
            LdsCmpXchg,
            PrivateStore,
            StoreOutput,
            EmitIndices,
            TextureStore,
            BarrierSyncOnly,
            BarrierTgsmFence,
            BarrierGroupAndTgsm,
        }
        for kind in [
            NonAliasWrite::LdsStore,
            NonAliasWrite::LdsAtomic,
            NonAliasWrite::LdsCmpXchg,
            NonAliasWrite::PrivateStore,
            NonAliasWrite::StoreOutput,
            NonAliasWrite::EmitIndices,
            NonAliasWrite::TextureStore,
            NonAliasWrite::BarrierSyncOnly,
            NonAliasWrite::BarrierTgsmFence,
            NonAliasWrite::BarrierGroupAndTgsm,
        ] {
            let mut k = kit();
            let b0 = k.b;
            let i32t = k.m.int(32);
            let void = k.m.void();
            let one = k.m.i32(1);
            let zero = k.m.i32(0);
            let x = k.m.call(b0, k.reads, vec![one, one]);
            let c = k.m.cmp(b0, pred::NE, x, zero);
            let (h, load) = raw_srv_setup(&mut k.m, b0, x);
            let load_op = k.m.i32(139);
            let first = k.m.call(b0, load, vec![load_op, h, x]);

            // Build a loop preceded by a diamond branch; place the non-aliasing
            // write inside both the diamond arm and the loop body so cross-block
            // SRV CSE across non-aliasing writes is exercised both before the
            // loop and inside one loop iteration, while the pinned loop header
            // blocks hoisting pre-loop loads across the loop boundary.
            let (arm_t, arm_f, pre_loop, lp_hdr, lp_body, exit) = (
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
                k.m.new_block(),
            );
            k.m.terminate(b0, Term::CondBr(c, arm_t, arm_f));
            k.m.terminate(arm_t, Term::Br(pre_loop));
            k.m.terminate(arm_f, Term::Br(pre_loop));
            k.m.terminate(pre_loop, Term::Br(lp_hdr));
            k.m.terminate(lp_hdr, Term::CondBr(c, lp_body, exit));
            k.m.terminate(lp_body, Term::Br(lp_hdr));
            k.m.terminate(exit, Term::Ret);

            let arr_ty = k.m.array(4, i32t);
            let lds = k.m.global("lds", arr_ty, 3);
            let priv_arr = k.m.global("priv", arr_ty, 0);
            let void_i32_2 = k.m.func_ty(void, vec![i32t, i32t]);
            let store_out = k.m.function("dx.op.storeOutput.i32", void_i32_2, Some(Attr::NoUnwind), false);
            let emit_idx = k.m.function("dx.op.emitIndices", void_i32_2, Some(Attr::NoUnwind), false);
            let tex_store = k.m.function("dx.op.textureStore.f32", void_i32_2, Some(Attr::NoUnwind), false);
            let barrier = k.m.function("dx.op.barrier", void_i32_2, Some(Attr::NoDuplicate), false);
            let (op_out, op_idx, op_tex, op_bar, m8, m9) = (
                k.m.i32(5),
                k.m.i32(169),
                k.m.i32(67),
                k.m.i32(80),
                k.m.i32(8),
                k.m.i32(9),
            );
            let emit_write = |m: &mut Module, blk: usize| match kind {
                NonAliasWrite::LdsStore => {
                    let p = m.element(blk, lds, zero);
                    m.store(blk, p, one);
                }
                NonAliasWrite::LdsAtomic => {
                    let p = m.element(blk, lds, zero);
                    m.atomic(blk, super::super::Rmw::Add, p, one);
                }
                NonAliasWrite::LdsCmpXchg => {
                    let p = m.element(blk, lds, zero);
                    m.cmpxchg(blk, p, zero, one);
                }
                NonAliasWrite::PrivateStore => {
                    let p = m.element(blk, priv_arr, zero);
                    m.store(blk, p, one);
                }
                NonAliasWrite::StoreOutput => {
                    m.call(blk, store_out, vec![op_out, zero]);
                }
                NonAliasWrite::EmitIndices => {
                    m.call(blk, emit_idx, vec![op_idx, zero]);
                }
                NonAliasWrite::TextureStore => {
                    m.call(blk, tex_store, vec![op_tex, zero]);
                }
                NonAliasWrite::BarrierSyncOnly => {
                    m.call(blk, barrier, vec![op_bar, one]);
                }
                NonAliasWrite::BarrierTgsmFence => {
                    m.call(blk, barrier, vec![op_bar, m8]);
                }
                NonAliasWrite::BarrierGroupAndTgsm => {
                    m.call(blk, barrier, vec![op_bar, m9]);
                }
            };

            emit_write(&mut k.m, arm_t);
            let same_in_pre = k.m.call(pre_loop, load, vec![load_op, h, x]);
            let in_hdr = k.m.call(lp_hdr, load, vec![load_op, h, x]);
            emit_write(&mut k.m, lp_body);
            let in_loop = k.m.call(lp_body, load, vec![load_op, h, x]);
            let after_loop = k.m.call(exit, load, vec![load_op, h, x]);
            k.m.call(exit, k.writes, vec![first, same_in_pre]);
            k.m.call(exit, k.writes, vec![in_hdr, in_loop]);
            k.m.call(exit, k.writes, vec![in_hdr, after_loop]);

            k.m.optimise(REUSE | LOADS | DOM_LOADS);
            assert_ne!(in_hdr, first);
            assert_eq!(
                stores(&k.m, exit),
                [vec![first, first], vec![in_hdr, in_hdr], vec![in_hdr, in_hdr]],
                "non-aliasing write should preserve cross-block SRV CSE while pinning loop headers"
            );
            k.m.write();
        }
    }

    #[test]
    fn polling_loop_backedge_never_merges_srv_load_with_pre_loop_or_across_iterations() {
        // 1. Tight spin-wait polling loop (`v = load(); while (v == 0) v = load();`)
        //    with NO global buffer write anywhere in the shader (only textureStore
        //    on exit): pinning the loop header prevents hoisting `in_loop` to `pre_load`.
        {
            let mut k = kit();
            let b0 = k.b;
            let i32t = k.m.int(32);
            let void = k.m.void();
            let (zero, one) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(b0, k.reads, vec![one, one]);
            let (h, load) = raw_srv_setup(&mut k.m, b0, x);
            let load_op = k.m.i32(139);
            let pre_load = k.m.call(b0, load, vec![load_op, h, x]);
            let pre_zero = k.m.cmp(b0, pred::EQ, pre_load, zero);
            let hdr = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(b0, Term::CondBr(pre_zero, hdr, exit));

            let poll_load = k.m.call(hdr, load, vec![load_op, h, x]);
            let still_zero = k.m.cmp(hdr, pred::EQ, poll_load, zero);
            k.m.terminate(hdr, Term::CondBr(still_zero, hdr, exit));

            let phi = k.m.phi(exit, i32t);
            k.m.set_phi(phi, vec![(pre_load, b0), (poll_load, hdr)]);
            let void_i32_2 = k.m.func_ty(void, vec![i32t, i32t]);
            let tex_store = k.m.function("dx.op.textureStore.f32", void_i32_2, Some(Attr::NoUnwind), false);
            let op_tex = k.m.i32(67);
            k.m.call(exit, tex_store, vec![op_tex, phi]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(REUSE | LOADS | DOM_LOADS);
            // `hdr` must keep its own load rather than merging with `pre_load` (which
            // would turn `still_zero` into `true` and hang the wave forever).
            assert!(
                k.m.blocks[hdr].body.contains(&match poll_load {
                    V::Inst(id) => id,
                    _ => unreachable!(),
                }),
                "polling loop header must retain its SRV load across backedge"
            );
            let Op::Phi(incoming) = &k.m.insts[match phi {
                V::Inst(id) => id as usize,
                _ => unreachable!(),
            }]
            .op
            else {
                panic!("expected exit phi");
            };
            assert_eq!(incoming, &[(pre_load, b0), (poll_load, hdr)]);
            k.m.write();
        }

        // 2. Two-block polling loop (`hdr -> latch -> hdr`) followed by a global
        //    buffer store in `exit`: `latch` load stays distinct from `pre_load`.
        {
            let mut k = kit();
            let b0 = k.b;
            let (zero, one) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(b0, k.reads, vec![one, one]);
            let c = k.m.cmp(b0, pred::NE, x, zero);
            let (h, load) = raw_srv_setup(&mut k.m, b0, x);
            let load_op = k.m.i32(139);
            let pre_load = k.m.call(b0, load, vec![load_op, h, x]);
            let hdr = k.m.new_block();
            let latch = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(b0, Term::Br(hdr));
            k.m.terminate(hdr, Term::CondBr(c, latch, exit));
            let latch_load = k.m.call(latch, load, vec![load_op, h, x]);
            let still_zero = k.m.cmp(latch, pred::EQ, latch_load, zero);
            k.m.terminate(latch, Term::CondBr(still_zero, hdr, exit));
            let after_loop = k.m.call(exit, load, vec![load_op, h, x]);
            k.m.call(exit, k.writes, vec![pre_load, after_loop]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(REUSE | LOADS | DOM_LOADS);
            assert!(
                k.m.blocks[latch].body.contains(&match latch_load {
                    V::Inst(id) => id,
                    _ => unreachable!(),
                }),
                "latch load inside polling loop must not merge with pre-loop load"
            );
            assert_eq!(
                stores(&k.m, exit),
                [vec![pre_load, after_loop]],
                "post-loop load must not reuse pre-loop load past polling loop"
            );
            k.m.write();
        }

        // 3. Irreducible two-entry loop (`b0 -> a | b`, `a <-> b`): back-edge
        //    target must still isolate its SRV load from `pre_load` in `b0`.
        {
            let mut k = kit();
            let b0 = k.b;
            let (zero, one) = (k.m.i32(0), k.m.i32(1));
            let x = k.m.call(b0, k.reads, vec![one, one]);
            let c = k.m.cmp(b0, pred::NE, x, zero);
            let (h, load) = raw_srv_setup(&mut k.m, b0, x);
            let load_op = k.m.i32(139);
            let pre_load = k.m.call(b0, load, vec![load_op, h, x]);
            let a = k.m.new_block();
            let b_blk = k.m.new_block();
            let exit = k.m.new_block();
            k.m.terminate(b0, Term::CondBr(c, a, b_blk));
            k.m.terminate(a, Term::Br(b_blk));
            let irr_load = k.m.call(b_blk, load, vec![load_op, h, x]);
            let keep_going = k.m.cmp(b_blk, pred::EQ, irr_load, zero);
            k.m.terminate(b_blk, Term::CondBr(keep_going, a, exit));
            k.m.call(exit, k.writes, vec![pre_load, irr_load]);
            k.m.terminate(exit, Term::Ret);

            k.m.optimise(REUSE | LOADS | DOM_LOADS);
            assert_eq!(
                stores(&k.m, exit),
                [vec![pre_load, irr_load]],
                "irreducible polling loop must not reuse pre-loop load"
            );
            k.m.write();
        }
    }

    #[test]
    fn raw_srv_reuse_invalidated_by_uav_writes_atomics_and_device_barriers() {
        #[derive(Clone, Copy)]
        enum AliasWrite {
            RawBufferStore,
            BufferStore,
            AtomicBinOp,
            AtomicCmpXchg,
            BarrierUavGlobal,
            BarrierUavGroup,
            BarrierUavGlobalAndSync,
            BarrierDynamicMode,
        }
        let emit_alias = |m: &mut Module, blk: usize, kind: AliasWrite, arg: V| {
            let i32t = m.int(32);
            let void = m.void();
            let void_i32_2 = m.func_ty(void, vec![i32t, i32t]);
            let i32_i32_2 = m.func_ty(i32t, vec![i32t, i32t]);
            let (f, op, param) = match kind {
                AliasWrite::RawBufferStore => (
                    m.function("dx.op.rawBufferStore.i32", void_i32_2, Some(Attr::NoUnwind), false),
                    m.i32(140),
                    arg,
                ),
                AliasWrite::BufferStore => (
                    m.function("dx.op.bufferStore.f32", void_i32_2, Some(Attr::NoUnwind), false),
                    m.i32(69),
                    arg,
                ),
                AliasWrite::AtomicBinOp => (
                    m.function("dx.op.atomicBinOp.i32", i32_i32_2, Some(Attr::NoUnwind), false),
                    m.i32(78),
                    arg,
                ),
                AliasWrite::AtomicCmpXchg => (
                    m.function("dx.op.atomicCompareExchange.i32", i32_i32_2, Some(Attr::NoUnwind), false),
                    m.i32(79),
                    arg,
                ),
                AliasWrite::BarrierUavGlobal => (
                    m.function("dx.op.barrier", void_i32_2, Some(Attr::NoDuplicate), false),
                    m.i32(80),
                    m.i32(2),
                ),
                AliasWrite::BarrierUavGroup => (
                    m.function("dx.op.barrier", void_i32_2, Some(Attr::NoDuplicate), false),
                    m.i32(80),
                    m.i32(4),
                ),
                AliasWrite::BarrierUavGlobalAndSync => (
                    m.function("dx.op.barrier", void_i32_2, Some(Attr::NoDuplicate), false),
                    m.i32(80),
                    m.i32(11),
                ),
                AliasWrite::BarrierDynamicMode => (
                    m.function("dx.op.barrier", void_i32_2, Some(Attr::NoDuplicate), false),
                    m.i32(80),
                    arg,
                ),
            };
            m.call(blk, f, vec![op, param]);
        };
        for kind in [
            AliasWrite::RawBufferStore,
            AliasWrite::BufferStore,
            AliasWrite::AtomicBinOp,
            AliasWrite::AtomicCmpXchg,
            AliasWrite::BarrierUavGlobal,
            AliasWrite::BarrierUavGroup,
            AliasWrite::BarrierUavGlobalAndSync,
            AliasWrite::BarrierDynamicMode,
        ] {
            // 1. Intra-block and sibling-branch invalidation at join.
            let Diamond {
                k: Kit { mut m, b, writes, .. },
                other,
                join,
                x,
                ..
            } = diamond();
            let (h, load) = raw_srv_setup(&mut m, b, x);
            let load_op = m.i32(139);
            let first = m.call(b, load, vec![load_op, h, x]);
            emit_alias(&mut m, other, kind, x);
            let at_join = m.call(join, load, vec![load_op, h, x]);
            emit_alias(&mut m, join, kind, x);
            let after_write = m.call(join, load, vec![load_op, h, x]);
            m.call(join, writes, vec![first, at_join]);
            m.call(join, writes, vec![at_join, after_write]);
            m.optimise(REUSE | LOADS | DOM_LOADS);
            let kept: Vec<_> = stores(&m, join)
                .into_iter()
                .filter(|args| args.len() == 2 && (args[0] == first || args[0] == at_join))
                .collect();
            assert_eq!(
                kept,
                [vec![first, at_join], vec![at_join, after_write]],
                "aliasing write/barrier must strictly invalidate both branch-join and intra-block SRV CSE"
            );

            // 2. Loop back-edge invalidation across iterations.
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(i32t, vec![i32t, i32t]);
            let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
            let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let b0 = m.new_block();
            let hdr = m.new_block();
            let latch = m.new_block();
            let exit = m.new_block();
            let (zero, one) = (m.i32(0), m.i32(1));
            let x = m.call(b0, reads, vec![one, one]);
            let c = m.cmp(b0, pred::NE, x, zero);
            let (h, load) = raw_srv_setup(&mut m, b0, x);
            let load_op = m.i32(139);
            let before_loop = m.call(b0, load, vec![load_op, h, x]);
            m.terminate(b0, Term::Br(hdr));
            let in_loop = m.call(hdr, load, vec![load_op, h, x]);
            m.terminate(hdr, Term::CondBr(c, latch, exit));
            emit_alias(&mut m, latch, kind, x);
            m.terminate(latch, Term::Br(hdr));
            m.call(exit, writes, vec![before_loop, in_loop]);
            m.terminate(exit, Term::Ret);
            m.optimise(REUSE | LOADS | DOM_LOADS);
            assert_eq!(
                stores(&m, exit),
                [vec![before_loop, in_loop]],
                "aliasing write/barrier on loop back-edge must prevent hoisting loop SRV load"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn pure_slot_memory_and_srv_cse_emit_valid_dxil_containers() {
        use crate::emit::census;
        use crate::emit::shader::{SLOT_FAULTS, SLOT_MEMORY, Shader};
        use crate::emit::validator::Validator;

        // 1. Pure SLOT_MEMORY lookup across conditional SLOT_FAULTS store +
        //    RawBuffer SRV load across thread-group-only barrier(9) and LDS store.
        let build_shader = |barrier_mode: u32, pure_dir: bool| -> (Vec<u8>, census::Census) {
            let mut s = Shader::new(false);
            s.threads = Some([64, 1, 1]);
            s.lds_dwords = 4;
            let b0 = s.entry;
            let dir = s.root_srv_handle(SLOT_MEMORY);
            let faults = s.root_uav_handle(SLOT_FAULTS);
            let srv = s.root_srv_handle(0);
            let out_uav = s.root_uav_handle(1);
            let lds = s.lds();
            let (i32t, void) = (s.t.i32, s.t.void);
            let (iu, mask3, mask1, align4) = (s.m.undef(i32t), s.m.i8(3), s.m.i8(1), s.m.i32(4));
            let zero = s.m.i32(0);
            let one = s.m.i32(1);

            let entry1 = s.op(
                b0,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[dir, zero, iu, mask3, align4],
            );
            if pure_dir {
                s.m.mark_pure(entry1);
            }
            let c0 = s.m.extract(b0, entry1, 0);
            let ci0 = s.m.cast(b0, Cast::Bitcast, c0, i32t);
            let miss = s.m.cmp(b0, pred::EQ, ci0, zero);
            let fault_blk = s.m.new_block();
            let cont = s.m.new_block();
            s.m.terminate(b0, Term::CondBr(miss, fault_blk, cont));
            s.op(
                fault_blk,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[faults, align4, iu, one, iu, iu, iu, mask1, align4],
            );
            s.m.terminate(fault_blk, Term::Br(cont));

            let srv1 = s.op(
                cont,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[srv, zero, iu, mask1, align4],
            );
            let srv1_f = s.m.extract(cont, srv1, 0);
            let srv1_i = s.m.cast(cont, Cast::Bitcast, srv1_f, i32t);

            // Second lookup of same SLOT_MEMORY page + LDS store + barrier.
            let entry2 = s.op(
                cont,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[dir, zero, iu, mask3, align4],
            );
            if pure_dir {
                s.m.mark_pure(entry2);
            }
            let c1_f = s.m.extract(cont, entry2, 0);
            let c1 = s.m.cast(cont, Cast::Bitcast, c1_f, i32t);
            let lds_ptr = s.m.element(cont, lds, zero);
            s.m.store(cont, lds_ptr, c1);
            let mode = s.m.i32(barrier_mode);
            s.op(cont, "barrier", Attr::NoDuplicate, void, 80, &[mode]);

            let srv2 = s.op(
                cont,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[srv, zero, iu, mask1, align4],
            );
            let srv2_f = s.m.extract(cont, srv2, 0);
            let srv2_i = s.m.cast(cont, Cast::Bitcast, srv2_f, i32t);
            let sum = s.m.bin(cont, Bin::Add, srv1_i, srv2_i);
            let total = s.m.bin(cont, Bin::Add, sum, c1);
            s.op(
                cont,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[out_uav, zero, iu, total, iu, iu, iu, mask1, align4],
            );
            s.m.terminate(cont, Term::Ret);
            let dxil = census::counting(|| s.finish());
            let c = census::take(&dxil).expect("census recorded");
            (dxil, c)
        };

        let load_idx = census::KINDS.iter().position(|&k| k == "buffer_load").unwrap();
        let (mut dxil_tgsm, c_tgsm) = build_shader(9, true);
        // 1 SLOT_MEMORY load (entry2 reused!) + 1 RawBuffer SRV load (srv2 reused!) = 2.
        assert_eq!(c_tgsm.counts[load_idx], 2, "expected 2 buffer loads with pure + TGSM barrier");

        let (mut dxil_uav_fence, c_uav_fence) = build_shader(11, true);
        // 1 SLOT_MEMORY load (entry2 STILL reused!) + 2 RawBuffer SRV loads (barrier(11) invalidates!) = 3.
        assert_eq!(
            c_uav_fence.counts[load_idx], 3,
            "expected 3 buffer loads when UAV_FENCE_GLOBAL barrier invalidates SRV CSE"
        );

        let (_, c_unmarked) = build_shader(9, false);
        // Without mark_pure, SLOT_FAULTS store breaks CSE for entry2 (2 SLOT_MEMORY + 1 SRV = 3).
        assert_eq!(c_unmarked.counts[load_idx], 3);

        if let Ok(mut val) = Validator::load(Validator::default_path().as_deref()) {
            val.validate(&mut dxil_tgsm)
                .expect("dxil.dll validates pure SLOT_MEMORY + TGSM-barrier SRV CSE shader");
            val.validate(&mut dxil_uav_fence)
                .expect("dxil.dll validates pure SLOT_MEMORY + global-barrier shader");
        }
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn float_phis_promote_across_diamond_and_loop() {
        let Kit {
            mut m,
            b: b0,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let zero_i = m.int_const(i32t, 0);
        let one_i = m.int_const(i32t, 1);
        let three_i = m.int_const(i32t, 3);
        let f1_5 = m.f32(1.5f32.to_bits());
        let f2_0 = m.f32(2.0f32.to_bits());
        let f3_5 = m.f32(3.5f32.to_bits());
        let f4_0 = m.f32(4.0f32.to_bits());
        let thresh = m.f32(12.0f32.to_bits());

        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let join = m.new_block();
        let loop_hdr = m.new_block();
        let exit = m.new_block();

        let raw = m.call(b0, load_input, vec![zero_i, zero_i]);
        let cond = m.cmp(b0, pred::NE, raw, zero_i);
        m.terminate(b0, Term::CondBr(cond, arm_t, arm_f));

        let ft = m.bin(arm_t, Bin::Add, f1_5, f2_0);
        let bt = m.cast(arm_t, Cast::Bitcast, ft, i32t);
        m.terminate(arm_t, Term::Br(join));

        let ff = m.bin(arm_f, Bin::Add, f3_5, f4_0);
        let bf = m.cast(arm_f, Cast::Bitcast, ff, i32t);
        m.terminate(arm_f, Term::Br(join));

        let d_phi = m.phi(join, i32t);
        m.set_phi(d_phi, vec![(bt, arm_t), (bf, arm_f)]);
        let d_f = m.cast(join, Cast::Bitcast, d_phi, f32t);
        m.terminate(join, Term::Br(loop_hdr));

        let l_phi = m.phi(loop_hdr, i32t);
        let cnt = m.phi(loop_hdr, i32t);
        let l_f = m.cast(loop_hdr, Cast::Bitcast, l_phi, f32t);
        let l_next_f = m.bin(loop_hdr, Bin::Add, l_f, d_f);
        let l_next_i = m.cast(loop_hdr, Cast::Bitcast, l_next_f, i32t);
        let cnt_next = m.bin(loop_hdr, Bin::Add, cnt, one_i);
        m.set_phi(l_phi, vec![(zero_i, join), (l_next_i, loop_hdr)]);
        m.set_phi(cnt, vec![(zero_i, join), (cnt_next, loop_hdr)]);
        let loop_cond = m.cmp(loop_hdr, pred::IULT, cnt_next, three_i);
        m.terminate(loop_hdr, Term::CondBr(loop_cond, loop_hdr, exit));

        let res_f = m.cast(exit, Cast::Bitcast, l_phi, f32t);
        let gt = m.cmp(exit, 2, res_f, thresh); // OGT
        let gt_i = m.cast(exit, Cast::ZExt, gt, i32t);
        m.call(exit, writes, vec![zero_i, gt_i]);
        m.terminate(exit, Term::Ret);

        let before0 = run(&m, &[0]);
        let before1 = run(&m, &[1]);
        assert_ne!(before0, before1);

        m.optimise(ALL);

        assert_eq!(m.type_of(d_phi), f32t);
        assert_eq!(m.type_of(l_phi), f32t);
        let bitcasts: usize = m
            .blocks
            .iter()
            .flat_map(|b| b.body.iter())
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(bitcasts, 0, "all surrounding bitcasts should be eliminated");
        assert_eq!(run(&m, &[0]), before0);
        assert_eq!(run(&m, &[1]), before1);
        m.write();
    }

    #[test]
    fn mixed_int_and_float_phi_stays_i32() {
        let Kit {
            mut m,
            b: b0,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let zero_i = m.int_const(i32t, 0);
        let k42 = m.int_const(i32t, 42);
        let f1_5 = m.f32(1.5f32.to_bits());
        let f2_0 = m.f32(2.0f32.to_bits());
        let f1_0 = m.f32(1.0f32.to_bits());

        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let join = m.new_block();

        let raw = m.call(b0, load_input, vec![zero_i, zero_i]);
        let cond = m.cmp(b0, pred::NE, raw, zero_i);
        m.terminate(b0, Term::CondBr(cond, arm_t, arm_f));

        let ft = m.bin(arm_t, Bin::Add, f1_5, f2_0);
        let bt = m.cast(arm_t, Cast::Bitcast, ft, i32t);
        m.terminate(arm_t, Term::Br(join));

        let iv = m.bin(arm_f, Bin::Add, raw, k42);
        m.terminate(arm_f, Term::Br(join));

        let m_phi = m.phi(join, i32t);
        m.set_phi(m_phi, vec![(bt, arm_t), (iv, arm_f)]);
        let m_f = m.cast(join, Cast::Bitcast, m_phi, f32t);
        let gt = m.cmp(join, 2, m_f, f1_0); // OGT
        let gt_i = m.cast(join, Cast::ZExt, gt, i32t);
        m.call(join, writes, vec![zero_i, gt_i]);
        m.terminate(join, Term::Ret);

        let before0 = run(&m, &[0]);
        let before1 = run(&m, &[1]);
        m.optimise(ALL);

        assert_eq!(m.type_of(m_phi), i32t);
        assert_eq!(run(&m, &[0]), before0);
        assert_eq!(run(&m, &[1]), before1);
    }
}
