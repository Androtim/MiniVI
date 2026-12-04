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
//! - [`SIMPLIFY_CFG`]: control-flow simplification (branch inversion, same-target
//!   `CondBr` collapse, single-pred/single-succ block merge, empty guard diamond
//!   to `Select`, safe empty forwarding-block bypass preserving loop critical
//!   edges, and adjacent same-guard / complementary-guard diamond coalescing).
//! - [`LICM`]: loop-invariant code motion over reducible natural loops
//!   (innermost-first), reusing dedicated preheaders or lazily synthesizing one,
//!   strictly respecting `must_exec`-only wave-uniformity for heap handles and
//!   never hoisting non-pure SRVs/textures/LDS/wave ops.
//! - [`INST_COMBINE`]: exact instruction combining, depth-4 known-bits
//!   simplification, `dx.op.binary.i32`/`dx.op.unaryBits.i32` constant and
//!   idempotence folding, and float `Select` + `PHI` web promotion.
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

mod cfg;
mod licm;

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
/// Control-flow simplification (branch inversion, same-target collapse, linear
/// block merge, empty guard diamond to `Select`, safe forwarding-block bypass,
/// and adjacent same-guard / complementary-guard diamond coalescing).
pub const SIMPLIFY_CFG: u32 = 256;
/// Loop-invariant code motion over reducible natural loops (innermost-first).
pub const LICM: u32 = 512;
/// Exact instruction combining, depth-4 known-bits simplification, integer
/// `dx.op.binary.i32`/`dx.op.unaryBits.i32` folds, and float `Select` + `PHI`
/// web promotion.
pub const INST_COMBINE: u32 = 1024;
/// The passes over the module.
pub const MODULE: u32 =
    DEAD | FOLD | REUSE | FACTS | LOADS | DOM_LOADS | SIMPLIFY_CFG | LICM | INST_COMBINE;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST | WIDE;
/// The passes that run when nothing says which: every pass including [`WIDE`],
/// [`DOM_LOADS`], [`SIMPLIFY_CFG`], [`LICM`], and [`INST_COMBINE`] (`2047`;
/// `VICTORY_SHADER_OPT=1279` omits [`SIMPLIFY_CFG`] and [`LICM`],
/// `VICTORY_SHADER_OPT=255` omits [`SIMPLIFY_CFG`], [`LICM`], and
/// [`INST_COMBINE`], `VICTORY_SHADER_OPT=127` also omits [`DOM_LOADS`], and
/// `VICTORY_SHADER_OPT=63` also omits [`WIDE`]).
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

/// The comparison predicate equivalent to `a <p> b` with swapped operands
/// (`b <swap> a`). Never produces `pred::ONE` for any valid non-`ONE` input.
fn swap_pred(p: u8) -> u8 {
    match p {
        0..=15 => {
            let gt = (p & 2) << 1;
            let lt = (p & 4) >> 1;
            (p & 0b1001) | gt | lt
        }
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SGE => pred::SLE,
        pred::SLT => pred::SGT,
        pred::SLE => pred::SGE,
        _ => p,
    }
}

/// Canonical operand order for a comparison (swapping `b < a` along with its
/// predicate direction). Never produces `pred::ONE` for any valid non-`ONE`
/// predicate.
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    if b < a {
        (swap_pred(p), b, a)
    } else {
        (p, a, b)
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// comparisons (by canonical operands) with a known outcome, and integer
/// values known equal to a constant.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
    values: HashMap<V, V>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
    values: Vec<V>,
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
        if passes
            & (FOLD | REUSE | FACTS | LOADS | DOM_LOADS | SIMPLIFY_CFG | LICM | INST_COMBINE)
            != 0
        {
            // Drop dead instructions up front so dead non-bitcast users do not
            // block float-web promotion on iteration 0.
            if passes & DEAD != 0 {
                self.dce_insts();
            }
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..8 {
                let mut changed = false;
                if passes & (FOLD | INST_COMBINE) != 0 {
                    changed |= self.promote_float_webs(passes & INST_COMBINE != 0);
                }
                if passes & (FOLD | REUSE | FACTS | LOADS | DOM_LOADS | INST_COMBINE) != 0 {
                    changed |= self.merge(passes);
                }
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if passes & DEAD != 0 {
                    changed |= self.dce_insts();
                }
                if passes & SIMPLIFY_CFG != 0 {
                    changed |= self.simplify_cfg();
                }
                if passes & LICM != 0 {
                    changed |= self.licm();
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
            // The comparison itself (in canonical order), its opposite, and any
            // integer equality with a constant (`x == k` / `!(x != k)`).
            Op::Cmp(p, a, b) => {
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key)
                    {
                        e.insert(val);
                        learned.compares.push(key);
                    }
                }
                if (p == pred::EQ && holds) || (p == pred::NE && !holds) {
                    let pair = match (a, b) {
                        (V::Inst(_), k) if self.int_k(k).is_some() => Some((a, k)),
                        (k, V::Inst(_)) if self.int_k(k).is_some() => Some((b, k)),
                        _ => None,
                    };
                    if let Some((x, k)) = pair
                        && self.type_of(x) == self.type_of(k)
                    {
                        if let Some((1, kv)) = self.int_k(k) {
                            self.learn(x, kv != 0, facts, learned, depth - 1);
                        } else if let std::collections::hash_map::Entry::Vacant(e) =
                            facts.values.entry(x)
                        {
                            e.insert(k);
                            learned.values.push(x);
                        }
                    }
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

    /// Whether `ty` is DXIL's opaque `"dx.types.Handle"` struct (selects on
    /// handles must not be rewritten by `InstCombine`).
    fn is_handle_ty(&self, ty: Ty) -> bool {
        matches!(
            &self.types[ty.0 as usize],
            TypeDef::Struct(Some(name), _) if name == "dx.types.Handle"
        )
    }

    /// Whether integer values `x` and `y` of width `bits` are bitwise
    /// complements (`y == ~x`).
    fn is_complement(&self, x: V, y: V, bits: u32) -> bool {
        let all = mask(bits);
        if let (Some((_, kx)), Some((_, ky))) = (self.int_k(x), self.int_k(y)) {
            return ((kx ^ ky) & all) == all;
        }
        let is_xor_all = |cand: V, base: V| -> bool {
            let V::Inst(ci) = cand else { return false };
            let Op::Bin(Bin::Xor, u, v) = self.insts[ci as usize].op else {
                return false;
            };
            (u == base && self.int_k(v).is_some_and(|(_, k)| k == all))
                || (v == base && self.int_k(u).is_some_and(|(_, k)| k == all))
        };
        is_xor_all(y, x) || is_xor_all(x, y)
    }

    /// Rewrites instruction `i` (type `i1`) to `!c` without creating new
    /// instructions, preserving the hard guard that `pred::ONE` is never
    /// emitted (so `pred::UEQ` is never inverted to `pred::ONE`).
    fn negate_bool(&mut self, i: u32, c: V, changed: &mut bool) -> Option<V> {
        if let Some((_, k)) = self.int_k(c) {
            return Some(self.bool(k == 0));
        }
        if let V::Inst(ci) = c {
            match self.insts[ci as usize].op {
                Op::Bin(Bin::Xor, a, b) => {
                    if self.int_k(b).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        return Some(a);
                    }
                    if self.int_k(a).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        return Some(b);
                    }
                }
                Op::Cmp(p, a, b)
                    if (0..=15).contains(&p) || (pred::EQ..=pred::SLE).contains(&p) =>
                {
                    let opp = opposite(p);
                    // Hard AMD driver guard: never emit `pred::ONE (6)`.
                    if p != pred::UEQ && opp != pred::ONE {
                        self.insts[i as usize].op = Op::Cmp(opp, a, b);
                        *changed = true;
                        return None;
                    }
                }
                _ => {}
            }
        }
        let one = self.bool(true);
        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, one);
        *changed = true;
        None
    }

    /// Depth-bounded `(known_zero, known_one)` bit analysis for an integer
    /// value `v` of width `bits`. Returned bitmasks are masked to `mask(bits)`
    /// and satisfy `known_zero & known_one == 0`.
    fn known_bits(&self, v: V, bits: u32, depth: u32) -> (u64, u64) {
        let all = mask(bits);
        if let Some((_, k)) = self.int_k(v) {
            return ((!k) & all, k & all);
        }
        let V::Inst(i) = v else { return (0, 0) };
        let Some(next) = depth.checked_sub(1) else {
            return (0, 0);
        };
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(bits) {
            return (0, 0);
        }
        match &inst.op {
            Op::Bin(op, a, b) => match op {
                Bin::And => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    ((za | zb) & all, (oa & ob) & all)
                }
                Bin::Or => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    ((za & zb) & all, (oa | ob) & all)
                }
                Bin::Xor => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    (
                        ((za & zb) | (oa & ob)) & all,
                        ((za & ob) | (oa & zb)) & all,
                    )
                }
                Bin::Add => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    let pa = (!za) & all;
                    let pb = (!zb) & all;
                    let c_min = oa.wrapping_add(ob) ^ oa ^ ob;
                    let c_max = pa.wrapping_add(pb) ^ pa ^ pb;
                    let known = (za | oa) & (zb | ob) & !(c_max ^ c_min) & all;
                    let sum = oa.wrapping_add(ob);
                    (known & !sum, known & sum)
                }
                Bin::Sub => {
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let (zb, ob) = self.known_bits(*b, bits, next);
                    let pa = (!za) & all;
                    let p_nb = (!ob) & all;
                    let c_min = oa.wrapping_add(zb).wrapping_add(1) ^ oa ^ zb;
                    let c_max = pa.wrapping_add(p_nb).wrapping_add(1) ^ pa ^ p_nb;
                    let known = (za | oa) & (zb | ob) & !(c_max ^ c_min) & all;
                    let sum = oa.wrapping_add(zb).wrapping_add(1);
                    (known & !sum, known & sum)
                }
                Bin::Mul => {
                    let (za, _) = self.known_bits(*a, bits, next);
                    let (zb, _) = self.known_bits(*b, bits, next);
                    let tz = (za.trailing_ones().min(bits) + zb.trailing_ones().min(bits)).min(bits);
                    (if tz == 0 { 0 } else { mask(tz) }, 0)
                }
                Bin::Shl => {
                    let Some((_, s)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if s >= u64::from(bits) {
                        return (0, 0);
                    }
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let low = if s == 0 { 0 } else { mask(s as u32) };
                    (((za << s) | low) & all, (oa << s) & all)
                }
                Bin::LShr => {
                    let Some((_, s)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if s >= u64::from(bits) {
                        return (0, 0);
                    }
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let high = if s == 0 {
                        0
                    } else {
                        all & !mask(bits - s as u32)
                    };
                    (((za >> s) | high) & all, (oa >> s) & all)
                }
                Bin::AShr => {
                    let Some((_, s)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if s >= u64::from(bits) {
                        return (0, 0);
                    }
                    let (za, oa) = self.known_bits(*a, bits, next);
                    let sign = 1u64 << (bits - 1);
                    let high = if s == 0 {
                        0
                    } else {
                        all & !mask(bits - s as u32)
                    };
                    let kz = (za >> s) | if za & sign != 0 { high } else { 0 };
                    let ko = (oa >> s) | if oa & sign != 0 { high } else { 0 };
                    (kz & all, ko & all)
                }
                Bin::URem => {
                    let Some((_, k)) = self.int_k(*b) else {
                        return (0, 0);
                    };
                    if k == 0 {
                        (0, 0)
                    } else if k == 1 {
                        (all, 0)
                    } else {
                        let used_bits = 64 - (k - 1).leading_zeros();
                        (all & !mask(used_bits), 0)
                    }
                }
                _ => (0, 0),
            },
            Op::Cast(op, x) => {
                let Some(from_bits) = self.int_bits(self.type_of(*x)) else {
                    return (0, 0);
                };
                match op {
                    Cast::ZExt => {
                        let (zx, ox) = self.known_bits(*x, from_bits, next);
                        let high = all & !mask(from_bits);
                        ((zx | high) & all, ox & all)
                    }
                    Cast::SExt => {
                        let (zx, ox) = self.known_bits(*x, from_bits, next);
                        let sign = 1u64 << (from_bits - 1);
                        let high = all & !mask(from_bits);
                        let kz = zx | if zx & sign != 0 { high } else { 0 };
                        let ko = ox | if ox & sign != 0 { high } else { 0 };
                        (kz & all, ko & all)
                    }
                    Cast::Trunc => {
                        let (zx, ox) = self.known_bits(*x, from_bits, next);
                        (zx & all, ox & all)
                    }
                    _ => (0, 0),
                }
            }
            Op::Select(_, t, f) => {
                let (zt, ot) = self.known_bits(*t, bits, next);
                let (zf, of) = self.known_bits(*f, bits, next);
                ((zt & zf) & all, (ot & of) & all)
            }
            Op::Call(f, args) if bits == 32 => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.unaryBits.i32"
                    && args.len() == 2
                    && self.int_k(args[0]) == Some((32, 31))
                {
                    // `Countbits` is always in `0..=32`.
                    ((!0x3Fu64) & all, 0)
                } else if name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]) == Some((32, 40))
                {
                    // `UMin(a, b)` is bounded above by any constant operand.
                    let k = self
                        .int_k(args[1])
                        .or_else(|| self.int_k(args[2]))
                        .map(|(_, k)| k);
                    match k {
                        Some(0) => (all, 0),
                        Some(k) => {
                            let used_bits = 64 - k.leading_zeros();
                            (all & !mask(used_bits), 0)
                        }
                        None => (0, 0),
                    }
                } else {
                    (0, 0)
                }
            }
            _ => (0, 0),
        }
    }

    /// Maps an `i32` arm that passed the float-arm predicate (a float bitcast,
    /// an `i32` constant, or `undef`) to its bit-identical `f32` value.
    fn map_i32_to_f32_arm(&mut self, f32_ty: Ty, v: V) -> V {
        if let Some(x) = self.float_bitcast_src(f32_ty, v) {
            x
        } else if let V::Const(c) = v {
            match self.consts[c as usize].1 {
                Const::Int(bits) => self.f32(bits as u32),
                Const::Undef => self.undef(f32_ty),
                _ => unreachable!(),
            }
        } else {
            unreachable!()
        }
    }

    /// [`INST_COMBINE`]: constant folding, idempotence, nested-clamp collapse,
    /// and known-bits bounds for `dx.op.binary.i32` (`IMax`/`IMin`/`UMax`/`UMin`)
    /// and `dx.op.unaryBits.i32` (`Countbits`/`FirstbitLo`/`FirstbitHi`/`FirstbitSHi`).
    fn simplify_call(&mut self, i: u32, ty: Ty, changed: &mut bool) -> Option<V> {
        let (f, argc, a0, a1, a2) = match &self.insts[i as usize].op {
            Op::Call(f, args) => match *args.as_slice() {
                [x0, x1] => (*f, 2usize, x0, x1, V::Global(0)),
                [x0, x1, x2] => (*f, 3usize, x0, x1, x2),
                _ => return None,
            },
            _ => return None,
        };
        if self.int_bits(ty) != Some(32) {
            return None;
        }
        let name = self.funcs[f as usize].name.as_str();
        if name == "dx.op.binary.i32"
            && argc == 3
            && let Some((32, code)) = self.int_k(a0)
            && matches!(code, 37..=40)
        {
            let (a, b) = (a1, a2);
            let eval = |x: u32, y: u32| -> u32 {
                match code {
                    37 => (x as i32).max(y as i32) as u32, // IMax
                    38 => (x as i32).min(y as i32) as u32, // IMin
                    39 => x.max(y),                        // UMax
                    _ => x.min(y),                         // UMin (40)
                }
            };
            if a == b {
                return Some(a);
            }
            let ka = self.int_k(a).map(|(_, v)| v as u32);
            let kb = self.int_k(b).map(|(_, v)| v as u32);
            if let (Some(x), Some(y)) = (ka, kb) {
                return Some(self.k(ty, 32, u64::from(eval(x, y))));
            }
            let (ident, absorb) = match code {
                37 => (i32::MIN as u32, i32::MAX as u32),
                38 => (i32::MAX as u32, i32::MIN as u32),
                39 => (0u32, u32::MAX),
                _ => (u32::MAX, 0u32),
            };
            if let Some(x) = ka {
                if x == ident {
                    return Some(b);
                }
                if x == absorb {
                    return Some(a);
                }
            }
            if let Some(y) = kb {
                if y == ident {
                    return Some(a);
                }
                if y == absorb {
                    return Some(b);
                }
            }
            if let Some((var, kv, k)) = match (ka, kb) {
                (Some(k), None) => Some((b, a, k)),
                (None, Some(k)) => Some((a, b, k)),
                _ => None,
            } {
                if matches!(code, 39 | 40) {
                    let (zv, ov) = self.known_bits(var, 32, 4);
                    let vmin = ov as u32;
                    let vmax = (!zv) as u32;
                    if code == 40 {
                        if vmax <= k {
                            return Some(var);
                        }
                        if vmin >= k {
                            return Some(kv);
                        }
                    } else {
                        if vmin >= k {
                            return Some(var);
                        }
                        if vmax <= k {
                            return Some(kv);
                        }
                    }
                }
                // Collapse nested same-op clamps: `op(op(x, k1), k2) -> op(x, eval(k1, k2))`.
                let inner_const = if let V::Inst(inner) = var
                    && let Op::Call(f2, ref args2) = self.insts[inner as usize].op
                    && f2 == f
                    && args2.len() == 3
                    && self.int_k(args2[0]) == Some((32, code))
                {
                    let (x2, y2) = (args2[1], args2[2]);
                    match (self.int_k(x2), self.int_k(y2)) {
                        (Some((32, k1)), None) => Some((y2, k1 as u32)),
                        (None, Some((32, k1))) => Some((x2, k1 as u32)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((orig, k1)) = inner_const {
                    let combined = eval(k1, k);
                    if combined == k1 {
                        return Some(var);
                    }
                    let kc = self.k(ty, 32, u64::from(combined));
                    self.insts[i as usize].op = Op::Call(f, vec![a0, orig, kc]);
                    *changed = true;
                    return None;
                }
            }
            // Idempotent absorption: `op(op(x, y), x) -> op(x, y)`.
            for (inner_v, other) in [(a, b), (b, a)] {
                if let V::Inst(inner) = inner_v
                    && let Op::Call(f2, ref args2) = self.insts[inner as usize].op
                    && f2 == f
                    && args2.len() == 3
                    && self.int_k(args2[0]) == Some((32, code))
                    && (args2[1] == other || args2[2] == other)
                {
                    return Some(inner_v);
                }
            }
            return None;
        }
        if name == "dx.op.unaryBits.i32"
            && argc == 2
            && let Some((32, code)) = self.int_k(a0)
            && let Some((32, x)) = self.int_k(a1)
        {
            let u = x as u32;
            let r = match code {
                31 => u.count_ones(),
                32 => {
                    if u == 0 {
                        u32::MAX
                    } else {
                        u.trailing_zeros()
                    }
                }
                33 => {
                    if u == 0 {
                        u32::MAX
                    } else {
                        u.leading_zeros()
                    }
                }
                34 => {
                    if u == 0 || u == u32::MAX {
                        u32::MAX
                    } else if (u as i32) < 0 {
                        (!u).leading_zeros()
                    } else {
                        u.leading_zeros()
                    }
                }
                _ => return None,
            };
            return Some(self.k(ty, 32, u64::from(r)));
        }
        None
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, passes: u32, changed: &mut bool) -> Option<V> {
        let ic = passes & INST_COMBINE != 0;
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
                if let Some(v) = match (op, ka, kb) {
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
                } {
                    return Some(v);
                }
                if !ic {
                    return None;
                }
                // Core integer identities.
                if matches!(op, Bin::Sub | Bin::Xor) && a == b {
                    return Some(self.k(ty, bits, 0));
                }
                if op == Bin::URem && kb == Some(1) {
                    return Some(self.k(ty, bits, 0));
                }
                // Power-of-2 strength reductions: Mul -> Shl, UDiv -> LShr, URem -> And.
                match (op, ka, kb) {
                    (Bin::Mul, None, Some(k)) if k > 1 && k.is_power_of_two() => {
                        let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, a, s);
                        *changed = true;
                        return None;
                    }
                    (Bin::Mul, Some(k), None) if k > 1 && k.is_power_of_two() => {
                        let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::Shl, b, s);
                        *changed = true;
                        return None;
                    }
                    (Bin::UDiv, _, Some(k)) if k > 1 && k.is_power_of_two() => {
                        let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, a, s);
                        *changed = true;
                        return None;
                    }
                    (Bin::URem, _, Some(k)) if k > 1 && k.is_power_of_two() => {
                        let m = self.k(ty, bits, k - 1);
                        self.insts[i as usize].op = Op::Bin(Bin::And, a, m);
                        *changed = true;
                        return None;
                    }
                    _ => {}
                }
                // `Xor(Cmp(p, ca, cb), 1) -> Cmp(opposite(p), ca, cb)`
                // Hard guard: FORBIDDEN when `p == pred::UEQ (9)` because
                // `opposite(9) == pred::ONE (6)` breaks AMD drivers.
                if op == Bin::Xor
                    && bits == 1
                    && let Some(x) = match (ka, kb) {
                        (None, Some(1)) => Some(a),
                        (Some(1), None) => Some(b),
                        _ => None,
                    }
                    && let V::Inst(ci) = x
                    && let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op
                    && ((0..=15).contains(&p) || (pred::EQ..=pred::SLE).contains(&p))
                {
                    let opp = opposite(p);
                    if p != pred::UEQ && opp != pred::ONE {
                        self.insts[i as usize].op = Op::Cmp(opp, ca, cb);
                        *changed = true;
                        return None;
                    }
                }
                // Constant reassociation for Add, And, Or, Xor (and Add(Sub(y, k1), k2)).
                if matches!(op, Bin::Add | Bin::And | Bin::Or | Bin::Xor)
                    && let Some((V::Inst(xi), k2)) = match (ka, kb) {
                        (None, Some(k)) => Some((a, k)),
                        (Some(k), None) => Some((b, k)),
                        _ => None,
                    }
                {
                    match self.insts[xi as usize].op {
                        Op::Bin(op2, a2, b2) if op2 == op => {
                            let inner = match (self.int_k(a2), self.int_k(b2)) {
                                (None, Some((_, k1))) => Some((a2, k1)),
                                (Some((_, k1)), None) => Some((b2, k1)),
                                _ => None,
                            };
                            if let Some((y, k1)) = inner {
                                let k = match op {
                                    Bin::Add => k1.wrapping_add(k2) & all,
                                    Bin::And => (k1 & k2) & all,
                                    Bin::Or => (k1 | k2) & all,
                                    _ => (k1 ^ k2) & all,
                                };
                                match (op, k) {
                                    (Bin::Add | Bin::Or | Bin::Xor, 0) => return Some(y),
                                    (Bin::And, 0) => return Some(self.k(ty, bits, 0)),
                                    (Bin::And, m) if m == all => return Some(y),
                                    (Bin::Or, m) if m == all => return Some(self.k(ty, bits, all)),
                                    _ => {
                                        let kc = self.k(ty, bits, k);
                                        self.insts[i as usize].op = Op::Bin(op, y, kc);
                                        *changed = true;
                                        return None;
                                    }
                                }
                            }
                        }
                        Op::Bin(Bin::Sub, y, b2) if op == Bin::Add => {
                            if let Some((_, k1)) = self.int_k(b2) {
                                let k = k2.wrapping_sub(k1) & all;
                                if k == 0 {
                                    return Some(y);
                                }
                                let kc = self.k(ty, bits, k);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, y, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                if op == Bin::Sub
                    && let Some(k2) = kb
                    && let V::Inst(xi) = a
                {
                    match self.insts[xi as usize].op {
                        Op::Bin(Bin::Add, a2, b2) => {
                            let inner = match (self.int_k(a2), self.int_k(b2)) {
                                (None, Some((_, k1))) => Some((a2, k1)),
                                (Some((_, k1)), None) => Some((b2, k1)),
                                _ => None,
                            };
                            if let Some((y, k1)) = inner {
                                let k = k1.wrapping_sub(k2) & all;
                                if k == 0 {
                                    return Some(y);
                                }
                                let kc = self.k(ty, bits, k);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, y, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        Op::Bin(Bin::Sub, y, b2) => {
                            if let Some((_, k1)) = self.int_k(b2) {
                                let k = k1.wrapping_add(k2) & all;
                                if k == 0 {
                                    return Some(y);
                                }
                                let kc = self.k(ty, bits, k);
                                self.insts[i as usize].op = Op::Bin(Bin::Sub, y, kc);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                // Shift reassociation (with strict `< bits` overflow guard) and
                // `Shl(And(x, m), s) -> Shl(x, s)` when `(m << s) == (all << s)`.
                if matches!(op, Bin::Shl | Bin::LShr | Bin::AShr)
                    && let Some(s2) = kb
                    && s2 < u64::from(bits)
                    && let V::Inst(ai) = a
                {
                    match self.insts[ai as usize].op {
                        Op::Bin(op2, y, b2) if op2 == op => {
                            if let Some((_, s1)) = self.int_k(b2)
                                && s1 < u64::from(bits)
                            {
                                let sum = s1 + s2;
                                if op == Bin::AShr {
                                    let clamped = sum.min(u64::from(bits - 1));
                                    let kc = self.k(ty, bits, clamped);
                                    self.insts[i as usize].op = Op::Bin(Bin::AShr, y, kc);
                                    *changed = true;
                                    return None;
                                } else if sum >= u64::from(bits) {
                                    // Both shifts were in-bounds; total shift >= width zeroes all bits.
                                    // Never emit a shift amount >= width (UB/poison in DXIL).
                                    return Some(self.k(ty, bits, 0));
                                } else {
                                    let kc = self.k(ty, bits, sum);
                                    self.insts[i as usize].op = Op::Bin(op, y, kc);
                                    *changed = true;
                                    return None;
                                }
                            }
                        }
                        Op::Bin(Bin::And, a2, b2) if op == Bin::Shl => {
                            let inner = match (self.int_k(a2), self.int_k(b2)) {
                                (None, Some((_, m))) => Some((a2, m)),
                                (Some((_, m)), None) => Some((b2, m)),
                                _ => None,
                            };
                            if let Some((x, m)) = inner
                                && ((m << s2) & all) == ((all << s2) & all)
                            {
                                self.insts[i as usize].op = Op::Bin(Bin::Shl, x, b);
                                *changed = true;
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                // `v_bfi_b32` equal-arm `Or(And(m, a), And(~m, a)) -> a`,
                // `Or(m, And(~m, b)) -> Or(m, b)`, and boolean absorption.
                if op == Bin::Or {
                    if let (V::Inst(la), V::Inst(rb)) = (a, b)
                        && let (&Op::Bin(Bin::And, p1, q1), &Op::Bin(Bin::And, p2, q2)) =
                            (&self.insts[la as usize].op, &self.insts[rb as usize].op)
                    {
                        for (m1, v1) in [(p1, q1), (q1, p1)] {
                            for (m2, v2) in [(p2, q2), (q2, p2)] {
                                if v1 == v2 && self.is_complement(m1, m2, bits) {
                                    return Some(v1);
                                }
                            }
                        }
                    }
                    for (other, cand_and) in [(a, b), (b, a)] {
                        if let V::Inst(ai) = cand_and
                            && let Op::Bin(Bin::And, p, q) = self.insts[ai as usize].op
                        {
                            if p == other || q == other {
                                return Some(other);
                            }
                            if self.is_complement(other, p, bits) {
                                self.insts[i as usize].op = Op::Bin(Bin::Or, other, q);
                                *changed = true;
                                return None;
                            }
                            if self.is_complement(other, q, bits) {
                                self.insts[i as usize].op = Op::Bin(Bin::Or, other, p);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                if op == Bin::And {
                    for (other, cand_or) in [(a, b), (b, a)] {
                        if let V::Inst(oi) = cand_or
                            && let Op::Bin(Bin::Or, p, q) = self.insts[oi as usize].op
                            && (p == other || q == other)
                        {
                            return Some(other);
                        }
                    }
                }
                // Depth-4 known-bits simplifications.
                if op == Bin::And
                    && let Some((x, m)) = match (ka, kb) {
                        (None, Some(m)) => Some((a, m)),
                        (Some(m), None) => Some((b, m)),
                        _ => None,
                    }
                {
                    let (zx, ox) = self.known_bits(x, bits, 4);
                    if (m & !zx) & all == 0 {
                        return Some(self.k(ty, bits, 0));
                    }
                    if (m | zx) & all == all {
                        return Some(x);
                    }
                    if ((zx | !m) | (ox & m)) & all == all {
                        return Some(self.k(ty, bits, ox & m));
                    }
                }
                if op == Bin::Or
                    && let Some((x, m)) = match (ka, kb) {
                        (None, Some(m)) => Some((a, m)),
                        (Some(m), None) => Some((b, m)),
                        _ => None,
                    }
                {
                    let (zx, ox) = self.known_bits(x, bits, 4);
                    if (m & !ox) & all == 0 {
                        return Some(x);
                    }
                    if (m | ox) & all == all {
                        return Some(self.k(ty, bits, all));
                    }
                    if ((zx & !m) | (ox | m)) & all == all {
                        return Some(self.k(ty, bits, ox | m));
                    }
                }
                let (kz, ko) = self.known_bits(V::Inst(i), bits, 4);
                if (kz | ko) & all == all {
                    return Some(self.k(ty, bits, ko));
                }
                None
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
                if !ic {
                    return None;
                }
                let op_bits = self.int_bits(self.type_of(a))?;
                let op_all = mask(op_bits);
                // `Cmp(p, Select(c, k1, k2), k)` -> `c` / `!c` / constant (and swapped).
                if let Some((c, ht, hf)) = match (a, self.int_k(a), b, self.int_k(b)) {
                    (V::Inst(s), None, _, Some((bits, k))) => {
                        if let Op::Select(c, t, f) = self.insts[s as usize].op
                            && let (Some((_, k1)), Some((_, k2))) = (self.int_k(t), self.int_k(f))
                        {
                            Some((c, holds(k1, k, bits), holds(k2, k, bits)))
                        } else {
                            None
                        }
                    }
                    (_, Some((bits, k)), V::Inst(s), None) => {
                        if let Op::Select(c, t, f) = self.insts[s as usize].op
                            && let (Some((_, k1)), Some((_, k2))) = (self.int_k(t), self.int_k(f))
                        {
                            Some((c, holds(k, k1, bits), holds(k, k2, bits)))
                        } else {
                            None
                        }
                    }
                    _ => None,
                } {
                    return match (ht, hf) {
                        (true, true) => Some(self.bool(true)),
                        (false, false) => Some(self.bool(false)),
                        (true, false) => Some(c),
                        (false, true) => self.negate_bool(i, c, changed),
                    };
                }
                // `Cmp(EQ/NE, ZExt/SExt(i1), k)` -> `x` / `!x` / constant.
                if matches!(p, pred::EQ | pred::NE)
                    && let Some((V::Inst(z), k)) = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((_, k))) => Some((a, k)),
                        (Some((_, k)), None) => Some((b, k)),
                        _ => None,
                    }
                    && let Op::Cast(cast_op @ (Cast::ZExt | Cast::SExt), x) =
                        self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    let true_val = if cast_op == Cast::ZExt { 1 } else { op_all };
                    let (ht, hf) = if p == pred::EQ {
                        (true_val == k, 0 == k)
                    } else {
                        (true_val != k, 0 != k)
                    };
                    return match (ht, hf) {
                        (true, true) => Some(self.bool(true)),
                        (false, false) => Some(self.bool(false)),
                        (true, false) => Some(x),
                        (false, true) => self.negate_bool(i, x, changed),
                    };
                }
                // Depth-4 known-bits comparison folding (never touches NaN bitmasks,
                // since `(bitcast(f) & 0x7FFF_FFFF)` has `min=0, max=0x7FFF_FFFF`).
                let (za, oa) = self.known_bits(a, op_bits, 4);
                let (zb, ob) = self.known_bits(b, op_bits, 4);
                let disjoint = ((oa & zb) | (za & ob)) & op_all != 0;
                let a_min = oa;
                let a_max = (!za) & op_all;
                let b_min = ob;
                let b_max = (!zb) & op_all;
                let decided = match p {
                    pred::EQ if disjoint => Some(false),
                    pred::NE if disjoint => Some(true),
                    pred::IULT if a_max < b_min => Some(true),
                    pred::IULT if a_min >= b_max => Some(false),
                    pred::IULE if a_max <= b_min => Some(true),
                    pred::IULE if a_min > b_max => Some(false),
                    pred::IUGT if a_min > b_max => Some(true),
                    pred::IUGT if a_max <= b_min => Some(false),
                    pred::IUGE if a_min >= b_max => Some(true),
                    pred::IUGE if a_max < b_min => Some(false),
                    _ => None,
                };
                decided.map(|h| self.bool(h))
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Hard invariant: never rewrite `Select` on `"dx.types.Handle"`.
                let is_handle = self.is_handle_ty(ty);
                let mut inner = false;
                // `Select(xor(c, 1), t, f) -> Select(c, f, t)`.
                if ic
                    && !is_handle
                    && let V::Inst(ci) = c
                    && let Op::Bin(Bin::Xor, xa, xb) = self.insts[ci as usize].op
                {
                    if self.int_k(xb).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        (c, t, f, inner) = (xa, f, t, true);
                    } else if self.int_k(xa).is_some_and(|(bits, k)| bits == 1 && k == 1) {
                        (c, t, f, inner) = (xb, f, t, true);
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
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
                if self.int_bits(ty) == Some(1) {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    if kt == Some(1) && kf == Some(0) {
                        return Some(c);
                    }
                    if ic {
                        if kt == Some(0) && kf == Some(1) {
                            return self.negate_bool(i, c, changed);
                        }
                        // `Select(c, true, b) -> Or(c, b)` and `Select(c, c, b) -> Or(c, b)`.
                        if kt == Some(1) || t == c {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                            *changed = true;
                            return None;
                        }
                        // `Select(c, a, false) -> And(c, a)` and `Select(c, a, c) -> And(c, a)`.
                        if kf == Some(0) || f == c {
                            self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                            *changed = true;
                            return None;
                        }
                    }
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
                        // Peephole: `bitcast(select(c, bitcast(f1)|k1, bitcast(f2)|k2))`
                        // -> `select(c, f1|f32(k1), f2|f32(k2))`.
                        if ic
                            && matches!(self.types[ty.0 as usize], TypeDef::Float)
                            && self.int_bits(from) == Some(32)
                            && let V::Inst(s) = x
                            && let Op::Select(c, t, f) = self.insts[s as usize].op
                        {
                            let is_f32_arm = |v: V| -> bool {
                                self.float_bitcast_src(ty, v).is_some()
                                    || matches!(
                                        v,
                                        V::Const(ci)
                                            if matches!(
                                                self.consts[ci as usize].1,
                                                Const::Int(_) | Const::Undef
                                            )
                                    )
                            };
                            if is_f32_arm(t) && is_f32_arm(f) {
                                let ft = self.map_i32_to_f32_arm(ty, t);
                                let ff = self.map_i32_to_f32_arm(ty, f);
                                if ft == ff {
                                    return Some(ft);
                                }
                                self.insts[i as usize].op = Op::Select(c, ft, ff);
                                *changed = true;
                                return None;
                            }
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
            Op::Call(..) if ic => self.simplify_call(i, ty, changed),
            _ => None,
        }
    }

    /// Promotes `i32` PHI (and, when `include_selects` is set, `i32` `Select`)
    /// webs whose data inputs are `f32 -> i32` bitcasts, `i32` constants/undefs,
    /// or other promoted web nodes — and whose users are solely `i32 -> f32`
    /// bitcasts or other promoted web nodes — directly to `f32`.
    fn promote_float_webs(&mut self, include_selects: bool) -> bool {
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
            if include_selects {
                for &s in &blk.body {
                    let idx = s as usize;
                    if self.int_bits(self.insts[idx].ty) == Some(32)
                        && matches!(self.insts[idx].op, Op::Select(..))
                    {
                        cand[idx] = true;
                        any_cand = true;
                    }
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

        // Greatest fixpoint: eliminate any candidate PHI/Select whose users or
        // data inputs are not float bitcasts, 32-bit int/undef constants, or
        // surviving candidates.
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
                let arm_ok = |v: V| -> bool {
                    self.float_bitcast_src(f32_ty, v).is_some()
                        || matches!(v, V::Inst(src) if cand[src as usize])
                        || matches!(
                            v,
                            V::Const(c) if matches!(self.consts[c as usize].1, Const::Int(_) | Const::Undef)
                        )
                };
                let inputs_ok = match self.insts[i].op {
                    Op::Phi(ref edges) => edges.iter().all(|&(v, _)| arm_ok(v)),
                    Op::Select(_, t, f) => arm_ok(t) && arm_ok(f),
                    _ => false,
                };
                if !inputs_ok {
                    cand[i] = false;
                    eliminated = true;
                }
            }
            if !eliminated {
                break;
            }
        }

        // Only promote webs connected to at least one actual float bitcast
        // (avoids touching pure-int constant/unused PHI/Select cycles).
        let mut witnessed = vec![false; n];
        for i in 0..n {
            if !cand[i] {
                continue;
            }
            let has_float_user = users[i].iter().any(|&u| is_i32_to_float_bitcast(u));
            let has_float_in = match self.insts[i].op {
                Op::Phi(ref edges) => edges
                    .iter()
                    .any(|&(v, _)| self.float_bitcast_src(f32_ty, v).is_some()),
                Op::Select(_, t, f) => {
                    self.float_bitcast_src(f32_ty, t).is_some()
                        || self.float_bitcast_src(f32_ty, f).is_some()
                }
                _ => false,
            };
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
                let mut propagate = |v: V| {
                    if let V::Inst(src) = v {
                        let s = src as usize;
                        if cand[s] && (witnessed[i] ^ witnessed[s]) {
                            witnessed[i] = true;
                            witnessed[s] = true;
                            grew = true;
                        }
                    }
                };
                match self.insts[i].op {
                    Op::Phi(ref edges) => {
                        for &(v, _) in edges {
                            propagate(v);
                        }
                    }
                    Op::Select(_, t, f) => {
                        propagate(t);
                        propagate(f);
                    }
                    _ => {}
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
            match self.insts[i].op {
                Op::Phi(_) => {
                    let Op::Phi(old_edges) =
                        std::mem::replace(&mut self.insts[i].op, Op::Phi(Vec::new()))
                    else {
                        unreachable!();
                    };
                    let mut new_edges = Vec::with_capacity(old_edges.len());
                    for (v, b) in old_edges {
                        let mapped = if matches!(v, V::Inst(src) if cand[src as usize]) {
                            v
                        } else {
                            self.map_i32_to_f32_arm(f32_ty, v)
                        };
                        new_edges.push((mapped, b));
                    }
                    self.insts[i].op = Op::Phi(new_edges);
                }
                Op::Select(c, t, f) => {
                    let ft = if matches!(t, V::Inst(src) if cand[src as usize]) {
                        t
                    } else {
                        self.map_i32_to_f32_arm(f32_ty, t)
                    };
                    let ff = if matches!(f, V::Inst(src) if cand[src as usize]) {
                        f
                    } else {
                        self.map_i32_to_f32_arm(f32_ty, f)
                    };
                    self.insts[i].op = Op::Select(c, ft, ff);
                }
                _ => unreachable!(),
            }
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
            Op::Cmp(p, a, b) => {
                let (p, a, b) = canonical_cmp(*p, *a, *b);
                Key::Cmp(p, a, b)
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => {
                let mut args = args.clone();
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && let Some((32, code)) = self.int_k(args[0])
                    && matches!(code, 37..=40)
                    && args[2] < args[1]
                {
                    args.swap(1, 2);
                }
                Key::Call(*f, args)
            }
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
                    for v in learned.values {
                        facts.values.remove(&v);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one non-back-edge predecessor alone (including loop
            // headers whose other predecessors are back-edges dominated by `b`),
            // by one side of its branch: the condition is that side's, here and
            // in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0 && b != 0 {
                let mut forward = None;
                let mut single_forward = true;
                for &p in &tree.preds[b] {
                    if dominates(&tree.idom, b, p) {
                        continue;
                    }
                    if forward.is_some() {
                        single_forward = false;
                        break;
                    }
                    forward = Some(p);
                }
                if single_forward
                    && let Some(p) = forward
                    && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                    && t != f
                {
                    self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
                }
            }
            let known_val = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => facts.values.get(&v).copied().unwrap_or(v),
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
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let val = known_val(&facts, v);
                    changed |= val != v;
                    val
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & (FOLD | INST_COMBINE) != 0
                    && let Some(v) = self.simplify(i, passes, &mut changed)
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
                let c2 = known_val(&facts, resolve(&repl, c));
                changed |= c2 != c;
                self.blocks[b].term = Some(Term::CondBr(c2, t, f));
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

    /// [`DEAD`]: lightweight intra-loop instruction DCE. Keeps instructions
    /// with an effect, branch conditions, and what they read transitively;
    /// removes the rest from their blocks and empties unreachable blocks.
    /// Returns whether any instruction was removed.
    fn dce_insts(&mut self) -> bool {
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
        let mut removed = false;
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                let before = blk.body.len() + blk.phis.len();
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
                if blk.body.len() + blk.phis.len() != before {
                    removed = true;
                }
            } else if !blk.body.is_empty() || !blk.phis.is_empty() {
                blk.body.clear();
                blk.phis.clear();
                removed = true;
            }
        }
        removed
    }

    /// [`DEAD`]: drops dead instructions plus unused function declarations and
    /// constant tables.
    fn drop_dead(&mut self) {
        self.dce_insts();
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
pub(super) mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    pub(super) struct Kit {
        pub(super) m: Module,
        pub(super) b: usize,
        pub(super) pure: V,
        pub(super) reads: V,
        pub(super) writes: V,
    }

    pub(super) fn kit() -> Kit {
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
        let m_no_cfg = {
            let Diamond {
                k: Kit {
                    mut m, writes, ..
                },
                x,
                y,
                c,
                then,
                other,
                join,
            } = diamond();
            let i32t = m.int(32);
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
            m.optimise(FOLD | FACTS | DEAD);
            assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
            assert_eq!(stores(&m, meet), [[x, x]]);
            assert!(m.blocks[meet].phis.is_empty());
            assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
            let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
                panic!()
            };
            assert_eq!(incoming, &vec![(x, meet), (y, other)]);
            m
        };
        m_no_cfg.write();

        // With `ALL` (including `SIMPLIFY_CFG`), the linear chain `then -> deep -> meet`
        // merges into `then`, and empty forwarding block `other` is bypassed directly
        // from `b -> join`.
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == join));
        assert_eq!(stores(&m, then), [[x, x]]);
        assert!(m.blocks[deep].term.is_none());
        assert!(m.blocks[meet].term.is_none());
        assert!(m.blocks[other].term.is_none());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, then), (y, b)]);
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
    pub(super) fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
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
                SIMPLIFY_CFG,
                LICM,
                SIMPLIFY_CFG | LICM,
                SIMPLIFY_CFG | LICM | DEAD,
                INST_COMBINE,
                INST_COMBINE | DEAD,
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
        let one_i = m.int_const(i32t, 1);
        let k42 = m.int_const(i32t, 42);
        let f1_5 = m.f32(1.5f32.to_bits());
        let f2_0 = m.f32(2.0f32.to_bits());
        let f1_0 = m.f32(1.0f32.to_bits());

        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let join = m.new_block();

        let raw = m.call(b0, load_input, vec![zero_i, zero_i]);
        let raw2 = m.call(b0, load_input, vec![one_i, zero_i]);
        let cond = m.cmp(b0, pred::NE, raw, zero_i);
        m.terminate(b0, Term::CondBr(cond, arm_t, arm_f));

        let ft = m.bin(arm_t, Bin::Add, f1_5, f2_0);
        let bt = m.cast(arm_t, Cast::Bitcast, ft, i32t);
        m.terminate(arm_t, Term::Br(join));

        let iv = m.bin(arm_f, Bin::Add, raw2, k42);
        m.terminate(arm_f, Term::Br(join));

        let m_phi = m.phi(join, i32t);
        m.set_phi(m_phi, vec![(bt, arm_t), (iv, arm_f)]);
        let m_f = m.cast(join, Cast::Bitcast, m_phi, f32t);
        let gt = m.cmp(join, 2, m_f, f1_0); // OGT
        let gt_i = m.cast(join, Cast::ZExt, gt, i32t);
        m.call(join, writes, vec![zero_i, gt_i]);
        m.terminate(join, Term::Ret);

        let before0 = run(&m, &[0, 7]);
        let before1 = run(&m, &[1, 7]);
        m.optimise(ALL);

        assert_eq!(m.type_of(m_phi), i32t);
        assert_eq!(run(&m, &[0, 7]), before0);
        assert_eq!(run(&m, &[1, 7]), before1);
    }

    #[test]
    fn intra_loop_dce_unblocks_float_web_promotion() {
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
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let f1 = m.f32(1.25f32.to_bits());
        let f2 = m.f32(2.5f32.to_bits());

        let arm_t = m.new_block();
        let arm_f = m.new_block();
        let join = m.new_block();

        let raw = m.call(b0, load_input, vec![zero_i, zero_i]);
        let cond = m.cmp(b0, pred::NE, raw, zero_i);
        m.terminate(b0, Term::CondBr(cond, arm_t, arm_f));

        let bt = m.cast(arm_t, Cast::Bitcast, f1, i32t);
        m.terminate(arm_t, Term::Br(join));

        let bf = m.cast(arm_f, Cast::Bitcast, f2, i32t);
        m.terminate(arm_f, Term::Br(join));

        let phi = m.phi(join, i32t);
        m.set_phi(phi, vec![(bt, arm_t), (bf, arm_f)]);
        // Dead non-bitcast user that previously blocked `promote_float_phis`.
        let _dead_int_user = m.bin(join, Bin::Add, phi, one_i);
        let out_f = m.cast(join, Cast::Bitcast, phi, f32t);
        let gt = m.cmp(join, pred::OGT, out_f, f1);
        let gt_i = m.cast(join, Cast::ZExt, gt, i32t);
        m.call(join, writes, vec![zero_i, gt_i]);
        m.terminate(join, Term::Ret);

        let before0 = run(&m, &[0]);
        let before1 = run(&m, &[1]);
        m.optimise(ALL);

        assert_eq!(m.type_of(phi), f32t, "intra-loop DCE must unblock float PHI");
        let bitcasts = m
            .blocks
            .iter()
            .flat_map(|b| b.body.iter())
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, _)))
            .count();
        assert_eq!(bitcasts, 0);
        assert_eq!(run(&m, &[0]), before0);
        assert_eq!(run(&m, &[1]), before1);
        m.write();
    }

    #[test]
    fn float_select_web_promotes_and_preserves_signed_zero_and_nan_bits() {
        let Kit {
            mut m,
            b,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let neg_zero_i = m.i32(0x8000_0000);
        let nan_payload_i = m.i32(0x7FC0_1234);

        let x = m.call(b, load_input, vec![zero_i, zero_i]);
        let y = m.call(b, load_input, vec![one_i, zero_i]);
        let c1 = m.cmp(b, pred::NE, x, zero_i);
        let c2 = m.cmp(b, pred::IUGT, y, one_i);
        let xf = m.cast(b, Cast::Bitcast, x, f32t);
        let sum_f = m.bin(b, Bin::Add, xf, xf);
        let sum_i = m.cast(b, Cast::Bitcast, sum_f, i32t);
        // Chained i32 selects carrying float bits, -0.0, and a NaN payload.
        let s1 = m.select(b, c1, sum_i, neg_zero_i);
        let s2 = m.select(b, c2, s1, nan_payload_i);
        let out_f = m.cast(b, Cast::Bitcast, s2, f32t);
        // Compare and store via a single bitcast only at the store boundary, or
        // test pure float consumer.
        let half = m.f32(0.5f32.to_bits());
        let final_f = m.bin(b, Bin::Add, out_f, half);
        let final_i = m.cast(b, Cast::Bitcast, final_f, i32t);
        m.call(b, writes, vec![zero_i, final_i]);
        m.terminate(b, Term::Ret);

        let before = [
            run(&m, &[0, 0]),
            run(&m, &[0, 5]),
            run(&m, &[0x3F80_0000, 5]),
            run(&m, &[0x8000_0000, 5]),
        ];
        m.optimise(ALL);

        assert_eq!(m.type_of(s1), f32t, "s1 promoted to f32");
        assert_eq!(m.type_of(s2), f32t, "s2 promoted to f32");
        assert_eq!(run(&m, &[0, 0]), before[0]);
        assert_eq!(run(&m, &[0, 5]), before[1]);
        assert_eq!(run(&m, &[0x3F80_0000, 5]), before[2]);
        assert_eq!(run(&m, &[0x8000_0000, 5]), before[3]);
        m.write();
    }

    #[test]
    fn bitcast_select_peephole_fires_even_when_i32_select_has_int_user() {
        let Kit {
            mut m,
            b,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let neg_zero_i = m.i32(0x8000_0000);

        let x = m.call(b, load_input, vec![zero_i, zero_i]);
        let c = m.cmp(b, pred::NE, x, zero_i);
        let f1 = m.cast(b, Cast::Bitcast, x, f32t);
        let f2 = m.bin(b, Bin::Add, f1, f1);
        let b2 = m.cast(b, Cast::Bitcast, f2, i32t);
        // `s` has both a float bitcast user AND a live integer user, so web
        // promotion cannot rewrite `s` itself — the peephole must rewrite `bc`
        // directly to `select(c, f2, -0.0f)`.
        let s = m.select(b, c, b2, neg_zero_i);
        let bc = m.cast(b, Cast::Bitcast, s, f32t);
        let gt = m.cmp(b, pred::OGT, bc, f1);
        let gt_i = m.cast(b, Cast::ZExt, gt, i32t);
        m.call(b, writes, vec![zero_i, s]);
        m.call(b, writes, vec![one_i, gt_i]);
        m.terminate(b, Term::Ret);

        let before0 = run(&m, &[0]);
        let before1 = run(&m, &[0x3F80_0000]);
        m.optimise(ALL);

        let V::Inst(bc_idx) = bc else { unreachable!() };
        assert!(
            matches!(m.insts[bc_idx as usize].op, Op::Select(..)),
            "peephole should turn bitcast(select(...)) into float select"
        );
        assert_eq!(m.type_of(s), i32t, "i32 select kept for integer user");
        assert_eq!(run(&m, &[0]), before0);
        assert_eq!(run(&m, &[0x3F80_0000]), before1);
        m.write();
    }

    #[test]
    fn canonical_cmp_cse_and_never_produces_pred_one() {
        // Exhaustively verify `swap_pred` never produces `pred::ONE (6)` from any
        // valid non-ONE predicate.
        for p in (0..=15u8).chain(pred::EQ..=pred::SLE) {
            if p == pred::ONE {
                continue;
            }
            assert_ne!(swap_pred(p), pred::ONE, "swap_pred({p}) produced pred::ONE");
        }
        let Kit {
            mut m,
            b,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let zero_i = m.i32(0);
        let one_i = m.i32(1);
        let a = m.call(b, load_input, vec![zero_i, zero_i]);
        let bb = m.call(b, load_input, vec![one_i, zero_i]);
        // `a < bb` and `bb > a` must CSE into a single compare.
        let c1 = m.cmp(b, pred::IULT, a, bb);
        let c2 = m.cmp(b, pred::IUGT, bb, a);
        let z1 = m.cast(b, Cast::ZExt, c1, i32t);
        let z2 = m.cast(b, Cast::ZExt, c2, i32t);
        m.call(b, writes, vec![zero_i, z1]);
        m.call(b, writes, vec![one_i, z2]);
        m.terminate(b, Term::Ret);

        let before = [run(&m, &[1, 2]), run(&m, &[5, 2]), run(&m, &[3, 3])];
        m.optimise(REUSE | DEAD);

        let cmps = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Cmp(..)))
            .count();
        assert_eq!(cmps, 1, "swapped comparisons should CSE");
        assert_eq!(run(&m, &[1, 2]), before[0]);
        assert_eq!(run(&m, &[5, 2]), before[1]);
        assert_eq!(run(&m, &[3, 3]), before[2]);
        m.write();
    }

    #[test]
    fn facts_records_int_equality_and_propagates_into_single_entry_loop_header() {
        let Kit {
            mut m,
            b: b0,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let zero = m.i32(0);
        let one = m.i32(1);
        let three = m.i32(3);
        let seven = m.i32(7);

        let hdr = m.new_block();
        let exit = m.new_block();

        let x = m.call(b0, load_input, vec![zero, zero]);
        let eq7 = m.cmp(b0, pred::EQ, x, seven);
        m.terminate(b0, Term::CondBr(eq7, hdr, exit));

        // Loop header has one forward pred (`b0`) and one back-edge (`hdr -> hdr`).
        let cnt = m.phi(hdr, i32t);
        let sum = m.bin(hdr, Bin::Add, x, three); // x == 7 => 10
        let picked = m.select(hdr, eq7, sum, zero); // eq7 == true => 10
        m.call(hdr, writes, vec![cnt, picked]);
        let next = m.bin(hdr, Bin::Add, cnt, one);
        m.set_phi(cnt, vec![(zero, b0), (next, hdr)]);
        let more = m.cmp(hdr, pred::IULT, next, three);
        m.terminate(hdr, Term::CondBr(more, hdr, exit));

        m.terminate(exit, Term::Ret);

        let before7 = run(&m, &[7]);
        let before2 = run(&m, &[2]);
        m.optimise(ALL);

        let selects = m.blocks[hdr]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 0, "loop-entry fact should fold select in loop header");
        // The store's second arg must be constant 10.
        let store_arg = m.blocks[hdr]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(_, args) => Some(args[1]),
                _ => None,
            })
            .unwrap();
        assert_eq!(m.int_k(store_arg), Some((32, 10)));
        assert_eq!(run(&m, &[7]), before7);
        assert_eq!(run(&m, &[2]), before2);
        m.write();
    }

    #[test]
    fn inst_combine_core_integer_and_dxop_folds() {
        let Kit {
            mut m,
            b,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let fty2 = m.func_ty(i32t, vec![i32t, i32t]);
        let fty3 = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty2, Some(Attr::ReadNone), false);
        let bin32 = m.function("dx.op.binary.i32", fty3, Some(Attr::ReadNone), false);
        let ubits = m.function("dx.op.unaryBits.i32", fty2, Some(Attr::ReadNone), false);

        let (k0, k1, k4, k7, k8, k100, k2047) = (
            m.i32(0),
            m.i32(1),
            m.i32(4),
            m.i32(7),
            m.i32(8),
            m.i32(100),
            m.i32(2047),
        );
        let x = m.call(b, load_input, vec![k0, k0]);

        // Sub(x, x) -> 0, Xor(x, x) -> 0
        let sub_self = m.bin(b, Bin::Sub, x, x);
        let xor_self = m.bin(b, Bin::Xor, x, x);
        // Power-of-2 Mul -> Shl, UDiv -> LShr, URem -> And, URem(x, 1) -> 0
        let mul8 = m.bin(b, Bin::Mul, x, k8);
        let div4 = m.bin(b, Bin::UDiv, x, k4);
        let rem8 = m.bin(b, Bin::URem, x, k8);
        let rem1 = m.bin(b, Bin::URem, x, k1);
        // Double clamp UMin(UMin(x, 2047), 100) -> UMin(x, 100)
        let umin_op = m.i32(40);
        let imin_op = m.i32(38);
        let c1 = m.call(b, bin32, vec![umin_op, x, k2047]);
        let c2 = m.call(b, bin32, vec![umin_op, c1, k100]);
        // Idempotent UMin(x, x) -> x, const-fold IMin(-5, 3) -> -5
        let idemp = m.call(b, bin32, vec![umin_op, x, x]);
        let neg5 = m.i32((-5i32) as u32);
        let k3 = m.i32(3);
        let imin_const = m.call(b, bin32, vec![imin_op, neg5, k3]);
        // Known-bits UMin(And(x, 7), 2047) -> And(x, 7)
        let masked = m.bin(b, Bin::And, x, k7);
        let redundant_clamp = m.call(b, bin32, vec![umin_op, masked, k2047]);
        // dx.op.unaryBits.i32 constant folding (31..=34)
        let (op31, op32, op33, op34) = (m.i32(31), m.i32(32), m.i32(33), m.i32(34));
        let (v_cnt, v_lo, v_hi, v_neg2, v_all1) = (
            m.i32(0x00F0_0005),
            m.i32(0x0000_0040),
            m.i32(0x0000_0001),
            m.i32(0xFFFF_FFFE),
            m.i32(u32::MAX),
        );
        let cntbits = m.call(b, ubits, vec![op31, v_cnt]); // 6
        let fblo = m.call(b, ubits, vec![op32, v_lo]); // 6
        let fblo0 = m.call(b, ubits, vec![op32, k0]); // -1
        let fbhi = m.call(b, ubits, vec![op33, v_hi]); // 31
        let fbshi_neg = m.call(b, ubits, vec![op34, v_neg2]); // 31
        let fbshi_all1 = m.call(b, ubits, vec![op34, v_all1]); // -1

        for (slot, v) in [
            sub_self,
            xor_self,
            mul8,
            div4,
            rem8,
            rem1,
            c2,
            idemp,
            imin_const,
            redundant_clamp,
            cntbits,
            fblo,
            fblo0,
            fbhi,
            fbshi_neg,
            fbshi_all1,
        ]
        .into_iter()
        .enumerate()
        {
            let at = m.i32(slot as u32);
            m.call(b, writes, vec![at, v]);
        }
        m.terminate(b, Term::Ret);
        m.optimise(ALL);

        let stored: Vec<V> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => {
                    Some(args[1])
                }
                _ => None,
            })
            .collect();
        assert_eq!(m.int_k(stored[0]), Some((32, 0)), "Sub(x, x) -> 0");
        assert_eq!(m.int_k(stored[1]), Some((32, 0)), "Xor(x, x) -> 0");
        assert!(
            matches!(stored[2], V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, _, _))),
            "Mul(x, 8) -> Shl(x, 3)"
        );
        assert!(
            matches!(stored[3], V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::LShr, _, _))),
            "UDiv(x, 4) -> LShr(x, 2)"
        );
        assert!(
            matches!(stored[4], V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::And, _, _))),
            "URem(x, 8) -> And(x, 7)"
        );
        assert_eq!(m.int_k(stored[5]), Some((32, 0)), "URem(x, 1) -> 0");
        // Only ONE UMin call should remain (c2 collapsed to UMin(x, 100), redundant_clamp gone).
        let umin_calls = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.binary.i32"))
            .count();
        assert_eq!(umin_calls, 1, "double clamp and redundant clamp collapsed");
        assert_eq!(stored[7], x, "UMin(x, x) -> x");
        assert_eq!(m.int_k(stored[8]), Some((32, u64::from((-5i32) as u32))));
        assert_eq!(stored[9], stored[4], "UMin(x & 7, 2047) -> x & 7");
        assert_eq!(m.int_k(stored[10]), Some((32, 6)));
        assert_eq!(m.int_k(stored[11]), Some((32, 6)));
        assert_eq!(m.int_k(stored[12]), Some((32, u64::from(u32::MAX))));
        assert_eq!(m.int_k(stored[13]), Some((32, 31)));
        assert_eq!(m.int_k(stored[14]), Some((32, 31)));
        assert_eq!(m.int_k(stored[15]), Some((32, u64::from(u32::MAX))));
        m.write();
    }

    #[test]
    fn inst_combine_bool_select_cmp_and_ueq_never_becomes_pred_one() {
        let Kit {
            mut m,
            b,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let (k0, k1, k5, k9) = (m.i32(0), m.i32(1), m.i32(5), m.i32(9));
        let (tr, fa) = (m.bool(true), m.bool(false));

        let x = m.call(b, load_input, vec![k0, k0]);
        let y = m.call(b, load_input, vec![k1, k0]);
        let fx = m.cast(b, Cast::Bitcast, x, f32t);
        let fy = m.cast(b, Cast::Bitcast, y, f32t);

        // 1. Xor(Cmp(IULT, x, y), 1) -> Cmp(IUGE, x, y)
        let lt = m.cmp(b, pred::IULT, x, y);
        let not_lt = m.bin(b, Bin::Xor, lt, tr);
        // 2. HARD GUARD: Xor(Cmp(UEQ, fx, fy), 1) MUST NEVER produce pred::ONE (6)!
        let ueq = m.cmp(b, pred::UEQ, fx, fy);
        let not_ueq = m.bin(b, Bin::Xor, ueq, tr);
        // Also via Select/Cmp negation path!
        let sel_ueq = m.select(b, ueq, k1, k0);
        let eq0_sel_ueq = m.cmp(b, pred::EQ, sel_ueq, k0);
        // 3. Select(xor(c, 1), k5, k9) -> Select(c, k9, k5)
        let c = m.cmp(b, pred::EQ, x, k5);
        let nc = m.bin(b, Bin::Xor, c, tr);
        let sel_inv = m.select(b, nc, k5, k9);
        // 4. i1 Select(c, true, b) -> Or, Select(c, a, false) -> And
        let d = m.cmp(b, pred::NE, y, k0);
        let sel_or = m.select(b, c, tr, d);
        let sel_and = m.select(b, c, d, fa);
        // 5. Cmp(EQ, Select(c, k5, k9), k5) -> c, Cmp(NE, Select(c, k5, k9), k5) -> !c
        let sel_k = m.select(b, c, k5, k9);
        let cmp_sel_eq = m.cmp(b, pred::EQ, sel_k, k5);
        let cmp_sel_ne = m.cmp(b, pred::NE, sel_k, k5);
        // 6. Cmp(EQ, ZExt(d), 0) -> !d
        let zd = m.cast(b, Cast::ZExt, d, i32t);
        let zeq0 = m.cmp(b, pred::EQ, zd, k0);
        // 7. Xor(Xor(x, 0xFF), 0x0F) -> Xor(x, 0xF0)
        let (kff, k0f) = (m.i32(0xFF), m.i32(0x0F));
        let x1 = m.bin(b, Bin::Xor, x, kff);
        let x2 = m.bin(b, Bin::Xor, x1, k0f);

        let vals = [
            m.cast(b, Cast::ZExt, not_lt, i32t),
            m.cast(b, Cast::ZExt, not_ueq, i32t),
            m.cast(b, Cast::ZExt, eq0_sel_ueq, i32t),
            sel_inv,
            m.cast(b, Cast::ZExt, sel_or, i32t),
            m.cast(b, Cast::ZExt, sel_and, i32t),
            m.cast(b, Cast::ZExt, cmp_sel_eq, i32t),
            m.cast(b, Cast::ZExt, cmp_sel_ne, i32t),
            m.cast(b, Cast::ZExt, zeq0, i32t),
            x2,
        ];
        for (slot, v) in vals.into_iter().enumerate() {
            let at = m.i32(slot as u32);
            m.call(b, writes, vec![at, v]);
        }
        m.terminate(b, Term::Ret);

        let before = [
            run(&m, &[5, 0]),
            run(&m, &[3, 7]),
            run(&m, &[0x7FC0_0000, 0x3F80_0000]),
        ];
        m.optimise(ALL);

        // HARD GUARD ASSERTION: ZERO instructions may have `pred::ONE (6)`.
        for &i in &m.blocks[b].body {
            if let Op::Cmp(p, _, _) = m.insts[i as usize].op {
                assert_ne!(p, pred::ONE, "InstCombine must NEVER emit pred::ONE (6)");
            }
        }
        // `not_lt` inverted to `Cmp(IUGE, x, y)`.
        let V::Inst(not_lt_i) = not_lt else { unreachable!() };
        assert!(matches!(m.insts[not_lt_i as usize].op, Op::Cmp(pred::IUGE, _, _)));
        // `sel_or` -> Or, `sel_and` -> And.
        let V::Inst(sel_or_i) = sel_or else { unreachable!() };
        let V::Inst(sel_and_i) = sel_and else { unreachable!() };
        assert!(matches!(m.insts[sel_or_i as usize].op, Op::Bin(Bin::Or, _, _)));
        assert!(matches!(m.insts[sel_and_i as usize].op, Op::Bin(Bin::And, _, _)));
        // `x2` -> Xor(x, 0xF0).
        let V::Inst(x2_i) = x2 else { unreachable!() };
        assert!(matches!(
            m.insts[x2_i as usize].op,
            Op::Bin(Bin::Xor, a, k) if a == x && m.int_k(k) == Some((32, 0xF0))
        ));
        assert_eq!(run(&m, &[5, 0]), before[0]);
        assert_eq!(run(&m, &[3, 7]), before[1]);
        assert_eq!(run(&m, &[0x7FC0_0000, 0x3F80_0000]), before[2]);
        m.write();
    }

    #[test]
    fn inst_combine_shift_overflow_guard_bfe_bfi_and_cbuffer_known_bits() {
        let Kit {
            mut m,
            b,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let cbuf_ty = m.named_struct("dx.types.CBufRet.i32", vec![i32t, i32t, i32t, i32t]);
        let cbuf_fn_ty = m.func_ty(cbuf_ty, vec![i32t, i32t]);
        let cbuf_load =
            m.function("dx.op.cbufferLoadLegacy.i32", cbuf_fn_ty, Some(Attr::ReadOnly), false);

        let (k0, k1, k2, k3, k4, k8, k16, k20, k24) = (
            m.i32(0),
            m.i32(1),
            m.i32(2),
            m.i32(3),
            m.i32(4),
            m.i32(8),
            m.i32(16),
            m.i32(20),
            m.i32(24),
        );
        let (kff, k7f, kall) = (m.i32(0xFF), m.i32(0x7F), m.i32(u32::MAX));
        let x = m.call(b, load_input, vec![k0, k0]);
        let y = m.call(b, load_input, vec![k1, k0]);

        // 1. Shift reassociation in-bounds: (x << 2) << 3 -> x << 5
        let shl2 = m.bin(b, Bin::Shl, x, k2);
        let shl_ok = m.bin(b, Bin::Shl, shl2, k3);
        // 2. Shift overflow guard: (x << 20) << 20 -> 0 (NEVER x << 40!)
        let shl20 = m.bin(b, Bin::Shl, x, k20);
        let shl_ovf = m.bin(b, Bin::Shl, shl20, k20);
        let lshr20 = m.bin(b, Bin::LShr, x, k20);
        let lshr_ovf = m.bin(b, Bin::LShr, lshr20, k16);
        // 3. Signed bfe: Shl(And(x, 0xFF), 24) -> Shl(x, 24), but 0x7F keeps And.
        let and_ff = m.bin(b, Bin::And, x, kff);
        let bfe_drop = m.bin(b, Bin::Shl, and_ff, k24);
        let and_7f = m.bin(b, Bin::And, x, k7f);
        let bfe_keep = m.bin(b, Bin::Shl, and_7f, k24);
        // 4. v_bfi_b32 equal-arm: Or(And(m, a), And(~m, a)) -> a
        let not_y = m.bin(b, Bin::Xor, y, kall);
        let bfi_l = m.bin(b, Bin::And, y, x);
        let bfi_r = m.bin(b, Bin::And, not_y, x);
        let bfi_eq = m.bin(b, Bin::Or, bfi_l, bfi_r);
        // 5. cbuffer_dword 3-Cmp + 3-Select tree with a = (x << 4) + 8 -> Extract(r, 2)
        let x_shl4 = m.bin(b, Bin::Shl, x, k4);
        let addr = m.bin(b, Bin::Add, x_shl4, k8);
        let ri = m.bin(b, Bin::LShr, addr, k4);
        let r = m.call(b, cbuf_load, vec![k0, ri]);
        let comp_shr = m.bin(b, Bin::LShr, addr, k2);
        let comp = m.bin(b, Bin::And, comp_shr, k3);
        let mut cbuf_val = m.extract(b, r, 0);
        let mut ex2 = cbuf_val;
        for j in 1..4u32 {
            let e = m.extract(b, r, j);
            if j == 2 {
                ex2 = e;
            }
            let jc = m.i32(j);
            let is = m.cmp(b, pred::EQ, comp, jc);
            cbuf_val = m.select(b, is, e, cbuf_val);
        }

        for (slot, v) in [shl_ok, shl_ovf, lshr_ovf, bfe_drop, bfe_keep, bfi_eq, cbuf_val]
            .into_iter()
            .enumerate()
        {
            let at = m.i32(slot as u32);
            m.call(b, writes, vec![at, v]);
        }
        m.terminate(b, Term::Ret);
        m.optimise(ALL);

        let stored: Vec<V> = m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "dx.op.bufferStore.i32" => {
                    Some(args[1])
                }
                _ => None,
            })
            .collect();
        // No shift may ever have shift amount >= 32.
        for &i in &m.blocks[b].body {
            if let Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, s) = m.insts[i as usize].op
                && let Some((_, k)) = m.int_k(s)
            {
                assert!(k < 32, "shift amount {k} >= width 32 emitted");
            }
        }
        assert!(matches!(
            stored[0],
            V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, v, s) if v == x && m.int_k(s) == Some((32, 5)))
        ));
        assert_eq!(m.int_k(stored[1]), Some((32, 0)), "(x << 20) << 20 -> 0");
        assert_eq!(m.int_k(stored[2]), Some((32, 0)), "(x >> 20) >> 16 -> 0");
        assert!(matches!(
            stored[3],
            V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, v, s) if v == x && m.int_k(s) == Some((32, 24)))
        ));
        // bfe_keep must still shift the masked value, not `x`.
        assert!(matches!(
            stored[4],
            V::Inst(i) if matches!(m.insts[i as usize].op, Op::Bin(Bin::Shl, v, _) if v != x)
        ));
        assert_eq!(stored[5], x, "Or(And(m, x), And(~m, x)) -> x");
        assert_eq!(stored[6], ex2, "cbuffer_dword tree must collapse to Extract(r, 2)");
        let selects = m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..)))
            .count();
        assert_eq!(selects, 0, "all 3 cbuffer_dword selects eliminated");
        m.write();
    }

    #[test]
    fn hard_do_not_touch_invariants_preserved() {
        let Kit {
            mut m,
            b,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let f32t = m.float();
        let i8t = m.int(8);
        let i8p = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![i8p]);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let h_fn_ty = m.func_ty(handle_ty, vec![i32t]);
        let h_use_ty = m.func_ty(i32t, vec![handle_ty]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let make_h = m.function("dx.op.createHandleFromHeap", h_fn_ty, Some(Attr::ReadNone), false);
        let use_h = m.function("dx.op.rawBufferLoad.i32", h_use_ty, Some(Attr::ReadOnly), false);

        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let (abs_mask, inf_bits) = (m.i32(0x7FFF_FFFF), m.i32(0x7F80_0000));
        let (f_one, f_below_one) = (m.f32(1.0f32.to_bits()), m.f32(0x3F7F_FFFF));
        let tr = m.bool(true);
        let raw = m.call(b, load_input, vec![k0, k0]);
        let f = m.cast(b, Cast::Bitcast, raw, f32t);

        // 1. Integer NaN bitmask: `(bitcast(f) & 0x7FFF_FFFF) > 0x7F80_0000`
        //    must stay integer IUGT (never folded to `fcmp uno`).
        let bits = m.cast(b, Cast::Bitcast, f, i32t);
        let abs = m.bin(b, Bin::And, bits, abs_mask);
        let is_nan = m.cmp(b, pred::IUGT, abs, inf_bits);

        // 2. `fract` select: `over = fcmp oge f, 1.0; select(over, 0x3F7F_FFFF, f)`
        //    must stay `fcmp oge` + `select` (never folded to FMin).
        let over = m.cmp(b, pred::OGE, f, f_one);
        let fract_sel = m.select(b, over, f_below_one, f);

        // 3. `Select` on `"dx.types.Handle"` with inverted condition must not be rewritten.
        let h1 = m.call(b, make_h, vec![k0]);
        let h2 = m.call(b, make_h, vec![k1]);
        let c = m.cmp(b, pred::NE, raw, k0);
        let nc = m.bin(b, Bin::Xor, c, tr);
        let hsel = m.select(b, nc, h1, h2);
        let hval = m.call(b, use_h, vec![hsel]);

        let nan_i = m.cast(b, Cast::ZExt, is_nan, i32t);
        let fr_i = m.cast(b, Cast::Bitcast, fract_sel, i32t);
        m.call(b, writes, vec![k0, nan_i]);
        m.call(b, writes, vec![k1, fr_i]);
        m.call(b, writes, vec![k2, hval]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);

        let V::Inst(is_nan_i) = is_nan else { unreachable!() };
        assert!(
            matches!(m.insts[is_nan_i as usize].op, Op::Cmp(pred::IUGT, _, _)),
            "NaN bitmask must remain integer IUGT"
        );
        let V::Inst(fract_i) = fract_sel else { unreachable!() };
        assert!(
            matches!(m.insts[fract_i as usize].op, Op::Select(..)),
            "fract select must remain Select, never FMin"
        );
        let V::Inst(hsel_i) = hsel else { unreachable!() };
        assert!(
            matches!(m.insts[hsel_i as usize].op, Op::Select(cond, a, b_) if cond == nc && a == h1 && b_ == h2),
            "Select on dx.types.Handle must not be modified"
        );
        m.write();
    }

    #[test]
    fn facts_does_not_substitute_float_equality_or_irreducible_loop() {
        // 1. Float `OEQ(fx, +0.0)` must NOT replace `fx` with `+0.0` (would lose `-0.0` sign bit).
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
        let k0 = m.i32(0);
        let pos_zero = m.f32(0);
        let then_b = m.new_block();
        let exit_b = m.new_block();

        let raw = m.call(b0, load_input, vec![k0, k0]);
        let fx = m.cast(b0, Cast::Bitcast, raw, f32t);
        let is_zero = m.cmp(b0, pred::OEQ, fx, pos_zero);
        m.terminate(b0, Term::CondBr(is_zero, then_b, exit_b));

        let bits = m.cast(then_b, Cast::Bitcast, fx, i32t);
        m.call(then_b, writes, vec![k0, bits]);
        m.terminate(then_b, Term::Br(exit_b));
        m.terminate(exit_b, Term::Ret);

        let before_neg0 = run(&m, &[0x8000_0000]);
        m.optimise(ALL);
        assert_eq!(
            run(&m, &[0x8000_0000]),
            before_neg0,
            "float OEQ(x, +0.0) must preserve -0.0 sign bit"
        );
        m.write();

        // 2. Irreducible 2-entry loop: neither header has a unique non-dominated pred,
        //    so FACTS must not assume `c == true` inside `h1`.
        let Kit {
            mut m,
            b: b0,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let load_input = m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let (k0, k1, k2) = (m.i32(0), m.i32(1), m.i32(2));
        let h1 = m.new_block();
        let h2 = m.new_block();
        let exit = m.new_block();

        let x = m.call(b0, load_input, vec![k0, k0]);
        let c = m.cmp(b0, pred::NE, x, k0);
        m.terminate(b0, Term::CondBr(c, h1, h2));

        // h1 is entered from b0 (c=true) AND from h2 (c=false!).
        let cnt1 = m.phi(h1, i32t);
        let sel1 = m.select(h1, c, k1, k2);
        m.call(h1, writes, vec![cnt1, sel1]);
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

        let before0 = run(&m, &[0]);
        let before1 = run(&m, &[1]);
        m.optimise(ALL);
        assert_eq!(run(&m, &[0]), before0, "irreducible loop entry 0 preserved");
        assert_eq!(run(&m, &[1]), before1, "irreducible loop entry 1 preserved");
        m.write();
    }
}
