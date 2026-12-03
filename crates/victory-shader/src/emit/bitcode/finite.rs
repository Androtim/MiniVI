//! Conservative finite-data analysis for DXIL bitcode values (`VICTORY_LEGACY_MUL=data`).
//!
//! Determines whether an `f32` value is provably finite across all possible
//! runtime inputs (finite constants, integer-to-float conversions, saturated or
//! constant-clamped results, and non-overflowing arithmetic/control-flow
//! combinations thereof). Texture/buffer/CBV extracts, arbitrary `i32 -> f32`
//! bitcasts, non-constant `LegacyF16ToF32`, pointer loads, and shader inputs are
//! treated as potentially non-finite so `legacy_mul` preserves `0 * Inf/NaN = 0`
//! guards.

use std::collections::HashMap;

use super::{Bin, Cast, Module, Op, TypeDef, V};

#[derive(Clone, Copy)]
struct Reach {
    /// Upper bound on `log2(|v|)` over non-cyclic paths (`NEG_INFINITY` if only cyclic).
    bound: f32,
    /// Smallest open-stack index of an unresolved non-growing cycle this depends on.
    cycle: Option<usize>,
}

impl Reach {
    fn finite(bound: f32) -> Self {
        Self { bound, cycle: None }
    }

    fn join(self, other: Self) -> Self {
        let cycle = match (self.cycle, other.cycle) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        Self {
            bound: self.bound.max(other.bound),
            cycle,
        }
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum Key {
    Float(u32),
    Bits(u32),
}

struct State {
    memo: HashMap<Key, Option<f32>>,
    open: Vec<(Key, u32)>,
    growth: u32,
}

fn const_bound(k: f32) -> Option<f32> {
    k.is_finite().then(|| k.abs().max(1e-30).log2().ceil())
}

fn held(b: f32) -> Option<f32> {
    (b < 126.0).then_some(b)
}

impl Module {
    /// Whether `v` is provably finite across all runtime inputs.
    pub(crate) fn finite_data(&self, v: V) -> bool {
        let mut st = State {
            memo: HashMap::new(),
            open: Vec::new(),
            growth: 0,
        };
        self.finite_float(v, 64, &mut st)
            .is_some_and(|r| r.cycle.is_none() && r.bound.is_finite())
    }

    fn is_float_ty(&self, v: V) -> bool {
        self.types[self.type_of(v).0 as usize] == TypeDef::Float
    }

    fn is_i32_ty(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], TypeDef::Int(32))
    }

    fn unwrap_float_bitcasts(&self, mut v: V) -> V {
        for _ in 0..8 {
            let V::Inst(i) = v else { break };
            let Op::Cast(Cast::Bitcast, x) = self.insts[i as usize].op else {
                break;
            };
            if self.is_float_ty(x) {
                v = x;
                continue;
            }
            if self.is_i32_ty(x)
                && let V::Inst(j) = x
                && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                && self.is_float_ty(y)
            {
                v = y;
                continue;
            }
            break;
        }
        v
    }

    /// Recognizes `FMin(FMax(x, k1), k2)` and `FMax(FMin(x, k2), k1)` with two
    /// finite float constants `k1`, `k2`, which always yields a finite value in
    /// `[min(k1, k2), max(k1, k2)]` even if `x` is `±Inf` or `NaN`.
    fn clamp_bound(&self, code: u64, a: V, b: V) -> Option<f32> {
        let other = if code == 35 { 36 } else { 35 };
        let (inner, k_outer) = if self.float_k(b).is_some() {
            (a, b)
        } else if self.float_k(a).is_some() {
            (b, a)
        } else {
            return None;
        };
        let b_outer = const_bound(self.float_k(k_outer)?)?;
        let V::Inst(j) = self.unwrap_float_bitcasts(inner) else {
            return None;
        };
        let Op::Call(_, args) = &self.insts[j as usize].op else {
            return None;
        };
        let (_, inner_code) = self.int_k(*args.first()?)?;
        if inner_code != other || args.len() != 3 {
            return None;
        }
        let k_inner = args[1..]
            .iter()
            .find_map(|&x| self.float_k(x).and_then(const_bound))?;
        Some(b_outer.max(k_inner))
    }

    fn resolve_inst(
        &self,
        key: Key,
        is_phi: bool,
        depth: u32,
        st: &mut State,
        eval: impl FnOnce(u32, &mut State) -> Option<Reach>,
    ) -> Option<Reach> {
        if let Some(cached) = st.memo.get(&key) {
            return (*cached).map(Reach::finite);
        }
        if let Some((idx, &(_, entry_growth))) = st.open.iter().enumerate().find(|&(_, &(k, _))| k == key) {
            return (st.growth == entry_growth).then_some(Reach {
                bound: f32::NEG_INFINITY,
                cycle: Some(idx),
            });
        }
        let depth = depth.checked_sub(1)?;
        let my_idx = st.open.len();
        st.open.push((key, st.growth));
        let mut res = eval(depth, st);
        st.open.pop();
        if is_phi
            && let Some(r) = &mut res
            && r.cycle == Some(my_idx)
        {
            if r.bound.is_finite() {
                r.cycle = None;
            } else {
                res = None;
            }
        }
        match res {
            None if st.open.is_empty() => {
                st.memo.insert(key, None);
            }
            Some(r) if r.cycle.is_none() => {
                st.memo.insert(key, Some(r.bound));
            }
            _ => {}
        }
        res
    }

    fn join_phi(
        ins: &[(V, usize)],
        st: &mut State,
        mut eval: impl FnMut(V, &mut State) -> Option<Reach>,
    ) -> Option<Reach> {
        let mut acc: Option<Reach> = None;
        for &(x, _) in ins {
            let r = eval(x, st)?;
            acc = Some(acc.map_or(r, |prev| prev.join(r)));
        }
        acc
    }

    fn eval_bitcast(&self, x: V, depth: u32, st: &mut State) -> Option<Reach> {
        if self.is_float_ty(x) {
            self.finite_float(x, depth, st)
        } else if self.is_i32_ty(x) {
            self.finite_f32_bits(x, depth, st)
        } else {
            None
        }
    }

    fn finite_float(&self, v: V, depth: u32, st: &mut State) -> Option<Reach> {
        if let Some(k) = self.float_k(v) {
            return const_bound(k).map(Reach::finite);
        }
        let V::Inst(i) = v else {
            return None;
        };
        if !self.is_float_ty(v) {
            return None;
        }
        let op = &self.insts[i as usize].op;
        self.resolve_inst(Key::Float(i), matches!(op, Op::Phi(_)), depth, st, |depth, st| match op {
            Op::Bin(Bin::Add | Bin::Sub, a, b) => {
                st.growth += 1;
                let pair = self
                    .finite_float(*a, depth, st)
                    .zip(self.finite_float(*b, depth, st));
                st.growth -= 1;
                let (ra, rb) = pair?;
                held(ra.bound.max(rb.bound) + 1.0).map(Reach::finite)
            }
            Op::Bin(Bin::Mul, a, b) => {
                st.growth += 1;
                let pair = self
                    .finite_float(*a, depth, st)
                    .zip(self.finite_float(*b, depth, st));
                st.growth -= 1;
                let (ra, rb) = pair?;
                held(ra.bound + rb.bound).map(Reach::finite)
            }
            Op::Cast(Cast::UiToFp | Cast::SiToFp, x) => {
                let bits = match self.types[self.type_of(*x).0 as usize] {
                    TypeDef::Int(bits) => bits.min(64),
                    _ => 64,
                };
                Some(Reach::finite(bits as f32))
            }
            Op::Cast(Cast::Bitcast, x) => self.eval_bitcast(*x, depth, st),
            Op::Select(_, a, b) => Some(
                self.finite_float(*a, depth, st)?
                    .join(self.finite_float(*b, depth, st)?),
            ),
            Op::Phi(ins) => Self::join_phi(ins, st, |x, st| self.finite_float(x, depth, st)),
            Op::Call(_, args) => self.finite_call(v, args, depth, st),
            _ => None,
        })
    }

    fn finite_call(&self, v: V, args: &[V], depth: u32, st: &mut State) -> Option<Reach> {
        match self.int_k(args.first().copied().unwrap_or(v)).map(|(_, c)| c) {
            // Saturate(7): clamps to [0, 1] (and flushes NaN to 0 in D3D).
            Some(7) if args.len() >= 2 => Some(Reach::finite(0.0)),
            // FAbs(6)
            Some(6) if args.len() >= 2 => self.finite_float(args[1], depth, st),
            // Cos(12), Sin(13), Frc(22): bounded in [-1, 1] only when input is finite.
            Some(12 | 13 | 22) if args.len() >= 2 => {
                let r = self.finite_float(args[1], depth, st)?;
                Some(Reach {
                    bound: 0.0,
                    cycle: r.cycle,
                })
            }
            // Round*(26..=29): rounding finite values never exceeds 2^max(bound, 0).
            Some(26..=29) if args.len() >= 2 => {
                st.growth += 1;
                let r = self.finite_float(args[1], depth, st);
                st.growth -= 1;
                let r = r?;
                Some(Reach::finite(r.bound.max(0.0)))
            }
            // FMax(35), FMin(36): bounded when both inputs are finite or constant-clamped.
            Some(code @ (35 | 36)) if args.len() == 3 => {
                if let Some(b) = self.clamp_bound(code, args[1], args[2]) {
                    Some(Reach::finite(b))
                } else {
                    Some(
                        self.finite_float(args[1], depth, st)?
                            .join(self.finite_float(args[2], depth, st)?),
                    )
                }
            }
            // FMa(46), FMad(47)
            Some(46 | 47) if args.len() == 4 => {
                st.growth += 1;
                let res = (|| {
                    let ra = self.finite_float(args[1], depth, st)?;
                    let rb = self.finite_float(args[2], depth, st)?;
                    let rc = self.finite_float(args[3], depth, st)?;
                    Some((ra, rb, rc))
                })();
                st.growth -= 1;
                let (ra, rb, rc) = res?;
                held((ra.bound + rb.bound).max(rc.bound) + 1.0).map(Reach::finite)
            }
            // LegacyF16ToF32(131): only finite if input is a constant non-Inf/NaN half.
            Some(131) if args.len() >= 2 => self
                .int_k(args[1])
                .and_then(|(_, bits)| ((bits & 0x7C00) != 0x7C00).then_some(Reach::finite(16.0))),
            _ => None,
        }
    }

    fn finite_f32_bits(&self, v: V, depth: u32, st: &mut State) -> Option<Reach> {
        if let Some((32, bits)) = self.int_k(v) {
            return const_bound(f32::from_bits(bits as u32)).map(Reach::finite);
        }
        let V::Inst(i) = v else {
            return None;
        };
        if !self.is_i32_ty(v) {
            return None;
        }
        let op = &self.insts[i as usize].op;
        self.resolve_inst(Key::Bits(i), matches!(op, Op::Phi(_)), depth, st, |depth, st| match op {
            Op::Cast(Cast::Bitcast, x) => self.eval_bitcast(*x, depth, st),
            Op::Select(_, a, b) => Some(
                self.finite_f32_bits(*a, depth, st)?
                    .join(self.finite_f32_bits(*b, depth, st)?),
            ),
            Op::Phi(ins) => Self::join_phi(ins, st, |x, st| self.finite_f32_bits(x, depth, st)),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Attr;
    use super::*;

    #[test]
    fn finite_data_recognizes_provably_finite_values_and_rejects_loads_extracts_and_overflow() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let pair_ty = m.named_struct("dx.types.ResRet.f32", vec![f32t, i32t]);
        m.ptr(f32t);
        m.ptr(i32t);
        let g = m.global("mem", f32t, 0);
        let gi = m.global("mem_i", i32t, 0);

        let unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(unary_ty);
        let unary = m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let binary_ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
        m.ptr(binary_ty);
        let binary = m.function("dx.op.binary.f32", binary_ty, Some(Attr::ReadNone), false);
        let fma_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        m.ptr(fma_ty);
        let fma = m.function("dx.op.tertiary.f32", fma_ty, Some(Attr::ReadNone), false);
        let f16_to_f32_ty = m.func_ty(f32t, vec![i32t, i32t]);
        m.ptr(f16_to_f32_ty);
        let f16_to_f32 = m.function("dx.op.legacyF16ToF32", f16_to_f32_ty, Some(Attr::ReadNone), false);
        let tex_ty = m.func_ty(pair_ty, vec![i32t]);
        m.ptr(tex_ty);
        let tex = m.function("dx.op.sample.f32", tex_ty, Some(Attr::ReadOnly), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let b1 = m.new_block();

        let zero = m.f32(0.0f32.to_bits());
        let one = m.f32(1.0f32.to_bits());
        let hdr_max = m.f32(65024.0f32.to_bits());
        let huge = m.f32(1e30f32.to_bits());
        let inf = m.f32(f32::INFINITY.to_bits());
        let nan = m.f32(f32::NAN.to_bits());
        assert!(m.finite_data(one));
        assert!(!m.finite_data(inf));
        assert!(!m.finite_data(nan));

        // Pointer loads, texture/buffer extracts, and non-constant i32 -> f32 bitcasts
        // can carry +Inf/NaN from HDR targets or buffers and must NOT be finite_data.
        let loaded = m.load(b0, g);
        let loaded_i32 = m.load(b0, gi);
        let tex_op = m.i32(60);
        let sampled = m.call(b0, tex, vec![tex_op]);
        let extracted = m.extract(b0, sampled, 0);
        let bitcast_from_loaded_i32 = m.cast(b0, Cast::Bitcast, loaded_i32, f32t);
        assert!(!m.finite_data(loaded));
        assert!(!m.finite_data(extracted));
        assert!(!m.finite_data(bitcast_from_loaded_i32));

        // LegacyF16ToF32 can unpack 0x7C00 (+Inf) or 0x7E00 (NaN); only finite constants pass.
        let f16_op = m.i32(131);
        let f16_inf_k = m.i32(0x7C00);
        let f16_one_k = m.i32(0x3C00);
        let f16_from_mem = m.call(b0, f16_to_f32, vec![f16_op, loaded_i32]);
        let f16_from_inf = m.call(b0, f16_to_f32, vec![f16_op, f16_inf_k]);
        let f16_from_one = m.call(b0, f16_to_f32, vec![f16_op, f16_one_k]);
        assert!(!m.finite_data(f16_from_mem));
        assert!(!m.finite_data(f16_from_inf));
        assert!(m.finite_data(f16_from_one));

        // Provably finite conversions, constant bitcasts, and f32->i32->f32 roundtrips.
        let k42 = m.i32(42);
        let kbits = m.i32(0x3f80_0000);
        let kinf_bits = m.i32(0x7f80_0000);
        let from_int = m.cast(b0, Cast::SiToFp, k42, f32t);
        let bitcast_from_i32 = m.cast(b0, Cast::Bitcast, kbits, f32t);
        let bitcast_from_inf_i32 = m.cast(b0, Cast::Bitcast, kinf_bits, f32t);
        let roundtrip_i = m.cast(b0, Cast::Bitcast, from_int, i32t);
        let roundtrip_f = m.cast(b0, Cast::Bitcast, roundtrip_i, f32t);
        let same_ty_inf = m.cast(b0, Cast::Bitcast, inf, f32t);
        assert!(m.finite_data(from_int));
        assert!(m.finite_data(bitcast_from_i32));
        assert!(!m.finite_data(bitcast_from_inf_i32));
        assert!(m.finite_data(roundtrip_f));
        assert!(!m.finite_data(same_ty_inf));

        // Arithmetic: safe combinations pass; overflow / Inf / Div are rejected.
        let sum = m.bin(b0, Bin::Add, from_int, one);
        let prod = m.bin(b0, Bin::Mul, sum, roundtrip_f);
        let overflow_mul = m.bin(b0, Bin::Mul, huge, huge);
        let bad_add = m.bin(b0, Bin::Add, one, inf);
        let bad_div = m.bin(b0, Bin::SDiv, one, from_int);
        assert!(m.finite_data(sum));
        assert!(m.finite_data(prod));
        assert!(!m.finite_data(overflow_mul));
        assert!(!m.finite_data(bad_add));
        assert!(!m.finite_data(bad_div));

        // Saturate and constant clamping make unknown loads finite; unguarded trig/sqrt do not.
        let fabs_op = m.i32(6);
        let sat_op = m.i32(7);
        let sin_op = m.i32(13);
        let sqrt_op = m.i32(24);
        let fmax_op = m.i32(35);
        let fmin_op = m.i32(36);
        let fma_op = m.i32(46);

        let sat_extracted = m.call(b0, unary, vec![sat_op, extracted]);
        let fmax_extracted = m.call(b0, binary, vec![fmax_op, extracted, zero]);
        let clamped_extracted = m.call(b0, binary, vec![fmin_op, fmax_extracted, hdr_max]);
        let sin_finite = m.call(b0, unary, vec![sin_op, from_int]);
        let sin_unknown = m.call(b0, unary, vec![sin_op, extracted]);
        let abs_v = m.call(b0, unary, vec![fabs_op, prod]);
        let fma_v = m.call(b0, fma, vec![fma_op, abs_v, one, sat_extracted]);
        let sqrt_v = m.call(b0, unary, vec![sqrt_op, from_int]);
        assert!(m.finite_data(sat_extracted));
        assert!(m.finite_data(clamped_extracted));
        assert!(m.finite_data(sin_finite));
        assert!(!m.finite_data(sin_unknown));
        assert!(m.finite_data(abs_v));
        assert!(m.finite_data(fma_v));
        assert!(!m.finite_data(sqrt_v));

        // Non-growing loop PHIs (e.g., Select/Saturate) remain finite; growing loop PHIs
        // (phi + 1.0) or non-finite inputs are rejected to avoid overflow to +Inf.
        let cond = m.bool(true);
        let bounded_phi = m.phi(b1, f32t);
        let bounded_step = m.select(b1, cond, sat_extracted, bounded_phi);
        m.set_phi(bounded_phi, vec![(one, b0), (bounded_step, b1)]);
        assert!(m.finite_data(bounded_phi));

        let growing_phi = m.phi(b1, f32t);
        let growing_step = m.bin(b1, Bin::Add, growing_phi, one);
        m.set_phi(growing_phi, vec![(one, b0), (growing_step, b1)]);
        assert!(!m.finite_data(growing_phi));

        let bad_phi = m.phi(b1, f32t);
        let bad_step = m.select(b1, cond, sqrt_v, bad_phi);
        m.set_phi(bad_phi, vec![(one, b0), (bad_step, b1)]);
        assert!(!m.finite_data(bad_phi));
    }
}
