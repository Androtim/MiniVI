//! Finite-data analysis for DXIL bitcode values (`VICTORY_LEGACY_MUL=data`).
//!
//! Determines whether a float value is guaranteed finite assuming inputs,
//! constants, and memory loads are finite (leaving aside overflow): only
//! reciprocals, roots, logarithms, exponentials, and divisions can introduce
//! infinities or NaNs from finite data.

use std::collections::HashMap;

use super::{Bin, Cast, Module, Op, V};

impl Module {
    /// Whether `v` is finite whenever program inputs, constants, and loaded
    /// data are finite.
    pub(crate) fn finite_data(&self, v: V) -> bool {
        let mut memo = HashMap::new();
        let (mut open, mut assumed) = (Vec::new(), 0u32);
        self.finite_in(v, 64, &mut memo, &mut open, &mut assumed)
    }

    fn finite_in(
        &self,
        v: V,
        depth: u32,
        memo: &mut HashMap<u32, bool>,
        open: &mut Vec<u32>,
        assumed: &mut u32,
    ) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_finite();
        }
        let V::Inst(i) = v else {
            return false;
        };
        if let Some(&f) = memo.get(&i) {
            return f;
        }
        // A loop PHI is finite if all values entering the loop are finite.
        if open.contains(&i) {
            *assumed += 1;
            return true;
        }
        let Some(depth) = depth.checked_sub(1) else {
            return false;
        };
        let before = *assumed;
        open.push(i);
        let mut all = |xs: &[V]| xs.iter().all(|&x| self.finite_in(x, depth, memo, open, assumed));
        let f = match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) => all(&[*a, *b]),
            Op::Cast(Cast::UiToFp | Cast::SiToFp, _) | Op::Extract(..) | Op::Load(_) => true,
            Op::Cast(Cast::Bitcast, x) => self.type_of(*x) != self.type_of(v) || all(&[*x]),
            Op::Select(_, a, b) => all(&[*a, *b]),
            Op::Phi(ins) => {
                let ins: Vec<V> = ins.iter().map(|(x, _)| *x).collect();
                all(&ins)
            }
            Op::Call(_, args) => match self.int_k(args.first().copied().unwrap_or(v)).map(|(_, c)| c) {
                // LoadInput (4), LegacyF16ToF32 (131)
                Some(4 | 131) => true,
                // FAbs(6), Saturate(7), Cos(12), Sin(13), Frc(22), Round*(26..=29),
                // FMax(35), FMin(36), FMa(46), FMad(47), WaveReadLaneAt(117), WaveReadLaneFirst(118)
                Some(6 | 7 | 12 | 13 | 22 | 26..=29 | 35 | 36 | 46 | 47 | 117 | 118) => all(&args[1..]),
                _ => false,
            },
            _ => false,
        };
        open.pop();
        if !f || *assumed == before {
            memo.insert(i, f);
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::super::Attr;
    use super::*;

    #[test]
    fn finite_data_recognizes_safe_ops_loops_and_rejects_singularities() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let p_f32 = m.ptr(f32t);
        let g = m.global("mem", f32t, 0);

        let unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
        m.ptr(unary_ty);
        let unary = m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let fma_ty = m.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        m.ptr(fma_ty);
        let fma = m.function("dx.op.tertiary.f32", fma_ty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);

        let b0 = m.new_block();
        let b1 = m.new_block();

        let one = m.f32(1.0f32.to_bits());
        let inf = m.f32(f32::INFINITY.to_bits());
        let nan = m.f32(f32::NAN.to_bits());
        assert!(m.finite_data(one));
        assert!(!m.finite_data(inf));
        assert!(!m.finite_data(nan));
        let _ = p_f32;

        let loaded = m.load(b0, g);
        let k42 = m.i32(42);
        let kbits = m.i32(0x3f80_0000);
        let from_int = m.cast(b0, Cast::SiToFp, k42, f32t);
        let bitcast_from_i32 = m.cast(b0, Cast::Bitcast, kbits, f32t);
        let same_ty_inf = m.cast(b0, Cast::Bitcast, inf, f32t);
        assert!(m.finite_data(loaded));
        assert!(m.finite_data(from_int));
        assert!(m.finite_data(bitcast_from_i32));
        assert!(!m.finite_data(same_ty_inf));

        let sum = m.bin(b0, Bin::Add, loaded, one);
        let prod = m.bin(b0, Bin::Mul, sum, from_int);
        let bad_add = m.bin(b0, Bin::Add, loaded, inf);
        let bad_div = m.bin(b0, Bin::SDiv, one, loaded);
        assert!(m.finite_data(sum));
        assert!(m.finite_data(prod));
        assert!(!m.finite_data(bad_add));
        assert!(!m.finite_data(bad_div));

        let fabs_op = m.i32(6);
        let sqrt_op = m.i32(24);
        let fma_op = m.i32(46);
        let abs_v = m.call(b0, unary, vec![fabs_op, prod]);
        let fma_v = m.call(b0, fma, vec![fma_op, abs_v, one, loaded]);
        let sqrt_v = m.call(b0, unary, vec![sqrt_op, loaded]);
        assert!(m.finite_data(abs_v));
        assert!(m.finite_data(fma_v));
        assert!(!m.finite_data(sqrt_v));

        // Loop PHIs: finite when fed only by finite values; non-finite when fed by sqrt/div.
        let good_phi = m.phi(b1, f32t);
        let good_step = m.bin(b1, Bin::Add, good_phi, one);
        m.set_phi(good_phi, vec![(loaded, b0), (good_step, b1)]);
        assert!(m.finite_data(good_phi));

        let bad_phi = m.phi(b1, f32t);
        let bad_step = m.bin(b1, Bin::Add, bad_phi, sqrt_v);
        m.set_phi(bad_phi, vec![(loaded, b0), (bad_step, b1)]);
        assert!(!m.finite_data(bad_phi));
    }
}
