//! Native SM 6.6 / DXR 1.1 DXIL `RayQuery` emitter and intrinsics.
//!
//! Emits DXIL `AllocateRayQuery`, `RayQuery_TraceRayInline`, `RayQuery_Proceed`,
//! `RayQuery_Abort`, `RayQuery_CommitNonOpaqueTriangleHit`, and all candidate /
//! committed state accessors (`CommittedStatus`, `CommittedRayT`, instance /
//! geometry / primitive / barycentrics / front-face / 3x4 transforms), while
//! setting `flags::RAYTRACING_TIER_1_1` (SFI0 `0x10_0000`).
//!
//! References (GPL-3.0):
//! - `TrustNo1-Coder/Darner` (`crates/darner-shader/src/emit/rayquery.rs`)
//! - `readmet3xt-lab/foxhound` (`crates/victory-shader/src/emit/rayquery*.rs`)

#![allow(dead_code)]

use super::bitcode::{Attr, Term, V, pred};
use super::shader::{SLOT_TLAS_BASE, Shader, flags};

/// DXIL opcodes for DXR 1.1 inline `RayQuery` operations (DXIL spec).
pub(crate) mod rq_op {
    pub const ALLOCATE: u32 = 178;
    pub const TRACE_INLINE: u32 = 179;
    pub const PROCEED: u32 = 180;
    pub const ABORT: u32 = 181;
    pub const COMMIT_NON_OPAQUE_TRIANGLE: u32 = 182;
    pub const COMMIT_PROCEDURAL: u32 = 183;
    pub const COMMITTED_STATUS: u32 = 184;
    pub const CANDIDATE_TYPE: u32 = 185;
    pub const CANDIDATE_OBJ_TO_WORLD_3X4: u32 = 186;
    pub const CANDIDATE_WORLD_TO_OBJ_3X4: u32 = 187;
    pub const COMMITTED_OBJ_TO_WORLD_3X4: u32 = 188;
    pub const COMMITTED_WORLD_TO_OBJ_3X4: u32 = 189;
    pub const CANDIDATE_PROC_OPAQUE: u32 = 190;
    pub const CANDIDATE_TRIANGLE_FRONT_FACE: u32 = 191;
    pub const COMMITTED_TRIANGLE_FRONT_FACE: u32 = 192;
    pub const CANDIDATE_TRIANGLE_BARYCENTRICS: u32 = 193;
    pub const COMMITTED_TRIANGLE_BARYCENTRICS: u32 = 194;
    pub const RAY_FLAGS: u32 = 195;
    pub const WORLD_RAY_ORIGIN: u32 = 196;
    pub const WORLD_RAY_DIRECTION: u32 = 197;
    pub const RAY_T_MIN: u32 = 198;
    pub const CANDIDATE_TRIANGLE_RAY_T: u32 = 199;
    pub const COMMITTED_RAY_T: u32 = 200;
    pub const CANDIDATE_INSTANCE_INDEX: u32 = 201;
    pub const CANDIDATE_INSTANCE_ID: u32 = 202;
    pub const CANDIDATE_GEOMETRY_INDEX: u32 = 203;
    pub const CANDIDATE_PRIMITIVE_INDEX: u32 = 204;
    pub const CANDIDATE_OBJECT_RAY_ORIGIN: u32 = 205;
    pub const CANDIDATE_OBJECT_RAY_DIRECTION: u32 = 206;
    pub const COMMITTED_INSTANCE_INDEX: u32 = 207;
    pub const COMMITTED_INSTANCE_ID: u32 = 208;
    pub const COMMITTED_GEOMETRY_INDEX: u32 = 209;
    pub const COMMITTED_PRIMITIVE_INDEX: u32 = 210;
    pub const COMMITTED_OBJECT_RAY_ORIGIN: u32 = 211;
    pub const COMMITTED_OBJECT_RAY_DIRECTION: u32 = 212;
    pub const CANDIDATE_INSTANCE_CONTRIBUTION: u32 = 214;
    pub const COMMITTED_INSTANCE_CONTRIBUTION: u32 = 215;
}

/// DXR `RAY_FLAG_*` bit constants.
pub(crate) mod ray_flag {
    pub const NONE: u32 = 0x00;
    pub const FORCE_OPAQUE: u32 = 0x01;
    pub const FORCE_NON_OPAQUE: u32 = 0x02;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
}

/// `COMMITTED_STATUS` result values.
pub(crate) const COMMITTED_NOTHING: u32 = 0;
pub(crate) const COMMITTED_TRIANGLE: u32 = 1;

/// `CANDIDATE_TYPE` result value for a non-opaque triangle candidate.
pub(crate) const CANDIDATE_NON_OPAQUE_TRIANGLE: u32 = 0;

impl Shader {
    /// Allocates an inline `RayQuery` state handle (`i32`) in `block` with compile-time
    /// `const_ray_flags`, declaring `RAYTRACING_TIER_1_1` on the shader module.
    pub fn allocate_ray_query(&mut self, block: usize, const_ray_flags: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let c = self.m.i32(const_ray_flags);
        let i32t = self.t.i32;
        self.op(
            block,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            rq_op::ALLOCATE,
            &[c],
        )
    }

    /// Initializes `rq` with `TraceRayInline` against `tlas` (`%dx.types.Handle` of an
    /// `RTAccelerationStructure` SRV).
    #[allow(clippy::too_many_arguments)]
    pub fn ray_query_trace_inline(
        &mut self,
        block: usize,
        rq: V,
        tlas: V,
        dyn_flags: V,
        instance_mask: V,
        origin: [V; 3],
        t_min: V,
        dir: [V; 3],
        t_max: V,
    ) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            rq_op::TRACE_INLINE,
            &[
                rq,
                tlas,
                dyn_flags,
                instance_mask,
                origin[0],
                origin[1],
                origin[2],
                t_min,
                dir[0],
                dir[1],
                dir[2],
                t_max,
            ],
        );
    }

    /// Advances `rq` traversal (`RayQuery::Proceed()`), returning `i1`.
    pub fn ray_query_proceed(&mut self, block: usize, rq: V) -> V {
        let i1 = self.t.i1;
        self.op(
            block,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1,
            rq_op::PROCEED,
            &[rq],
        )
    }

    /// Terminates traversal of `rq` (`RayQuery::Abort()`).
    pub fn ray_query_abort(&mut self, block: usize, rq: V) {
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_Abort",
            Attr::NoUnwind,
            void,
            rq_op::ABORT,
            &[rq],
        );
    }

    /// Commits the current non-opaque triangle candidate (`CommitNonOpaqueTriangleHit`).
    pub fn ray_query_commit_non_opaque(&mut self, block: usize, rq: V) {
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            rq_op::COMMIT_NON_OPAQUE_TRIANGLE,
            &[rq],
        );
    }

    /// Reads an `i32` scalar state field (`CommittedStatus`, `CandidateType`, instance/geometry/primitive IDs).
    pub fn ray_query_state_i32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        let i32t = self.t.i32;
        self.op(
            block,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            opcode,
            &[rq],
        )
    }

    /// Reads an `i1` scalar state field (front-face / procedural opaque predicates).
    pub fn ray_query_state_i1(&mut self, block: usize, rq: V, opcode: u32) -> V {
        let i1 = self.t.i1;
        self.op(
            block,
            "rayQuery_StateScalar.i1",
            Attr::ReadOnly,
            i1,
            opcode,
            &[rq],
        )
    }

    /// Reads an `f32` scalar state field (`RayTMin`, `CandidateTriangleRayT`, `CommittedRayT`).
    pub fn ray_query_state_f32(&mut self, block: usize, rq: V, opcode: u32) -> V {
        let f32t = self.t.f32;
        self.op(
            block,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            f32t,
            opcode,
            &[rq],
        )
    }

    /// Reads one component (`comp`) of an `f32` vector state field (barycentrics, origins, directions).
    pub fn ray_query_state_vec_f32(&mut self, block: usize, rq: V, opcode: u32, comp: u8) -> V {
        let f32t = self.t.f32;
        let c = self.m.i8(comp);
        self.op(
            block,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            opcode,
            &[rq, c],
        )
    }

    /// Reads element `(row, col)` of an `f32` 3x4 instance transform matrix state field.
    pub fn ray_query_state_matrix_f32(
        &mut self,
        block: usize,
        rq: V,
        opcode: u32,
        row: u8,
        col: u8,
    ) -> V {
        let f32t = self.t.f32;
        let r = self.m.i32(u32::from(row));
        let c = self.m.i8(col);
        self.op(
            block,
            "rayQuery_StateMatrix.f32",
            Attr::ReadOnly,
            f32t,
            opcode,
            &[rq, r, c],
        )
    }
}

/// Ray parameters for structured `RayQuery` helpers.
pub(crate) struct Ray {
    pub origin: [V; 3],
    pub t_min: V,
    pub direction: [V; 3],
    pub t_max: V,
    pub flags: V,
    pub mask: V,
}

/// Output values and exit block produced by structured `RayQuery` emitters.
pub(crate) struct Query {
    pub exit: usize,
    pub handle: V,
    pub status: V,
    pub t: V,
}

/// Returns the default root TLAS handle at `SLOT_TLAS_BASE`.
pub(crate) fn default_structure(s: &mut Shader) -> V {
    s.root_tlas_handle(SLOT_TLAS_BASE)
}

/// Emits an opaque-only inline ray query (`RAY_FLAG_FORCE_OPAQUE`), terminating `block`
/// and returning `Query` positioned at `exit`.
pub(crate) fn emit_opaque(s: &mut Shader, block: usize, structure: V, ray: &Ray) -> Query {
    let handle = s.allocate_ray_query(block, ray_flag::FORCE_OPAQUE);
    let constant_flags = s.m.i32(ray_flag::FORCE_OPAQUE);
    let flags = s.m.bin(block, super::bitcode::Bin::Or, ray.flags, constant_flags);
    s.ray_query_trace_inline(
        block,
        handle,
        structure,
        flags,
        ray.mask,
        ray.origin,
        ray.t_min,
        ray.direction,
        ray.t_max,
    );
    let (head, exit) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(block, Term::Br(head));
    let more = s.ray_query_proceed(head, handle);
    s.m.terminate(head, Term::CondBr(more, head, exit));
    let status = s.ray_query_state_i32(exit, handle, rq_op::COMMITTED_STATUS);
    let t = s.ray_query_state_f32(exit, handle, rq_op::COMMITTED_RAY_T);
    Query {
        exit,
        handle,
        status,
        t,
    }
}

/// Emits an inline ray query that dispatches each `CANDIDATE_NON_OPAQUE_TRIANGLE` to
/// `on_candidate(shader, candidate_block, rq_handle) -> (after_block, should_commit_i1)`,
/// committing when `should_commit_i1` is true.
pub(crate) fn emit_candidates(
    s: &mut Shader,
    block: usize,
    structure: V,
    ray: &Ray,
    on_candidate: impl FnOnce(&mut Shader, usize, V) -> (usize, V),
) -> Query {
    let handle = s.allocate_ray_query(block, ray_flag::NONE);
    s.ray_query_trace_inline(
        block,
        handle,
        structure,
        ray.flags,
        ray.mask,
        ray.origin,
        ray.t_min,
        ray.direction,
        ray.t_max,
    );
    let (head, candidate, triangle) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(block, Term::Br(head));
    let more = s.ray_query_proceed(head, handle);
    let kind = s.ray_query_state_i32(candidate, handle, rq_op::CANDIDATE_TYPE);
    let tri_kind = s.m.i32(CANDIDATE_NON_OPAQUE_TRIANGLE);
    let is_tri = s.m.cmp(candidate, pred::EQ, kind, tri_kind);
    let (after, hit) = on_candidate(s, triangle, handle);
    let (commit, latch, exit) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(head, Term::CondBr(more, candidate, exit));
    s.m.terminate(candidate, Term::CondBr(is_tri, triangle, latch));
    s.m.terminate(after, Term::CondBr(hit, commit, latch));
    s.ray_query_commit_non_opaque(commit, handle);
    s.m.terminate(commit, Term::Br(latch));
    s.m.terminate(latch, Term::Br(head));
    let status = s.ray_query_state_i32(exit, handle, rq_op::COMMITTED_STATUS);
    let t = s.ray_query_state_f32(exit, handle, rq_op::COMMITTED_RAY_T);
    Query {
        exit,
        handle,
        status,
        t,
    }
}

#[cfg(test)]
mod tests {
    use super::super::bitcode::{Cast, pred};
    use super::super::validator::Validator;
    use super::*;

    fn test_ray(s: &mut Shader) -> Ray {
        let f = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());
        Ray {
            origin: [f(s, 0.25), f(s, 0.25), f(s, -2.0)],
            t_min: f(s, 0.001),
            direction: [f(s, 0.0), f(s, 0.0), f(s, 1.0)],
            t_max: f(s, 100.0),
            flags: s.m.i32(0),
            mask: s.m.i32(0xFF),
        }
    }

    fn build_full_candidate_cs(use_heap_tlas: bool) -> Vec<u8> {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        let entry = s.entry;
        let tlas = if use_heap_tlas {
            let idx = s.m.i32(7);
            s.heap_handle(entry, idx, false, false, (16, 0))
        } else {
            default_structure(&mut s)
        };
        let uav = s.root_uav_handle(0);
        let ray = test_ray(&mut s);
        let mut seen_cand_accessors = false;
        let q = emit_candidates(&mut s, entry, tlas, &ray, |s, tri_blk, rq| {
            let ct = s.ray_query_state_f32(tri_blk, rq, rq_op::CANDIDATE_TRIANGLE_RAY_T);
            let _c_inst = s.ray_query_state_i32(tri_blk, rq, rq_op::CANDIDATE_INSTANCE_INDEX);
            let _c_id = s.ray_query_state_i32(tri_blk, rq, rq_op::CANDIDATE_INSTANCE_ID);
            let _c_geom = s.ray_query_state_i32(tri_blk, rq, rq_op::CANDIDATE_GEOMETRY_INDEX);
            let _c_prim = s.ray_query_state_i32(tri_blk, rq, rq_op::CANDIDATE_PRIMITIVE_INDEX);
            let _c_ff = s.ray_query_state_i1(tri_blk, rq, rq_op::CANDIDATE_TRIANGLE_FRONT_FACE);
            let _c_u =
                s.ray_query_state_vec_f32(tri_blk, rq, rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS, 0);
            let _c_v =
                s.ray_query_state_vec_f32(tri_blk, rq, rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS, 1);
            let max_t = s.m.f32(10.0f32.to_bits());
            let near = s.m.cmp(tri_blk, pred::OLT, ct, max_t);
            seen_cand_accessors = true;
            (tri_blk, near)
        });
        assert!(seen_cand_accessors);

        let done = q.exit;
        let i32t = s.t.i32;
        let void = s.t.void;
        let t_i = s.m.cast(done, Cast::Bitcast, q.t, i32t);
        let u_f = s.ray_query_state_vec_f32(done, q.handle, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, 0);
        let u_i = s.m.cast(done, Cast::Bitcast, u_f, i32t);
        let ff_b = s.ray_query_state_i1(done, q.handle, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
        let ff_i = s.m.cast(done, Cast::ZExt, ff_b, i32t);
        let inst_idx = s.ray_query_state_i32(done, q.handle, rq_op::COMMITTED_INSTANCE_INDEX);
        let inst_id = s.ray_query_state_i32(done, q.handle, rq_op::COMMITTED_INSTANCE_ID);
        let geom_idx = s.ray_query_state_i32(done, q.handle, rq_op::COMMITTED_GEOMETRY_INDEX);
        let prim_idx = s.ray_query_state_i32(done, q.handle, rq_op::COMMITTED_PRIMITIVE_INDEX);
        let row03 = s.ray_query_state_matrix_f32(done, q.handle, rq_op::COMMITTED_OBJ_TO_WORLD_3X4, 0, 3);
        let row03_i = s.m.cast(done, Cast::Bitcast, row03, i32t);
        let combined_ids = s
            .m
            .bin(done, super::super::bitcode::Bin::Add, inst_idx, inst_id);
        let combined_geom = s
            .m
            .bin(done, super::super::bitcode::Bin::Add, geom_idx, prim_idx);
        let undef = s.m.undef(i32t);
        let (mask4, align) = (s.m.i8(15), s.m.i32(4));
        let (at0, at16) = (s.m.i32(0), s.m.i32(16));
        s.op(
            done,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, at0, undef, q.status, t_i, u_i, ff_i, mask4, align],
        );
        s.op(
            done,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[
                uav,
                at16,
                undef,
                combined_ids,
                combined_geom,
                row03_i,
                t_i,
                mask4,
                align,
            ],
        );
        s.m.terminate(done, Term::Ret);
        s.finish()
    }

    #[test]
    fn opcodes_and_flags_match_dxil_specification() {
        assert_eq!((rq_op::ALLOCATE, rq_op::TRACE_INLINE, rq_op::PROCEED), (178, 179, 180));
        assert_eq!((rq_op::ABORT, rq_op::COMMIT_NON_OPAQUE_TRIANGLE), (181, 182));
        assert_eq!((rq_op::COMMITTED_STATUS, rq_op::CANDIDATE_TYPE), (184, 185));
        assert_eq!(
            (rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS),
            (193, 194)
        );
        assert_eq!((rq_op::CANDIDATE_TRIANGLE_RAY_T, rq_op::COMMITTED_RAY_T), (199, 200));
        assert_eq!(
            (
                rq_op::COMMITTED_INSTANCE_INDEX,
                rq_op::COMMITTED_INSTANCE_ID,
                rq_op::COMMITTED_GEOMETRY_INDEX,
                rq_op::COMMITTED_PRIMITIVE_INDEX
            ),
            (207, 208, 209, 210)
        );
    }

    #[test]
    fn opaque_query_emits_required_dxil_ops_and_feature_flag() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        let entry = s.entry;
        let tlas = default_structure(&mut s);
        let ray = test_ray(&mut s);
        let q = emit_opaque(&mut s, entry, tlas, &ray);
        assert_ne!(q.exit, entry);
        assert_ne!(s.flags & flags::RAYTRACING_TIER_1_1, 0);
        let inst = s.ray_query_state_i32(q.exit, q.handle, rq_op::COMMITTED_INSTANCE_INDEX);
        let geom = s.ray_query_state_i32(q.exit, q.handle, rq_op::COMMITTED_GEOMETRY_INDEX);
        let prim = s.ray_query_state_i32(q.exit, q.handle, rq_op::COMMITTED_PRIMITIVE_INDEX);
        let uav = s.root_uav_handle(0);
        let undef = s.m.undef(s.t.i32);
        let t_i = s.m.cast(q.exit, Cast::Bitcast, q.t, s.t.i32);
        let (mask4, align, at0, void) = (s.m.i8(15), s.m.i32(4), s.m.i32(0), s.t.void);
        s.op(
            q.exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, at0, undef, q.status, t_i, inst, geom, mask4, align],
        );
        let at16 = s.m.i32(16);
        let zero = s.m.i32(0);
        s.op(
            q.exit,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, at16, undef, prim, zero, zero, zero, mask4, align],
        );
        s.m.terminate(q.exit, Term::Ret);
        for name in [
            "dx.op.allocateRayQuery",
            "dx.op.rayQuery_TraceRayInline",
            "dx.op.rayQuery_Proceed.i1",
            "dx.op.rayQuery_StateScalar.i32",
            "dx.op.rayQuery_StateScalar.f32",
        ] {
            assert!(s.m.has_function(name), "missing DXIL intrinsic {name}");
        }
        let mut dxil = s.finish();
        let c = crate::dxbc::Container::parse(&dxil).expect("container");
        let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
        let feat = u64::from_le_bytes(sfi0.data[..8].try_into().unwrap());
        assert_ne!(feat & 0x10_0000, 0, "SFI0 sets RaytracingTier1_1");
        if let Some(path) = Validator::default_path() {
            let mut val = Validator::load(Some(&path)).expect("load dxil.dll");
            val.validate(&mut dxil)
                .expect("dxil.dll validates opaque RayQuery shader");
        }
    }

    #[test]
    fn candidate_query_with_root_and_heap_tlas_validates_with_dxil() {
        for use_heap in [false, true] {
            let mut dxil = build_full_candidate_cs(use_heap);
            let c = crate::dxbc::Container::parse(&dxil).expect("container");
            let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
            let feat = u64::from_le_bytes(sfi0.data[..8].try_into().unwrap());
            assert_ne!(feat & 0x10_0000, 0, "SFI0 sets RaytracingTier1_1");
            if let Some(path) = Validator::default_path() {
                let mut val = Validator::load(Some(&path)).expect("load dxil.dll");
                val.validate(&mut dxil).unwrap_or_else(|e| {
                    panic!("dxil.dll validation failed (use_heap={use_heap}): {e}")
                });
            }
        }
    }

    #[test]
    fn abort_and_object_space_accessors_validate_with_dxil() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        let entry = s.entry;
        let tlas = default_structure(&mut s);
        let uav = s.root_uav_handle(0);
        let ray = test_ray(&mut s);
        let q = emit_candidates(&mut s, entry, tlas, &ray, |s, tri_blk, rq| {
            let m00 =
                s.ray_query_state_matrix_f32(tri_blk, rq, rq_op::CANDIDATE_WORLD_TO_OBJ_3X4, 0, 0);
            let zero_f = s.m.f32(0.0f32.to_bits());
            let hit = s.m.cmp(tri_blk, pred::OGT, m00, zero_f);
            let abort_blk = s.m.new_block();
            let done_cb = s.m.new_block();
            s.m.terminate(tri_blk, Term::CondBr(hit, abort_blk, done_cb));
            s.ray_query_commit_non_opaque(abort_blk, rq);
            s.ray_query_abort(abort_blk, rq);
            s.m.terminate(abort_blk, Term::Br(done_cb));
            let f_phi = s.m.phi(done_cb, s.t.i1);
            let t_v = s.m.bool(true);
            let f_v = s.m.bool(false);
            s.m.set_phi(f_phi, vec![(t_v, abort_blk), (f_v, tri_blk)]);
            (done_cb, f_phi)
        });
        let done = q.exit;
        let worig_x = s.ray_query_state_vec_f32(done, q.handle, rq_op::WORLD_RAY_ORIGIN, 0);
        let tmin = s.ray_query_state_f32(done, q.handle, rq_op::RAY_T_MIN);
        let obj_o = s.ray_query_state_vec_f32(done, q.handle, rq_op::COMMITTED_OBJECT_RAY_ORIGIN, 1);
        let obj_d =
            s.ray_query_state_vec_f32(done, q.handle, rq_op::COMMITTED_OBJECT_RAY_DIRECTION, 2);
        let [w_i, t_i, o_i, d_i] = [worig_x, tmin, obj_o, obj_d]
            .map(|v| s.m.cast(done, Cast::Bitcast, v, s.t.i32));
        let (undef, at0, mask4, align, void) = (
            s.m.undef(s.t.i32),
            s.m.i32(0),
            s.m.i8(15),
            s.m.i32(4),
            s.t.void,
        );
        s.op(
            done,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[uav, at0, undef, w_i, t_i, o_i, d_i, mask4, align],
        );
        s.m.terminate(done, Term::Ret);
        let mut dxil = s.finish();
        if let Some(path) = Validator::default_path() {
            let mut val = Validator::load(Some(&path)).expect("load dxil.dll");
            val.validate(&mut dxil)
                .expect("dxil.dll validates RayQuery abort + object-space accessors");
        }
    }
}
