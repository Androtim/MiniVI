//! Hardware ray tracing (`VICTORY_HW_RT=1`, `lower/rayquery.rs`): lifting
//! console BVH traversal loops to native DXR 1.1 `RayQuery`.
//!
//! - A node test outside a traversal loop (the synthetic program of
//!   `intersect_tests.rs`) is not lifted: the program keeps its software walk
//!   and records the skip reason.
//! - With `VICTORY_HW_RT_LIFT=0`, loops are counted but left in the software
//!   forced-miss fallback form (`bvh_miss`).
//! - With `VICTORY_HW_RT=1`, the software fallback always misses even with
//!   `VICTORY_BVH_MISS=0` so unpopulated console BVH buffers are never walked.
//! - A synthetic SM 6.6 `RayQuery` compute shader passes `dxil.dll`
//!   validation and builds a WARP compute pipeline when supported.
//!
//! Clean-room adaptation from GPL-3.0 upstream `TrustNo1-Coder/Darner`
//! (`crates/darner-shader/src/emit/rayquery_tests.rs`).

use super::bitcode::{Attr, Cast, Term, pred};
use super::intersect_tests::{WHOLE, native, program};
use super::lower::rayquery::{
    self, CommitDecision, InstanceMask, LiveOutKind, Plan, PreboundLane, TMin, TlasSource,
    ray_flag, select_bvh32_exit_latch,
};
use super::rayquery::rq_op;
use super::shader::{SLOT_TLAS_BASE, Shader};
use super::{HostShader, TEST_HW_RT, lower, validator};
use crate::native::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};
use crate::{io, ir, resource, structure};

/// Sets [`TEST_HW_RT`] and 32-lane host wave size for the current scope.
struct HwRt(Option<bool>, Option<u32>);

impl HwRt {
    fn on(on: bool) -> Self {
        Self(TEST_HW_RT.replace(Some(on)), lower::TEST_HOST_WAVE.replace(Some(32)))
    }
}

impl Drop for HwRt {
    fn drop(&mut self) {
        TEST_HW_RT.set(self.0);
        lower::TEST_HOST_WAVE.set(self.1);
    }
}

fn lowered(words: &[u32]) -> (Vec<u8>, super::RayQueries) {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lowered");
    assert!(l.ray_queries.tlas_srvs.is_empty() || l.ray_queries.lifted() > 0);
    (l.dxil, l.ray_queries)
}

#[test]
fn a_node_test_outside_a_traversal_loop_keeps_the_software_walk_and_says_why() {
    let words = program(true, WHOLE);
    let (off, none) = {
        let _g = HwRt::on(false);
        lowered(&words)
    };
    assert_eq!(none, super::RayQueries::default(), "nothing is counted with the switch off");
    let (on, rq) = {
        let _g = HwRt::on(true);
        lowered(&words)
    };
    assert_eq!(rq.found, [1, 0], "the one bvh64 site is found");
    assert_eq!(rq.lifted, [0, 0], "and not lifted");
    assert!(rq.tlas_srvs.is_empty());
    let why = rq.why.expect("a reason");
    assert!(why.contains("not inside a natural loop"), "{why}");
    let missed = {
        let _g = HwRt::on(false);
        let _m = Miss::on();
        lowered(&words).0
    };
    assert_ne!(missed, off, "the miss form is not the walk");
    assert_eq!(on, missed, "the program falls back to the software walk's miss form");
}

/// `VICTORY_HW_RT_LIFT=0`: with hardware ray tracing on, no loop is lifted
/// and the program uses the forced-miss fallback for both node-test widths.
#[test]
fn with_hw_rt_lift_0_the_program_is_the_fallback_miss_form() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        let missed = {
            let _g = HwRt::on(false);
            let _m = Miss::on();
            lowered(&words).0
        };
        let (unlifted, rq) = {
            let _g = HwRt::on(true);
            let old = super::TEST_HW_RT_LIFT.replace(Some(false));
            let out = lowered(&words);
            super::TEST_HW_RT_LIFT.set(old);
            out
        };
        assert_eq!(rq.lifted, [0, 0], "wide={wide}: nothing lifted");
        assert!(rq.tlas_srvs.is_empty(), "wide={wide}: no structure bound");
        assert_eq!(unlifted, missed, "wide={wide}: the fallback-miss form");
    }
}

/// Scoped `TEST_MISS` guard (`VICTORY_BVH_MISS=1`).
struct Miss(bool);

impl Miss {
    fn on() -> Self {
        Self(super::lower::intersect::TEST_MISS.replace(true))
    }
}

impl Drop for Miss {
    fn drop(&mut self) {
        super::lower::intersect::TEST_MISS.set(self.0);
    }
}

/// With `VICTORY_HW_RT=1`, any unlifted traversal loop falls back to missing
/// every node even when `VICTORY_BVH_MISS=0`, preventing walks of unpopulated
/// console BVH buffers.
#[test]
fn with_hardware_ray_tracing_the_fallback_misses_even_with_bvh_miss_0() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        assert!(!super::lower::intersect::TEST_MISS.get());
        let walk = {
            let _g = HwRt::on(false);
            lowered(&words).0
        };
        let missed = {
            let _g = HwRt::on(false);
            let _m = Miss::on();
            lowered(&words).0
        };
        let _g = HwRt::on(true);
        assert!(super::bvh_miss(), "wide={wide}: hardware path, the fallback misses");
        let (fallback, rq) = lowered(&words);
        assert_eq!(rq.lifted, [0, 0], "wide={wide}: not lifted, so the fallback");
        assert_ne!(fallback, walk, "wide={wide}: not the walk");
        assert_eq!(fallback, missed, "wide={wide}: the miss form");
    }
}

#[test]
fn a_node_test_of_the_32_bit_form_alone_is_not_lifted_either() {
    let words = program(false, WHOLE);
    let _g = HwRt::on(true);
    let (_, rq) = lowered(&words);
    assert_eq!(rq.found, [0, 1]);
    assert_eq!(rq.lifted, [0, 0]);
    assert!(rq.why.is_some());
}

/// Builds a synthetic compute program matching `emit_ray_query`'s output shape:
/// handle allocation in entry block, `TraceRayInline` against `SLOT_TLAS_BASE`,
/// a `Proceed` loop committing non-opaque triangles, and committed getters
/// stored into root UAV `u0`.
fn ray_query_program() -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    let entry = s.entry;
    let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
    let uav = s.root_uav_handle(0);
    let rq = s.allocate_ray_query(entry, 0);
    let zero = s.m.i32(0);
    let mask = s.m.i32(0xFF);
    let f = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());
    let (ox, oy, oz) = (f(&mut s, 0.25), f(&mut s, 0.25), f(&mut s, -2.0));
    let (dx, dy, dz) = (f(&mut s, 0.0), f(&mut s, 0.0), f(&mut s, 1.0));
    let (tmin, tmax) = (f(&mut s, 0.001), f(&mut s, 100.0));
    s.ray_query_trace_inline(entry, rq, tlas, zero, mask, [ox, oy, oz], tmin, [dx, dy, dz], tmax);
    let (head, body, commit, latch, done) = (
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
        s.m.new_block(),
    );
    s.m.terminate(entry, Term::Br(head));
    let more = s.ray_query_proceed(head, rq);
    s.m.terminate(head, Term::CondBr(more, body, done));
    let kind = s.ray_query_state_i32(body, rq, rq_op::CANDIDATE_TYPE);
    let triangle = s.m.cmp(body, pred::EQ, kind, zero);
    s.m.terminate(body, Term::CondBr(triangle, commit, latch));
    s.ray_query_commit_non_opaque(commit, rq);
    s.m.terminate(commit, Term::Br(latch));
    s.m.terminate(latch, Term::Br(head));
    let i32t = s.t.i32;
    let void = s.t.void;
    let status = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_STATUS);
    let t = s.ray_query_state_f32(done, rq, rq_op::COMMITTED_RAY_T);
    let t = s.m.cast(done, Cast::Bitcast, t, i32t);
    let u = s.ray_query_state_vec_f32(done, rq, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, 0);
    let u = s.m.cast(done, Cast::Bitcast, u, i32t);
    let front = s.ray_query_state_i1(done, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
    let front = s.m.cast(done, Cast::ZExt, front, i32t);
    let instance = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_INSTANCE_ID);
    let row = s.ray_query_state_matrix_f32(done, rq, rq_op::COMMITTED_OBJ_TO_WORLD_3X4, 0, 3);
    let row = s.m.cast(done, Cast::Bitcast, row, i32t);
    let undef = s.m.undef(i32t);
    let (mask4, align) = (s.m.i8(15), s.m.i32(4));
    let (at0, at16) = (s.m.i32(0), s.m.i32(16));
    s.op(
        done,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[uav, at0, undef, status, t, u, front, mask4, align],
    );
    s.op(
        done,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[uav, at16, undef, instance, row, zero, zero, mask4, align],
    );
    s.m.terminate(done, Term::Ret);
    HostShader {
        stage: HwStage::Cs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: vec![0],
        root_indexed_views: Vec::new(),
        code_table: Vec::new(),
        ray_queries: super::RayQueries {
            tlas_srvs: vec![(SLOT_TLAS_BASE, 1, 0)],
            found: [1, 0],
            lifted: [1, 0],
            why: None,
        },
    }
}

#[test]
fn a_ray_query_program_declares_inline_ray_tracing() {
    let cs = ray_query_program();
    let c = crate::dxbc::Container::parse(&cs.dxil).expect("a container");
    let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
    let features = u64::from_le_bytes(sfi0.data[..8].try_into().expect("8 bytes"));
    assert_ne!(features & 0x10_0000, 0, "SFI0 declares Raytracing_Tier_1_1");
}

#[test]
fn a_ray_query_program_validates_and_makes_a_pipeline_on_warp() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_RAYTRACING_TIER_1_1,
    };
    let mut cs = ray_query_program();
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut cs.dxil).expect("dxil.dll accepts the RayQuery program"),
        Err(e) => eprintln!("no dxil.dll ({e}): not validated"),
    }
    let host = super::host::Host::new(true).expect("WARP");
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: the query writes the structure of the given size.
    let tier = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut o5).cast(),
            size_of_val(&o5) as u32,
        )
    }
    .is_ok()
        && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !tier {
        eprintln!("WARP without DXR 1.1 here: pipeline not made");
        return;
    }
    host.compute_pipeline(&cs)
        .expect("a compute pipeline with the structure as root SRV t230");
}

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000
        | (op as u32 & 0x7F) << 23
        | (sdst as u32 & 0x7F) << 16
        | (src1 as u32) << 8
        | src0 as u32
}

const fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | (op as u32 & 0x7F) << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn sopp(op: u32, simm16: i16) -> u32 {
    0xBF80_0000 | (op & 0x7F) << 16 | (simm16 as u16 as u32)
}

const fn s_load_dwordx4(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (125 << 25) | (byte_off & 0x1F_FFFF),
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25
        | (vdst as u32) << 17
        | (vsrc1 as u32) << 9
        | (src0 as u32 & 0x1FF)
}

const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

const fn vop3b_vcc(op: u16, vdst: u8, src0: u16, src1: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | (106 << 8) | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9,
    ]
}

const fn global_load_dword(vdst: u8, vaddr: u8, offset: u16) -> [u32; 2] {
    [
        0x37 << 26 | 0x0C << 18 | 2 << 14 | (offset as u32 & 0xFFF),
        (vdst as u32) << 24 | 125 << 16 | vaddr as u32,
    ]
}

const fn global_load_dwordx4(vdst: u8, vaddr: u8, offset: u16) -> [u32; 2] {
    [
        0x37 << 26 | 0x0E << 18 | 2 << 14 | (offset as u32 & 0xFFF),
        (vdst as u32) << 24 | 125 << 16 | vaddr as u32,
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [0x38 << 26 | 0x1C << 18, 0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8]
}

const fn c_int(n: u32) -> u16 {
    (128 + n) as u16
}

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

fn synthetic_bvh64_loop_program() -> Vec<u32> {
    let mut w = Vec::new();
    // Pre-loop setup (B0): load TLAS (dword 0) and output UAV (dword 8) descriptors.
    w.push(s_mov_b32(5, 128)); // s5 = 0
    w.extend(s_load_dwordx4(8, 4, 0x0)); // s[8:11] = TLAS descriptor
    w.extend(s_load_dwordx4(12, 4, 0x20)); // s[12:15] = UAV descriptor
    w.push(sop2(0x21, 16, 8, 128 + 8)); // s_lshr_b64 s[16:17], s[8:9], 8
    w.push(vop1(0x01, 14, 16)); // v_mov_b32 v14, s16 (base_lo)
    w.push(vop1(0x01, 15, 17)); // v_mov_b32 v15, s17 (base_hi)
    w.push(vop1(0x01, 2, c_int(0))); // v2 = ptr_hi / cur_node init
    w.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]); // v3 = tmax (100.0)
    for k in 4..=6 {
        w.push(vop1(0x01, k, c_int(0))); // origin = 0
    }
    for k in 7..=12 {
        w.push(vop1(0x01, k, 242)); // dir / inv_dir = 1.0
    }
    w.push(vop1(0x01, 13, c_int(0))); // v13 = cur_node = 0
    w.push(vop1(0x01, 31, c_int(0))); // v31 = flags = 0
    // Packed numbers BVH rsrc s[24:27] (BOX_SORT | RETURN_BARYCENTRICS)
    w.push(s_mov_b32(24, 128));
    w.push(0xBE99_0B81); // s_brev_b32 s25, 1
    w.push(s_mov_b32(26, 193)); // -1
    w.extend([s_mov_b32(27, 255), 0x8900_03FF]);
    w.push(s_mov_b32(20, 128)); // s20 = loop counter 0

    // Loop header / body (B1):
    let loop_hdr_word = w.len();
    w.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0))); // v_lshlrev_b64 v[16:17], 5, v[14:15]
    w.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13))); // v_add_co_u32 v1, vcc_lo, v16, v13
    w.push(vop1(0x01, 2, vgpr(17))); // v2 = ptr_hi
    // image_bvh64_intersect_ray v[19:22], [v1..v12], s[24:27]
    w.extend([0xF19C_9F07, 0x0000_1301 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    // Leaf fetch + instance block + triangle hit matching Template A:
    w.extend(global_load_dwordx4(24, 1, 48)); // v[24:27] = leaf dwords
    w.push(vop2(0x16, 28, c_int(3), 13)); // v_lshrrev_b32 v28, 3, v13
    w.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0))); // v_cmp_eq_u32 vcc_lo, 6, v13
    w.push(vop2(0x01, 29, vgpr(28), 13)); // v_cndmask_b32 cur_inst (s1 = cur_node)
    w.push(vop2(0x01, 30, vgpr(13), 28)); // v_cndmask_b32 cur_tri (s0 = cur_node)
    w.push(vop2(0x16, 28, c_int(24), 24)); // instance mask bits 24..31 (dw0 >> 24)
    w.extend([vop2(0x1B, 28, 255, 28), 0xFF]); // v_and_b32 v28, 0xff, v28
    w.push(vop2(0x09, 29, c_int(1), 25)); // v_mul_i32_i24 v29, 1, v25 (cull back)
    w.push(vop2(0x1B, 30, c_int(3), 29)); // v_and_b32 v30, 3, v29
    w.push(vop2(0x1C, 30, c_int(0), 30)); // v_or_b32 v30, 0, v30
    w.push(vop2(0x1A, 30, c_int(2), 30)); // v_lshlrev_b32 v30, 2, v30
    w.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31))); // v_bfi_b32 v31, 60, v30, v31
    w.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2))); // v_bfe_i32 v28, v31, 2, 2
    w.push(vop1(0x2A, 29, vgpr(20))); // v_rcp_f32 v29, v20 (inv_d)
    w.push(vop2(0x08, 28, vgpr(29), 19)); // v_mul_f32 v28, v29, v19 (v_t)
    w.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0))); // v_cmp_gt_f32 vcc_lo, 0, v28 (tmin=0)
    w.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0))); // v_cmp_gt_f32 vcc_lo, tmax, v28
    w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3, v28, vcc_lo (update tmax)
    // Back-edge updates so header PHIs exist for base/node/tmax:
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    w.push(sop2(0x00, 20, 20, 128 + 1)); // s_add_u32 s20, s20, 1
    w.push(sopc(0x0A, 20, 128 + 2)); // s_cmp_lt_u32 s20, 2
    let branch_next_word = w.len() + 1;
    let rel = loop_hdr_word as isize - branch_next_word as isize;
    w.push(sopp(0x05, rel as i16)); // s_cbranch_scc1 loop_hdr

    // Exit (B2): store live-out tmax (v3) to UAV
    w.extend(buffer_store_dword(3, 12));
    w.push(0xBF81_0000); // s_endpgm
    w
}

#[test]
fn a_synthetic_bvh64_traversal_loop_lifts_and_validates_with_dxil() {
    let words = synthetic_bvh64_loop_program();
    let _g = HwRt::on(true);
    let (mut dxil, rq) = lowered(&words);
    assert_eq!(rq.found, [1, 0], "found 1 bvh64 site");
    assert_eq!(rq.why, None, "lifted without fallback reason: {:?}", rq.why);
    assert_eq!(rq.lifted, [1, 0], "lifted the synthetic Template A loop");
    assert_eq!(rq.tlas_srvs.len(), 1, "bound 1 root TLAS SRV");
    let c = crate::dxbc::Container::parse(&dxil).expect("valid DXBC");
    let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
    let features = u64::from_le_bytes(sfi0.data[..8].try_into().expect("8 bytes"));
    assert_ne!(features & 0x10_0000, 0, "SFI0 declares Raytracing_Tier_1_1");
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut dxil).expect("dxil.dll accepts lifted BVH64 RayQuery shader"),
        Err(e) => eprintln!("no dxil.dll ({e}): skipped"),
    }
}

const fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | src0 as u32
}

const fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | (op as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn s_load_dwordx8(dst: u8, base: u8, soff: u8, byte_off: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        ((soff as u32) << 25) | (byte_off & 0x1F_FFFF),
    ]
}

const fn s_load_dwordx4_soff(dst: u8, base: u8, soff: u8, byte_off: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        ((soff as u32) << 25) | (byte_off & 0x1F_FFFF),
    ]
}

fn analyze_native(native_prog: &NativeProgram) -> Plan {
    let p = ir::build(&native_prog.code, native_prog.wave64, native_prog.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native_prog.layout, native_prog.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, native_prog).expect("io::raise");
    rayquery::analyze(&lower::Parts {
        native: native_prog,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
}

fn lowered_native_full(native_prog: &NativeProgram) -> lower::Lowered {
    let p = ir::build(&native_prog.code, native_prog.wave64, native_prog.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native_prog.layout, native_prog.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, native_prog).expect("io::raise");
    lower::lower(&lower::Parts {
        native: native_prog,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lowered")
}

fn lowered_native(native_prog: &NativeProgram) -> (Vec<u8>, super::RayQueries) {
    let l = lowered_native_full(native_prog);
    (l.dxil, l.ray_queries)
}

fn assert_dxil_valid(dxil: &[u8]) {
    let mut copy = dxil.to_vec();
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut copy).expect("dxil.dll accepts lowered shader"),
        Err(e) => eprintln!("no dxil.dll ({e}): skipped"),
    }
}

#[derive(Clone, Copy)]
enum MaskMode {
    AndConst(u32),
    CmpNeZero,
    DynamicReg,
    ShiftedKindNe7(u32),
    ShiftedNonKindGuard,
    ShiftedUnrelatedAnd7Guard,
}

#[derive(Clone, Copy)]
enum BvhVariant {
    Normal,
    Mask(MaskMode),
    InvariantTMax {
        with_tmin: bool,
    },
    LiveOutOriginDir,
    OuterLoopExitBackedge,
    OpacityCullInverted,
    PostLoopAttrLoad,
    InlineNestedSaveExec,
    ShadowNonOpaqueStateMask,
    UnrecognizedCallbackCommit,
    BlocksMergeEdges,
    BlocksNonDominatingMaskBail,
    BlocksExecMaskedCommit,
    BlocksStagedCndmaskCommit,
    BlocksAmbiguousRawAndCndmaskCommit,
    BlocksBogusTriMergeCallbackArm,
    BlocksNonDomGuardedMoveBail,
    BlocksNestedInnerMergeCommit {
        with_mask: bool,
    },
    BlocksMixedMaskedAndOldArmBail,
    BlocksWaterfallInCallback {
        restore_merge_exec: bool,
    },
    OpaqueOnlyTriMergeMove,
    AmbiguousTriMergeGuardedMove,
    BlocksWithParamArmAndDeadMaskPhi,
    BlocksPhiToPhiParamChain,
    MutatedOriginBackedge,
    NonCallbackOpacityCullExecGuard,
    BlocksInconsistentMergePhi,
    InlineUnbracketedInnerExec,
    MultiHopLiveOutDiamond {
        overwrite_fallthrough: bool,
    },
    BlocksInnerWaterfall {
        restore_cb_exec: bool,
        restore_wrong_outer_exec: bool,
    },
}

fn emit_branch_rel(w: &mut Vec<u32>, op: u32, target_word: usize) {
    let next_word = w.len() + 1;
    let rel = target_word as isize - next_word as isize;
    w.push(sopp(op, rel as i16));
}

fn patch_branch_rel(w: &mut [u32], branch_idx: usize, op: u32, target_word: usize) {
    let next_word = branch_idx + 1;
    let rel = target_word as isize - next_word as isize;
    w[branch_idx] = sopp(op, rel as i16);
}

fn bvh64_variant_program(variant: BvhVariant) -> Vec<u32> {
    let mut w = Vec::new();
    // B0 pre-loop setup
    w.push(s_mov_b32(5, 128)); // s5 = 0
    w.extend(s_load_dwordx4(8, 4, 0x0)); // s[8:11] = TLAS
    w.extend(s_load_dwordx4(12, 4, 0x20)); // s[12:15] = UAV
    w.extend([sop2(0x0E, 18, 8, 255), 0xFFFF_FF00]); // s_and_b32 s18, s8, 0xffffff00 (`tlas_lo`)
    w.push(sop2(0x21, 16, 8, 128 + 8)); // s_lshr_b64 s[16:17], s[8:9], 8
    w.push(vop1(0x01, 14, 16)); // v14 = base_lo
    w.push(vop1(0x01, 15, 17)); // v15 = base_hi
    w.push(vop1(0x01, 2, c_int(0))); // v2 = 0
    w.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]); // v3 = tmax = 100.0
    for k in 4..=6 {
        w.push(vop1(0x01, k, c_int(0))); // origin = 0
    }
    for k in 7..=12 {
        w.push(vop1(0x01, k, 242)); // dir / inv_dir = 1.0
    }
    w.push(vop1(0x01, 13, c_int(0))); // v13 = cur_node = 0
    w.push(vop1(0x01, 31, c_int(0))); // v31 = flags/acc = 0
    w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3 (traverse)
    w.push(vop1(0x01, 33, c_int(0))); // v33 = committed hit sentinel = 0
    w.push(vop1(0x01, 38, c_int(0))); // v38 = committed inst sentinel = 0
    w.push(vop1(0x01, 39, c_int(0))); // v39 = user callback accumulator = 0
    w.push(s_mov_b32(24, 128));
    w.push(0xBE99_0B81); // s_brev_b32 s25, 1
    w.push(s_mov_b32(26, 193)); // -1
    w.extend([s_mov_b32(27, 255), 0x8900_03FF]);
    w.push(s_mov_b32(20, 128)); // inner loop counter s20 = 0
    w.push(s_mov_b32(21, 128)); // outer loop counter s21 = 0
    if matches!(variant, BvhVariant::BlocksInnerWaterfall { .. }) {
        // Load two SRV descriptors (`0x30`, `0x40`) and pick per-lane into `v[40:43]` for inner waterfall.
        w.extend(s_load_dwordx4(28, 4, 0x30));
        w.extend(s_load_dwordx4(32, 4, 0x40));
        w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
        w.push(vopc(0xC4, c_int(16), 0)); // v_cmp_gt_u32 vcc_lo, 16, v0
        for k in 0..4u8 {
            w.push(vop1(0x01, 40 + k, (32 + k) as u16));
            w.push(vop2(0x01, 40 + k, (28 + k) as u16, 40 + k));
        }
        w.push(vop1(0x01, 44, c_int(0))); // pre-loop init for internal guarded v_mov_b32
    }
    if matches!(variant, BvhVariant::BlocksPhiToPhiParamChain) {
        // Two entry predecessors into B1 so `H0(s0)` remains lazy in `data_phis`
        // until `P1 -> P2 -> H0` propagation marks it read.
        w.push(vopc(0xC5, c_int(0), 0)); // v_cmp_ne_u32 vcc_lo, 0, v0
        let br_b0_b = w.len();
        w.push(0); // s_cbranch_vccz -> B0_b
        w.push(vop1(0x01, 40, c_int(0))); // B0_a leaves `s0` untouched (lazy `self.params`)
        let br_b1_from_a = w.len();
        w.push(0); // s_branch -> B1
        let b0_b_word = w.len();
        patch_branch_rel(&mut w, br_b0_b, 0x06, b0_b_word);
        w.push(sop1(0x03, 0, 128 + 5)); // B0_b sets `s0 = 5`
        let b1_word = w.len();
        patch_branch_rel(&mut w, br_b1_from_a, 0x02, b1_word);
    }
    if matches!(variant, BvhVariant::OuterLoopExitBackedge) {
        // Jump from B0 -> outer_hdr after inner loop? Wait: put B_outer right after B1 exit!
        // Jump from B0 -> B1 (loop_hdr) directly: B_outer will sit AFTER B1 and branch back to B1!
    }

    // Loop header (B1):
    let loop_hdr_word = w.len();
    w.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0))); // v_lshlrev_b64 v[16:17], 5, v[14:15]
    w.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13))); // v_add_co_u32 v1, vcc_lo, v16, v13
    w.push(vop1(0x01, 2, vgpr(17))); // v2 = ptr_hi
    w.extend([0xF19C_9F07, 0x0000_1301 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    w.extend(global_load_dwordx4(24, 1, 48)); // v[24:27]
    w.push(vop2(0x16, 28, c_int(3), 13)); // v_lshrrev_b32 v28, 3, v13
    w.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0))); // v_cmp_eq_u32 vcc_lo, 6, v13
    w.push(vop2(0x01, 29, vgpr(28), 13)); // cur_inst in v29
    w.push(vop2(0x01, 30, vgpr(13), 28)); // cur_tri in v30

    // Instance mask variants on dw0 (v24)
    match variant {
        BvhVariant::Mask(MaskMode::AndConst(k)) => {
            w.push(vop2(0x16, 28, c_int(24), 24)); // v28 = v24 >> 24
            w.extend([vop2(0x1B, 28, 255, 28), k]);
        }
        BvhVariant::Mask(MaskMode::CmpNeZero) => {
            w.push(vop2(0x16, 28, c_int(24), 24)); // v28 = v24 >> 24
            w.push(vopc(0xC5, c_int(0), 28)); // v_cmp_ne_u32 vcc_lo, 0, v28
        }
        BvhVariant::Mask(MaskMode::DynamicReg) => {
            w.push(vop2(0x16, 28, c_int(24), 24)); // v28 = v24 >> 24
            w.push(vop2(0x1B, 28, 0, 28)); // v_and_b32 v28, s0, v28 (pre-loop constant s0)
        }
        BvhVariant::Mask(MaskMode::ShiftedKindNe7(shift)) => {
            w.push(vop2(0x1B, 43, c_int(7), 13)); // v43 = cur_node & 7 (v_kind)
            w.push(vopc(0xC5, c_int(7), 43)); // v_cmp_ne_u32 vcc_lo, 7, v_kind
            w.push(vop2(0x16, 28, c_int(shift), 24)); // v28 = v24 >> shift
            w.push(vop2(0x01, 44, c_int(0), 43)); // placeholder overwritten next
            w.pop();
            w.extend(vop3(0x101, 44, c_int(0), c_int(1), 106)); // v_cndmask_b32 v44, 0, 1, vcc_lo
            w.push(vop2(0x1B, 28, vgpr(28), 44)); // v_and_b32 v28, v28, v44
        }
        BvhVariant::Mask(MaskMode::ShiftedNonKindGuard) => {
            w.push(vopc(0xC5, c_int(0), 0)); // arbitrary non-kind comparison `0 != v0`
            w.push(vop2(0x16, 28, c_int(30), 24)); // v28 = v24 >> 30
            w.extend(vop3(0x101, 44, c_int(0), c_int(1), 106)); // v_cndmask_b32 v44, 0, 1, vcc_lo
            w.push(vop2(0x1B, 28, vgpr(28), 44)); // v_and_b32 v28, v28, v44
        }
        BvhVariant::Mask(MaskMode::ShiftedUnrelatedAnd7Guard) => {
            w.push(vop2(0x1B, 43, c_int(7), 0)); // v43 = v0 & 7 (unrelated VGPR, not cur_node v13)
            w.push(vopc(0xC5, c_int(7), 43)); // v_cmp_ne_u32 vcc_lo, 7, v43
            w.push(vop2(0x16, 28, c_int(30), 24)); // v28 = v24 >> 30
            w.extend(vop3(0x101, 44, c_int(0), c_int(1), 106)); // v_cndmask_b32 v44, 0, 1, vcc_lo
            w.push(vop2(0x1B, 28, vgpr(28), 44)); // v_and_b32 v28, v28, v44
        }
        _ => {
            w.push(vop2(0x16, 28, c_int(24), 24)); // v28 = v24 >> 24
            w.extend([vop2(0x1B, 28, 255, 28), 0xFF]);
        }
    }

    // `v_bfi_b32` cull/flags on v31
    w.push(vop2(0x09, 34, c_int(1), 25)); // v34 = 1 * v25
    w.push(vop2(0x1B, 34, c_int(3), 34));
    w.push(vop2(0x1C, 34, c_int(0), 34));
    w.push(vop2(0x1A, 34, c_int(2), 34));
    w.extend(vop3(0x14A, 31, c_int(60), vgpr(34), vgpr(31)));
    w.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2))); // v_bfe_i32 v28, v31, 2, 2

    // Triangle hit: inv_d in v35, v_t in v28
    w.push(vop1(0x2A, 35, vgpr(20))); // v_rcp_f32 v35, v20
    w.push(vop2(0x08, 28, vgpr(35), 19)); // v_mul_f32 v28, v35, v19 (v_t)

    let emit_tmin = !matches!(variant, BvhVariant::InvariantTMax { with_tmin: false });
    if emit_tmin {
        w.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0))); // 0 > t -> tmin=0
    }
    w.push(vopc(0x01, vgpr(28), 3)); // v_cmp_lt_f32 vcc_lo, v28, v3 (t < tmax)

    // Precompute cur_tri sentinel copy before overwriting v28/v30
    w.push(vop1(0x01, 36, vgpr(30))); // v36 = cur_tri copy
    let mut br_to_latch: Option<usize> = None;
    match variant {
        BvhVariant::OpacityCullInverted => {
            // `op = v_and_or_b32(v24, 1, 0)`; `v_cmp_eq_u32 vcc_lo, 1, op`; `s_cbranch_vccnz skip`!
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccnz -> skip_commit (falls through on op != 1 -> CULL_OPAQUE!)
            // Accept block (falls through when op != 1): commit tmax & sentinel
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(vop1(0x01, 33, vgpr(36)));
            let skip_word = w.len();
            patch_branch_rel(&mut w, br_skip, 0x07, skip_word); // s_cbranch_vccnz
        }
        BvhVariant::InlineNestedSaveExec => {
            // Split B_tri -> B_tri_accept (`search_blk != header`) -> B_latch
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo (outer save)
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            // Inner nested save/restore around direct v_mov_b32 commit!
            w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
            w.push(vop1(0x01, 3, vgpr(28))); // v_mov_b32 v3, v28 (GuardBool!)
            w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19 (inner restore!)
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (outer restore!)
        }
        BvhVariant::ShadowNonOpaqueStateMask => {
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip);
            // Loop-invariant v3 (tmax); non-opaque commits via v_state = 0 (`0 vs 3`) and cur_tri (`v33`).
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            w.push(vop1(0x01, 37, c_int(0))); // v37 = 0
            w.push(vop2(0x01, 32, c_int(3), 37)); // v_cndmask_b32 v32, 3, v37(0), vcc_lo
            w.push(vop2(0x01, 33, vgpr(33), 36)); // v_cndmask_b32 v33, v33, v36(cur_tri), vcc_lo
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        }
        BvhVariant::UnrecognizedCallbackCommit => {
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip);
            // Computes `v3 = v28 * dir_x` inside inline callback without valid CommitDecision!
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126));
            w.push(vopc(0xD5, c_int(1), 34));
            w.push(vop2(0x08, 3, vgpr(28), 7));
            w.push(sop1(0x03, 126, 18));
        }
        BvhVariant::BlocksMergeEdges => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch (separates B_tri from B_tri_accept!)
            br_to_latch = Some(br_skip_hit);
            // B_tri_accept (`search_blk != header`): save EXEC around non-opaque branch so `B_merge`
            // restores outer EXEC identically on opaque & callback arms!
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: compare cur_tri vs 0 -> branch to B_cb_skip vs fall-through to B_cb_commit
            w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_cb_skip
            // B_cb_commit: update v3 = v28 and v32 = 0
            w.push(vop1(0x01, 3, vgpr(28))); // committed tmax
            w.push(vop1(0x01, 32, c_int(0))); // abort state 0
            let br_end_commit = w.len();
            w.push(0); // s_branch -> B_merge
            // B_cb_skip: preserve v3 = v3, v32 = v32
            let skip_word = w.len();
            patch_branch_rel(&mut w, br_skip, 0x06, skip_word); // s_cbranch_vccz
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 32, vgpr(32)));
            // B_merge: restore saved outer EXEC BEFORE entering latch / exit!
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word); // s_cbranch_execz
            patch_branch_rel(&mut w, br_end_commit, 0x02, merge_word); // s_branch
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 32, vgpr(32)));
        }
        BvhVariant::BlocksNonDominatingMaskBail => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            // B_tri_accept (`search_blk != header`):
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(vopc(0xD5, c_int(1), 34));
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: s_cbranch_vccz B_cb_else
            w.push(vopc(0xC5, c_int(0), 36));
            let br_else = w.len();
            w.push(0);
            // B_cb_then (non-dominating!): compute mask in vcc_lo & commit via v_cndmask_b32!
            w.push(vopc(0x01, c_int(0), 28)); // non-dominating vcc_lo!
            w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 using non-dominating vcc_lo
            let br_end_then = w.len();
            w.push(0);
            // B_cb_else:
            let else_word = w.len();
            patch_branch_rel(&mut w, br_else, 0x06, else_word);
            w.push(vop1(0x01, 3, vgpr(3)));
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            patch_branch_rel(&mut w, br_end_then, 0x02, merge_word);
            w.push(vop1(0x01, 3, vgpr(3)));
        }
        BvhVariant::BlocksExecMaskedCommit => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry (Blocks): inner EXEC mask around direct v_mov_b32 commit!
            w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
            w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
            w.push(vop1(0x01, 3, vgpr(28))); // Pattern C direct move under EXEC mask!
            w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(3)));
        }
        BvhVariant::BlocksStagedCndmaskCommit => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            // DXC pattern: stage `cur_tri` (`v36`) & `cur_inst` (`v29`) into scratch VGPRs `v41`/`v42`
            // in `search_blk` BEFORE `v_cmpx_ne_u32`, conditionally overwrite them via `v_cndmask_b32`
            // in the callback, then copy the `tri_merge_block` PHIs into header registers `v3`/`v33`/`v38`.
            w.push(vop1(0x01, 41, vgpr(36))); // v41 = staged cur_tri
            w.push(vop1(0x01, 42, vgpr(29))); // v42 = staged cur_inst
            w.push(vop1(0x01, 43, vgpr(28))); // v43 = staged v_t
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry (Blocks): compute commit mask & conditionally select old vs candidate.
            w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
            w.push(vop2(0x01, 43, vgpr(3), 28)); // v_cndmask_b32 v43, v3(old_t), v28(cand_t), vcc_lo
            w.push(vop2(0x01, 41, vgpr(33), 36)); // v_cndmask_b32 v41, v33(old_tri), v36(cand_tri), vcc_lo
            w.push(vop2(0x01, 42, vgpr(38), 29)); // v_cndmask_b32 v42, v38(old_inst), v29(cand_inst), vcc_lo
            // B_merge: restore EXEC and move merge PHIs into header registers!
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(43)));
            w.push(vop1(0x01, 33, vgpr(41)));
            w.push(vop1(0x01, 38, vgpr(42)));
        }
        BvhVariant::BlocksAmbiguousRawAndCndmaskCommit => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.push(vop1(0x01, 41, vgpr(36))); // staged cur_tri
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // Mix `v_cndmask_b32` for tmax with an unconditional raw `v_mov_b32` of cur_tri!
            w.push(vopc(0xC5, c_int(0), 36));
            w.push(vop2(0x01, 3, vgpr(3), 28)); // Pattern B (`Mask`)
            w.push(vop1(0x01, 41, vgpr(36))); // Unconditional raw candidate copy on callback arm!
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18));
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 33, vgpr(41)));
        }
        BvhVariant::BlocksBogusTriMergeCallbackArm => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.push(vop1(0x01, 41, vgpr(36))); // staged cur_tri in search_blk
            w.push(vop1(0x01, 43, vgpr(28))); // staged v_t in search_blk
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: valid Pattern B commit for tmax, but bogus unvalidated cndmask for cur_tri!
            w.push(vopc(0xC5, c_int(0), 36));
            w.push(vop2(0x01, 43, vgpr(3), 28)); // valid Pattern B for tmax
            w.push(vop1(0x01, 40, c_int(7))); // bogus constant 7
            w.push(vop2(0x01, 41, vgpr(33), 40)); // bogus v_cndmask_b32(old_tri, 7, vcc_lo)
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18));
            w.push(vop1(0x01, 3, vgpr(43)));
            w.push(vop1(0x01, 33, vgpr(41)));
        }
        BvhVariant::BlocksNonDomGuardedMoveBail => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: diamond split inside callback so cb_preds.len() >= 2.
            w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
            let br_cb_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_cb_skip
            // B_cb_commit (non-dominating callback arm): unconditionally commits cur_tri,
            // then uses an inner EXEC-guarded v_mov_b32 on tmax (v3 = v28 under v29 != 0).
            w.push(vop1(0x01, 33, vgpr(36)));
            w.push(vopc(0xC5, c_int(0), 29)); // v_cmp_ne_u32 vcc_lo, 0, v29
            w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
            w.push(vop1(0x01, 3, vgpr(28))); // inner-guarded v_mov_b32 v3, v28
            w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
            let br_commit_to_merge = w.len();
            w.push(0); // s_branch -> B_merge
            // B_cb_skip:
            let cb_skip_word = w.len();
            patch_branch_rel(&mut w, br_cb_skip, 0x06, cb_skip_word);
            w.push(vop1(0x01, 40, c_int(0))); // leave v3 and v33 at pre-callback values
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            patch_branch_rel(&mut w, br_commit_to_merge, 0x02, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 33, vgpr(33)));
        }
        BvhVariant::BlocksNestedInnerMergeCommit { with_mask } => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.push(vop1(0x01, 41, vgpr(33))); // pre-callback old cur_tri
            w.push(vop1(0x01, 43, vgpr(3))); // pre-callback old tmax
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: inner diamond inside callback joining at B_cb_inner_merge -> B_merge.
            w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
            let br_cb_else = w.len();
            w.push(0); // s_cbranch_vccz -> B_cb_else
            // B_cb_then:
            w.push(vop1(0x01, 41, vgpr(36))); // stage cand_tri
            if !with_mask {
                w.push(vop1(0x01, 43, vgpr(28))); // stage cand_t
            }
            let br_then_to_inner = w.len();
            w.push(0); // s_branch -> B_cb_inner_merge
            // B_cb_else:
            let cb_else_word = w.len();
            patch_branch_rel(&mut w, br_cb_else, 0x06, cb_else_word);
            w.push(vop1(0x01, 41, vgpr(33))); // stage old_tri
            if !with_mask {
                w.push(vop1(0x01, 43, vgpr(3))); // stage old tmax
            }
            // B_cb_inner_merge (single callback predecessor of B_merge):
            let inner_merge_word = w.len();
            patch_branch_rel(&mut w, br_then_to_inner, 0x02, inner_merge_word);
            if with_mask {
                w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
                w.push(vop2(0x01, 43, vgpr(3), 28)); // Pattern B cndmask for tmax
            } else {
                w.push(vop1(0x01, 40, c_int(0))); // keep B_cb_inner_merge as distinct block
            }
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(43)));
            w.push(vop1(0x01, 33, vgpr(41)));
        }
        BvhVariant::BlocksMixedMaskedAndOldArmBail => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.push(vop1(0x01, 43, vgpr(3))); // pre-callback old tmax
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: compute Pattern B `v_cndmask_b32` for tmax, then branch `cb_a` vs `cb_b`.
            w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
            w.push(vop2(0x01, 43, vgpr(3), 28)); // masked tmax candidate in dominating cb_entry
            w.push(vopc(0xC5, c_int(0), 29)); // v_cmp_ne_u32 vcc_lo, 0, v29
            let br_cb_b = w.len();
            w.push(0); // s_cbranch_vccz -> B_cb_b
            // B_cb_a: passes the `v_cndmask_b32` output into `B_merge`.
            w.push(vop1(0x01, 40, c_int(1)));
            let br_cb_a_to_merge = w.len();
            w.push(0); // s_branch -> B_merge
            // B_cb_b: preserves `old` tmax (`v3`) into `B_merge`.
            let cb_b_word = w.len();
            patch_branch_rel(&mut w, br_cb_b, 0x06, cb_b_word);
            w.push(vop1(0x01, 43, vgpr(3)));
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            patch_branch_rel(&mut w, br_cb_a_to_merge, 0x02, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(43)));
        }
        BvhVariant::BlocksWaterfallInCallback { restore_merge_exec } => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.push(vop1(0x01, 41, vgpr(36)));
            w.push(vop1(0x01, 43, vgpr(28)));
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo (outer search_blk EXEC)
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: inner Wave32 descriptor waterfall loop (`s_andn2_wrexec_b32; s_cbranch_execnz`)
            w.push(sop1(0x03, 19, 126)); // s_mov_b32 s19, exec_lo (callback EXEC)
            w.push(sop1(0x03, 22, 126)); // s_mov_b32 s22, exec_lo (remaining lanes)
            let wf_word = w.len();
            w.push(0x7E00_0000 | (23 << 17) | (0x02 << 9) | vgpr(36) as u32); // v_readfirstlane_b32 s23, v36
            w.push(vopc(0xD2, 23, 36)); // v_cmpx_eq_u32 exec_lo, s23, v36
            w.push(vop1(0x01, 40, 23)); // v_mov_b32 v40, s23
            w.push(sop1(0x47, 22, 22)); // s_andn2_wrexec_b32 s22, s22
            emit_branch_rel(&mut w, 0x09, wf_word); // s_cbranch_execnz -> wf_word
            // Restore callback EXEC and commit via `v_cndmask_b32`:
            w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
            w.push(vopc(0xC5, c_int(0), 40)); // v_cmp_ne_u32 vcc_lo, 0, v40
            w.push(vop2(0x01, 43, vgpr(3), 28));
            w.push(vop2(0x01, 41, vgpr(33), 36));
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            if restore_merge_exec {
                w.push(sop1(0x03, 126, 18)); // restore search_blk EXEC
            }
            w.push(vop1(0x01, 3, vgpr(43)));
            w.push(vop1(0x01, 33, vgpr(41)));
        }
        BvhVariant::OpaqueOnlyTriMergeMove => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34 (nonop = v34 != 1)
            // Non-opaque inline callback does nothing (Never commits!)
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (`end` of inline cb -> tri_merge_block)
            // Opaque-only guarded commit in tri_merge_block (`v34 == 1`, disjoint from `nonop`!)
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34
            w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
            w.push(vop1(0x01, 3, vgpr(28))); // opaque-only tmax commit
            w.push(vop1(0x01, 33, vgpr(36))); // opaque-only cur_tri commit
            w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
        }
        BvhVariant::AmbiguousTriMergeGuardedMove => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            w.push(sop1(0x03, 126, 18)); // end of inline cb -> tri_merge_block
            // Ambiguous condition computed AFTER callback (`cur_tri != 0`) mixing opaque + non-opaque:
            w.push(vopc(0xC5, c_int(0), 36));
            w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(sop1(0x03, 126, 19));
        }
        BvhVariant::BlocksWithParamArmAndDeadMaskPhi => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126));
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: compare cur_tri vs 0 -> branch to B_cb_skip vs B_cb_commit
            w.push(vopc(0xC5, c_int(0), 36));
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_cb_skip
            // B_cb_commit: update v3 = v28, v39 = s0 (lazy param!), and set vcc_lo dead mask arm!
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(vop1(0x01, 39, 0)); // v_mov_b32 v39, s0 (`self.params` arm!)
            w.push(vopc(0xC5, c_int(0), 36)); // dead vcc_lo in B_cb_commit
            let br_end_commit = w.len();
            w.push(0);
            // B_cb_skip: v3 = v3, v39 = v39, dead vcc_lo arm in B_cb_skip
            let skip_word = w.len();
            patch_branch_rel(&mut w, br_skip, 0x06, skip_word);
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 39, vgpr(39)));
            w.push(vopc(0xC2, c_int(0), 36)); // dead vcc_lo in B_cb_skip -> merge_block has unread vcc_lo PHI!
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            patch_branch_rel(&mut w, br_end_commit, 0x02, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 39, vgpr(39)));
        }
        BvhVariant::BlocksPhiToPhiParamChain => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry: branch to B_cb_skip_merge if cur_tri == 0
            w.push(vopc(0xC5, c_int(0), 36));
            let br_skip_merge = w.len();
            w.push(0); // s_cbranch_vccz -> B_cb_skip_merge
            // B_cb_branch: branch to B_cb_outer_else if cur_tri == 2
            w.push(vopc(0xC2, c_int(2), 36));
            let br_outer_else = w.len();
            w.push(0); // s_cbranch_vccnz -> B_cb_outer_else
            // B_cb_then: branch to B_cb_inner_b if cur_tri != 1
            w.push(vopc(0xC2, c_int(1), 36));
            let br_inner_b = w.len();
            w.push(0); // s_cbranch_vccz -> B_cb_inner_b
            // B_cb_inner_a: leaves entry root constant `s0` untouched (lazy `self.params` arm!)
            w.push(vop1(0x01, 40, c_int(2)));
            let br_inner_join = w.len();
            w.push(0); // s_branch -> B_cb_inner_join
            // B_cb_inner_b: overwrites `s0 = 7` so B_cb_inner_join creates PHI P2(entry s0, 7)
            let inner_b_word = w.len();
            patch_branch_rel(&mut w, br_inner_b, 0x06, inner_b_word);
            w.push(sop1(0x03, 0, 128 + 7));
            // B_cb_inner_join: P2 = phi(s0, 7) is NOT read by any instruction here;
            // it flows only into P1 at B_cb_outer_join!
            let inner_join_word = w.len();
            patch_branch_rel(&mut w, br_inner_join, 0x02, inner_join_word);
            w.push(vop1(0x01, 40, c_int(1)));
            let br_outer_join = w.len();
            w.push(0); // s_branch -> B_cb_outer_join
            // B_cb_outer_else: overwrites `s0 = 11` so B_cb_outer_join creates PHI P1(P2, 11)
            let outer_else_word = w.len();
            patch_branch_rel(&mut w, br_outer_else, 0x07, outer_else_word);
            w.push(sop1(0x03, 0, 128 + 11));
            // B_cb_outer_join: P1 = phi(P2, 11) is read by `v_or_b32`, whose result
            // (not P1/P2) becomes `acc.next_val` at B_merge, and commits `v3 = v28`.
            let outer_join_word = w.len();
            patch_branch_rel(&mut w, br_outer_join, 0x02, outer_join_word);
            w.push(vop2(0x1C, 39, 0, 39)); // v_or_b32 v39, s0(P1), v39
            w.push(vop1(0x01, 3, vgpr(28))); // commit tmax
            let br_commit_to_merge = w.len();
            w.push(0); // s_branch -> B_merge
            // B_cb_skip_merge: keeps old v3 and old v39 -> second Pattern A pred of B_merge
            let skip_merge_word = w.len();
            patch_branch_rel(&mut w, br_skip_merge, 0x06, skip_merge_word);
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 39, vgpr(39)));
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            patch_branch_rel(&mut w, br_commit_to_merge, 0x02, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 39, vgpr(39)));
        }
        BvhVariant::MutatedOriginBackedge => {
            // Mutate v4 (`origin.x`) in loop body (B1/search_blk outside hit_and_cb_blocks) via v_add + v_cndmask!
            w.push(vop2(0x03, 44, c_int(128 + 1), 4)); // v_add_f32 v44, 1.0(const/int 1), v4
            w.push(vop2(0x01, 45, vgpr(4), 44)); // v_cndmask_b32 v45, v4, v44, vcc_lo
            w.push(vop2(0x01, 3, vgpr(3), 28)); // normal tmax commit
            w.push(vop2(0x01, 33, vgpr(33), 36));
        }
        BvhVariant::NonCallbackOpacityCullExecGuard => {
            // In search_blk (`nonop_idx == None`): opacity cull branch via `v_and_or_b32` + `s_cbranch_vccnz skip`,
            // PLUS `s_and_saveexec` commit guard (`st.guards[search_blk][ci] = Some(...)`) around tmax & sentinel!
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccnz -> skip_commit (falls through on op != 1 -> CULL_OPAQUE!)
            w.push(vopc(0x01, vgpr(28), 3)); // v_cmp_lt_f32 vcc_lo, v28, v3
            w.push(sop1(0x3C, 18, 106)); // s_and_saveexec_b32 s18, vcc_lo -> inst_guard Some(...)!
            w.push(vop1(0x01, 3, vgpr(28))); // committed under BOTH reach & inst_guard!
            w.push(vop1(0x01, 33, vgpr(36)));
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            let skip_word = w.len();
            patch_branch_rel(&mut w, br_skip, 0x07, skip_word); // s_cbranch_vccnz
        }
        BvhVariant::BlocksInconsistentMergePhi => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126));
            w.push(vopc(0xD5, c_int(1), 34));
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            w.push(vopc(0xC5, c_int(0), 36));
            let br_commit = w.len();
            w.push(0); // s_cbranch_vccnz -> B_cb_commit
            // B_cb_skip (pred 0): passes bogus constant 99 instead of old tmax (triggers `invalid = true` first!)
            w.push(vop1(0x01, 3, c_int(128 + 10)));
            let br_end_skip = w.len();
            w.push(0);
            // B_cb_commit (pred 1): passes v28 (`cand_t`, populates `commits` after pred 0!)
            let commit_word = w.len();
            patch_branch_rel(&mut w, br_commit, 0x07, commit_word);
            w.push(vop1(0x01, 3, vgpr(28)));
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            patch_branch_rel(&mut w, br_end_skip, 0x02, merge_word);
            w.push(sop1(0x03, 126, 18));
            w.push(vop1(0x01, 3, vgpr(3)));
        }
        BvhVariant::InlineUnbracketedInnerExec => {
            let br_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip);
            // Missing `s_mov_b32 s18, exec_lo` before `v_cmpx_ne_u32` -> `saved_exec` is `None`!
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            // Inner save via plain `s_mov_b32` + restore `s_mov_b32 exec_lo, s19`:
            w.push(sop1(0x03, 19, 126));
            w.push(vopc(0xD2, c_int(0), 36));
            w.push(sop1(0x03, 126, 19)); // Must NOT truncate callback here when `saved_exec` is None!
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(sop1(0x03, 126, 18));
        }
        BvhVariant::BlocksInnerWaterfall {
            restore_cb_exec,
            restore_wrong_outer_exec,
        } => {
            let br_skip_hit = w.len();
            w.push(0); // s_cbranch_vccz -> B_latch
            br_to_latch = Some(br_skip_hit);
            w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
            w.push(sop1(0x03, 18, 126)); // s_mov_b32 s18, exec_lo (outer save)
            w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
            let br_merge = w.len();
            w.push(0); // s_cbranch_execz -> B_merge
            // B_cb_entry (cb_head): save callback entry EXEC in s40
            w.push(sop1(0x03, 40, 126)); // s_mov_b32 s40, exec_lo
            w.push(vop1(0x01, 44, c_int(0))); // internal scratch move in cb_head
            // B_wf: inner Wave32 descriptor waterfall loop inside CallbackKind::Blocks
            let wf_word = w.len();
            for k in 0..4u8 {
                w.push(0x7E00_0000 | ((36 + k as u32) << 17) | (0x02 << 9) | vgpr(40 + k) as u32);
            }
            w.extend(vop3(0x0E2, 22, 36, vgpr(40), 0)); // v_cmp_eq_u64_e64 s22, s[36:37], v[40:41]
            w.extend(vop3(0x0E2, 23, 38, vgpr(42), 0)); // v_cmp_eq_u64_e64 s23, s[38:39], v[42:43]
            w.push(sop2(0x0E, 22, 22, 23)); // s_and_b32 s22, s22, s23
            w.push(sop1(0x3C, 22, 22)); // s_and_saveexec_b32 s22, s22
            w.extend([0xE030_1000, 0x8000_0000 | ((36 >> 2) << 16) | (45 << 8)]); // buffer_load_dword v45, v0, s[36:39], 0 offen
            w.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
            w.push(sop2(0x12, 126, 126, 22)); // s_xor_b32 exec_lo, exec_lo, s22
            emit_branch_rel(&mut w, 0x09, wf_word); // s_cbranch_execnz -> B_wf
            // B_after_wf: restore callback EXEC (when `restore_cb_exec`), run internal guarded move, commit!
            if restore_cb_exec {
                w.push(sop1(0x03, 126, 40)); // s_mov_b32 exec_lo, s40 (cb_head entry EXEC!)
            } else if restore_wrong_outer_exec {
                w.push(sop1(0x03, 126, 18)); // wrong: restores outer search_blk EXEC (unguarded, fails Invariant 4!)
            }
            w.push(vopc(0xC5, c_int(0), 45)); // v_cmp_ne_u32 vcc_lo, 0, v45
            w.push(sop1(0x3C, 41, 106)); // s_and_saveexec_b32 s41, vcc_lo
            w.push(vop1(0x01, 44, c_int(0))); // internal guarded v_mov_b32 (must skip cleanly!)
            w.push(sop1(0x03, 126, 41)); // s_mov_b32 exec_lo, s41
            w.push(vop1(0x01, 3, vgpr(28))); // Pattern C commit move after waterfall!
            // B_merge:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            w.push(vop1(0x01, 3, vgpr(3)));
        }
        _ => {
            // Normal cndmask commits (skipped for Shadow/InvariantTMax on v3!)
            if !matches!(variant, BvhVariant::InvariantTMax { .. }) {
                w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3, v28, vcc_lo
            }
            w.push(vop2(0x01, 33, vgpr(33), 36)); // v_cndmask_b32 v33, v33, v36(cur_tri), vcc_lo
            if matches!(variant, BvhVariant::PostLoopAttrLoad) {
                w.push(vop2(0x01, 38, vgpr(38), 29)); // v_cndmask_b32 v38, v38, v29(cur_inst), vcc_lo
            }
        }
    }
    if let Some(br_skip) = br_to_latch {
        let latch_word = w.len();
        patch_branch_rel(&mut w, br_skip, 0x06, latch_word); // s_cbranch_vccz -> B_latch
    }

    // Back-edges
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    if matches!(variant, BvhVariant::LiveOutOriginDir) {
        w.push(vop1(0x01, 4, vgpr(4))); // origin.x header PHI
        w.push(vop1(0x01, 7, vgpr(7))); // dir.x header PHI
    } else if matches!(variant, BvhVariant::MutatedOriginBackedge) {
        w.push(vop1(0x01, 4, vgpr(45))); // mutated origin.x back-edge!
    } else if matches!(
        variant,
        BvhVariant::BlocksWithParamArmAndDeadMaskPhi | BvhVariant::BlocksPhiToPhiParamChain
    ) {
        w.push(vop1(0x01, 39, vgpr(39))); // accumulator back-edge!
    }
    if matches!(
        variant,
        BvhVariant::ShadowNonOpaqueStateMask | BvhVariant::BlocksMergeEdges
    ) {
        // Latch state check via v_cmp_ne_u32 (keeps outer EXEC active into B_exit!)
        w.push(vopc(0xC5, c_int(3), 32));
        w.push(vop1(0x01, 32, vgpr(32)));
    }
    w.push(sop2(0x00, 20, 20, 128 + 1)); // s_add_u32 s20, s20, 1
    w.push(sopc(0x0A, 20, 128 + 2)); // s_cmp_lt_u32 s20, 2
    emit_branch_rel(&mut w, 0x05, loop_hdr_word); // s_cbranch_scc1 loop_hdr

    if matches!(variant, BvhVariant::OuterLoopExitBackedge) {
        // Exit of inner BVH loop IS the outer loop's conditional back-edge block (`rpo[exit]`? Wait:
        // to make `q.exit` have `rpo[exit] < rpo[latch]`, insert `B_outer` BEFORE `B1`!).
    }

    // Exit (B_exit): store results
    match variant {
        BvhVariant::InvariantTMax { .. } | BvhVariant::ShadowNonOpaqueStateMask => {
            w.extend(buffer_store_dword(33, 12)); // store committed tri sentinel (v33), v3 unused/invariant
        }
        BvhVariant::LiveOutOriginDir => {
            w.extend(buffer_store_dword(3, 12));
            w.extend(buffer_store_dword(4, 12)); // live-out origin.x
            w.extend(buffer_store_dword(7, 12)); // live-out dir.x
        }
        BvhVariant::MutatedOriginBackedge => {
            w.extend(buffer_store_dword(3, 12));
            w.extend(buffer_store_dword(45, 12)); // live-out mutated origin.x back-edge value
        }
        BvhVariant::BlocksWithParamArmAndDeadMaskPhi | BvhVariant::BlocksPhiToPhiParamChain => {
            w.extend(buffer_store_dword(3, 12));
            w.extend(buffer_store_dword(39, 12)); // live-out accumulator using `s0` param arm
        }
        BvhVariant::OpaqueOnlyTriMergeMove | BvhVariant::NonCallbackOpacityCullExecGuard => {
            w.extend(buffer_store_dword(33, 12));
        }
        BvhVariant::PostLoopAttrLoad => {
            // Committed attribute load: `tlas_lo + ((hit_inst_phi >> 3) << 6) + 48` (`AttrKind::InstanceId`).
            w.push(vop2(0x16, 40, c_int(3), 38)); // v40 = v38 >> 3
            w.push(vop1(0x01, 41, c_int(0))); // v41 = 0
            w.extend(vop3(0x2FF, 40, c_int(6), vgpr(40), c_int(0))); // v[40:41] = v[40:41] << 6
            w.extend(vop3b_vcc(0x30F, 40, 18, vgpr(40))); // v_add_co_u32 v40, vcc_lo, s18(tlas_lo), v40
            w.push(vop1(0x01, 41, 9)); // v41 = s9 (tlas_hi)
            w.extend(global_load_dword(42, 40, 48));
            w.extend(buffer_store_dword(42, 12));
        }
        BvhVariant::MultiHopLiveOutDiamond { overwrite_fallthrough } => {
            w.extend(buffer_store_dword(3, 12));
            // Top kill diamond on `c_kill = (v0 == 1)`: fallthrough overwrites `v35` when
            // `overwrite_fallthrough` is true; skip arm keeps loop `v35` (`inv_d` in tri_block).
            w.push(vopc(0xC2, c_int(1), 0)); // v_cmp_eq_u32 vcc_lo, 1, v0
            w.push(s_mov_b32(25, 106)); // s25 = c_kill
            let br_top_skip = w.len();
            w.push(0); // s_cbranch_vccz -> B_top_skip
            if overwrite_fallthrough {
                w.push(vop1(0x01, 35, c_int(7))); // overwrite v35 on fallthrough (c_kill == true)
            } else {
                w.push(vop1(0x01, 40, c_int(7))); // omit fallthrough overwrite -> v35 remains live!
            }
            let br_top_join = w.len();
            w.push(0); // s_branch -> B_top_join
            let top_skip_word = w.len();
            patch_branch_rel(&mut w, br_top_skip, 0x06, top_skip_word);
            w.push(vop1(0x01, 40, c_int(8))); // skip block keeps loop v35
            let top_join_word = w.len();
            patch_branch_rel(&mut w, br_top_join, 0x02, top_join_word);
            // Branch on saved `c_kill` (`s25`) so only `c_kill == true` forwards `v35` into hop chain.
            w.push(s_mov_b32(106, 25)); // s_mov_b32 vcc_lo, s25
            let br_j1_alt = w.len();
            w.push(0); // s_cbranch_vccz -> B_j1_alt
            w.push(vop1(0x01, 40, c_int(9))); // B_j1_pass (`st.reach == c_kill`)
            let br_j1 = w.len();
            w.push(0); // s_branch -> B_j1
            let j1_alt_word = w.len();
            patch_branch_rel(&mut w, br_j1_alt, 0x06, j1_alt_word);
            w.push(vop1(0x01, 35, c_int(10))); // constant on !c_kill
            let j1_word = w.len();
            patch_branch_rel(&mut w, br_j1, 0x02, j1_word);
            // 14 forward PHI skip-diamond hops (>6 hops and >12 literals so old cap=12 would drop `c_kill`).
            for h in 0..14u32 {
                w.push(vopc(0xC2, c_int(20 + h), 0)); // v_cmp_eq_u32 vcc_lo, 20 + h, v0
                let br_h_skip = w.len();
                w.push(0); // s_cbranch_vccz -> B_h_join (carries v35 with `edge_extra = [!(v0 == 20+h)]`)
                w.push(vop1(0x01, 35, c_int(30 + h))); // constant overwrite on (v0 == 20+h)
                let h_join_word = w.len();
                patch_branch_rel(&mut w, br_h_skip, 0x06, h_join_word);
            }
            w.extend(buffer_store_dword(35, 12));
        }
        _ => {
            w.extend(buffer_store_dword(3, 12));
        }
    }
    w.push(0xBF81_0000); // s_endpgm
    w
}

#[test]
fn callback_blocks_merge_edges_lifts_and_validates_with_dxil() {
    let words = bvh64_variant_program(BvhVariant::BlocksMergeEdges);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let plan = analyze_native(&n);
    assert_eq!(plan.lifted, [1, 0], "BlocksMergeEdges lifted: {:?}", plan.counts().why);
    assert!(matches!(
        &plan.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::MergeEdges { commit_preds } if !commit_preds.is_empty()
    ));
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [1, 0]);
    assert_eq!(rq.why, None);
    assert_dxil_valid(&dxil);
}

#[test]
fn callback_blocks_non_dominating_mask_bails_cleanly() {
    let words = bvh64_variant_program(BvhVariant::BlocksNonDominatingMaskBail);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [0, 0], "non-dominating callback mask must bail cleanly");
    assert!(rq.why.is_some());
    assert!(!dxil.is_empty());
}

#[test]
fn pattern_c_blocks_exec_mask_opaque_only_and_ambiguous_tri_merge_validate_with_dxil() {
    let _g = HwRt::on(true);

    // 1. CallbackKind::Blocks with inner EXEC mask emits GuardBool (not Always) and validates.
    let w_exec = bvh64_variant_program(BvhVariant::BlocksExecMaskedCommit);
    let n_exec = NativeProgram { vgprs: 48, ..native(&w_exec) };
    let plan = analyze_native(&n_exec);
    assert_eq!(plan.lifted, [1, 0], "BlocksExecMaskedCommit: {:?}", plan.counts().why);
    assert!(matches!(
        plan.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::GuardBool(_)
    ));
    let (dxil, rq) = lowered_native(&n_exec);
    assert_eq!(rq.lifted, [1, 0]);
    assert_dxil_valid(&dxil);

    // 2. Opaque-only guarded move in tri_merge_block must NOT promote to Always non-opaque commit.
    let w_op = bvh64_variant_program(BvhVariant::OpaqueOnlyTriMergeMove);
    let n_op = NativeProgram { vgprs: 48, ..native(&w_op) };
    let plan_op = analyze_native(&n_op);
    assert_eq!(plan_op.lifted, [1, 0], "OpaqueOnlyTriMergeMove: {:?}", plan_op.counts().why);
    assert!(matches!(
        plan_op.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::Never
    ));
    let (dxil_op, rq_op) = lowered_native(&n_op);
    assert_eq!(rq_op.lifted, [1, 0]);
    assert_dxil_valid(&dxil_op);

    // 3. Ambiguous guarded move in tri_merge_block bails cleanly to software BVH.
    let w_amb = bvh64_variant_program(BvhVariant::AmbiguousTriMergeGuardedMove);
    let n_amb = NativeProgram { vgprs: 48, ..native(&w_amb) };
    let (dxil_amb, rq_amb) = lowered_native(&n_amb);
    assert_eq!(rq_amb.lifted, [0, 0]);
    assert!(rq_amb.why.is_some());
    assert!(!dxil_amb.is_empty());

    // 4. Staged `cur_tri`/`cur_inst` before `v_cmpx_ne_u32` + `v_cndmask_b32` in callback lifts cleanly.
    let w_staged = bvh64_variant_program(BvhVariant::BlocksStagedCndmaskCommit);
    let n_staged = NativeProgram { vgprs: 48, ..native(&w_staged) };
    let plan_staged = analyze_native(&n_staged);
    assert_eq!(plan_staged.lifted, [1, 0], "BlocksStagedCndmaskCommit: {:?}", plan_staged.counts().why);
    assert!(matches!(
        plan_staged.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::Mask { .. }
    ));
    let (dxil_staged, rq_staged) = lowered_native(&n_staged);
    assert_eq!(rq_staged.lifted, [1, 0]);
    assert_dxil_valid(&dxil_staged);

    // 5. Mixing `v_cndmask_b32` commit with unconditional raw candidate copy in callback still bails as ambiguous.
    let w_mix = bvh64_variant_program(BvhVariant::BlocksAmbiguousRawAndCndmaskCommit);
    let n_mix = NativeProgram { vgprs: 48, ..native(&w_mix) };
    let plan_mix = analyze_native(&n_mix);
    assert_eq!(plan_mix.lifted, [0, 0]);
    assert!(
        plan_mix
            .counts()
            .why
            .as_deref()
            .is_some_and(|w| w.contains("ambiguous multiple commit mechanisms")),
        "expected ambiguity rejection, got {:?}",
        plan_mix.counts().why
    );

    // 6. Wave32 descriptor waterfall inside `CallbackKind::Blocks` lifts when `tri_merge_block` restores `search_blk` EXEC.
    let w_wf = bvh64_variant_program(BvhVariant::BlocksWaterfallInCallback {
        restore_merge_exec: true,
    });
    let n_wf = NativeProgram { vgprs: 48, ..native(&w_wf) };
    let plan_wf = analyze_native(&n_wf);
    assert_eq!(plan_wf.lifted, [1, 0], "BlocksWaterfallInCallback: {:?}", plan_wf.counts().why);
    assert!(matches!(
        plan_wf.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::Mask { .. }
    ));
    let (dxil_wf, rq_wf) = lowered_native(&n_wf);
    assert_eq!(rq_wf.lifted, [1, 0]);
    assert_dxil_valid(&dxil_wf);

    // 7. Negative: without restoring `search_blk` EXEC in `tri_merge_block`, waterfall reach mismatch must still bail.
    let w_wf_bad = bvh64_variant_program(BvhVariant::BlocksWaterfallInCallback {
        restore_merge_exec: false,
    });
    let n_wf_bad = NativeProgram { vgprs: 48, ..native(&w_wf_bad) };
    let plan_wf_bad = analyze_native(&n_wf_bad);
    assert_eq!(plan_wf_bad.lifted, [0, 0]);
    assert!(
        plan_wf_bad
            .counts()
            .why
            .as_deref()
            .is_some_and(|w| w.contains("tri_merge_block move reach differs")),
        "expected tri_merge_block reach rejection, got {:?}",
        plan_wf_bad.counts().why
    );

    // 8. Negative: bogus callback arm in a `tri_merge_block` PHI must bail cleanly instead of
    //    inheriting `cand_kind` from the staged non-callback arm.
    let w_bogus_arm = bvh64_variant_program(BvhVariant::BlocksBogusTriMergeCallbackArm);
    let n_bogus_arm = NativeProgram { vgprs: 48, ..native(&w_bogus_arm) };
    let plan_bogus_arm = analyze_native(&n_bogus_arm);
    assert_eq!(plan_bogus_arm.lifted, [0, 0]);
    assert!(
        plan_bogus_arm
            .counts()
            .why
            .as_deref()
            .is_some_and(|w| w.contains("unrecognized callback arm in tri_merge_block PHI")),
        "expected bogus tri_merge_block PHI callback arm rejection, got {:?}",
        plan_bogus_arm.counts().why
    );

    // 9. Negative: inner EXEC-guarded `v_mov_b32` in a non-dominating callback arm feeding a
    //    `tri_merge_block` PHI must bail rather than dropping its guard via `strip_mov`.
    let w_nondom_guarded = bvh64_variant_program(BvhVariant::BlocksNonDomGuardedMoveBail);
    let n_nondom_guarded = NativeProgram { vgprs: 48, ..native(&w_nondom_guarded) };
    let plan_nondom_guarded = analyze_native(&n_nondom_guarded);
    assert_eq!(plan_nondom_guarded.lifted, [0, 0]);
    assert!(
        plan_nondom_guarded
            .counts()
            .why
            .as_deref()
            .is_some_and(|w| w.contains("tri_merge_block PHI")),
        "expected non-dominating inner EXEC-guarded move bail, got {:?}",
        plan_nondom_guarded.counts().why
    );

    // 10. Negative: nested `cb_inner_merge -> tri_merge_block` PHI committing a candidate value
    //     must bail cleanly rather than silently skipping `phi_kind == None`.
    for with_mask in [true, false] {
        let w_nested = bvh64_variant_program(BvhVariant::BlocksNestedInnerMergeCommit { with_mask });
        let n_nested = NativeProgram { vgprs: 48, ..native(&w_nested) };
        let plan_nested = analyze_native(&n_nested);
        assert_eq!(plan_nested.lifted, [0, 0]);
        assert!(
            plan_nested
                .counts()
                .why
                .as_deref()
                .is_some_and(|w| w.contains("tri_merge_block PHI")),
            "expected nested cb_inner_merge -> tri_merge_block PHI bail (with_mask={with_mask}), got {:?}",
            plan_nested.counts().why
        );
    }

    // 11. Negative: mixing a `v_cndmask_b32`/guarded callback arm with an old-value skip arm
    //     across `tri_merge_block` PHI arms must bail rather than dropping the arm branch.
    let w_mixed_cb = bvh64_variant_program(BvhVariant::BlocksMixedMaskedAndOldArmBail);
    let n_mixed_cb = NativeProgram { vgprs: 48, ..native(&w_mixed_cb) };
    let plan_mixed_cb = analyze_native(&n_mixed_cb);
    assert_eq!(plan_mixed_cb.lifted, [0, 0]);
    assert!(
        plan_mixed_cb
            .counts()
            .why
            .as_deref()
            .is_some_and(|w| {
                w.contains("mixed masked/guarded and skip/raw callback arms in tri_merge_block PHI")
                    || w.contains("post-merge commit flow uses conditional or modified move")
                    || w.contains("post-merge branch skips committed update")
            }),
        "expected mixed masked/skip callback arm bail, got {:?}",
        plan_mixed_cb.counts().why
    );
}

#[test]
fn callback_blocks_param_phi_arm_and_unread_mask_phi_lower_and_validate() {
    let words = bvh64_variant_program(BvhVariant::BlocksWithParamArmAndDeadMaskPhi);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [1, 0], "BlocksWithParamArmAndDeadMaskPhi: {:?}", rq.why);
    assert_eq!(rq.why, None);
    assert_dxil_valid(&dxil);
}

#[test]
fn callback_blocks_phi_to_phi_chain_propagates_lazy_param_arm() {
    let words = bvh64_variant_program(BvhVariant::BlocksPhiToPhiParamChain);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let lowered = lowered_native_full(&n);
    assert_eq!(lowered.ray_queries.lifted, [1, 0], "BlocksPhiToPhiParamChain: {:?}", lowered.ray_queries.why);
    assert_eq!(lowered.ray_queries.why, None);
    assert!(
        lowered.user_data.iter().any(|u| u.root == RootType::Constants && u.slot == 0 && u.dword == 0),
        "expected lazy root constant s0 to propagate across PHI-to-PHI chain, got user_data={:?}",
        lowered.user_data
    );
    assert_dxil_valid(&lowered.dxil);
}

#[test]
fn mutated_origin_backedge_is_not_zeroed_as_bvh_scratch() {
    let words = bvh64_variant_program(BvhVariant::MutatedOriginBackedge);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [0, 0], "mutated origin back-edge must never become DeadZero");
    assert!(rq.why.is_some());
    assert!(!dxil.is_empty());
}

#[test]
fn non_callback_opacity_cull_with_exec_guard_lifts_and_validates() {
    let words = bvh64_variant_program(BvhVariant::NonCallbackOpacityCullExecGuard);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let plan = analyze_native(&n);
    assert_eq!(plan.lifted, [1, 0], "NonCallbackOpacityCullExecGuard: {:?}", plan.counts().why);
    let flags = plan.query_list[0].const_ray_flags;
    assert_ne!(flags & ray_flag::CULL_OPAQUE, 0, "expected CULL_OPAQUE, got {flags:#x}");
    assert_eq!(flags & ray_flag::CULL_NON_OPAQUE, 0, "unexpected CULL_NON_OPAQUE: {flags:#x}");
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [1, 0]);
    assert_dxil_valid(&dxil);
}

#[test]
fn pattern_a_inconsistent_merge_phi_and_unbracketed_inline_cb_bail_cleanly() {
    let _g = HwRt::on(true);

    let w_phi = bvh64_variant_program(BvhVariant::BlocksInconsistentMergePhi);
    let n_phi = NativeProgram { vgprs: 48, ..native(&w_phi) };
    let (dxil_phi, rq_phi) = lowered_native(&n_phi);
    assert_eq!(rq_phi.lifted, [0, 0]);
    assert!(rq_phi.why.is_some());
    assert!(!dxil_phi.is_empty());

    let w_unb = bvh64_variant_program(BvhVariant::InlineUnbracketedInnerExec);
    let n_unb = NativeProgram { vgprs: 48, ..native(&w_unb) };
    let (dxil_unb, rq_unb) = lowered_native(&n_unb);
    assert_eq!(rq_unb.lifted, [0, 0]);
    assert!(rq_unb.why.is_some());
    assert!(!dxil_unb.is_empty());
}

#[test]
fn inline_callback_nested_saveexec_and_guard_bool_validate_with_dxil() {
    let words = bvh64_variant_program(BvhVariant::InlineNestedSaveExec);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let plan = analyze_native(&n);
    assert_eq!(plan.lifted, [1, 0], "Nested saveexec lifted: {:?}", plan.counts().why);
    assert!(matches!(
        &plan.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::GuardBool(_)
    ));
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [1, 0]);
    assert_dxil_valid(&dxil);
}

#[test]
fn shadow_ray_non_opaque_state_mask_commits_and_unrecognized_bails() {
    let words = bvh64_variant_program(BvhVariant::ShadowNonOpaqueStateMask);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let plan = analyze_native(&n);
    assert_eq!(plan.lifted, [1, 0], "Shadow non-opaque lifted: {:?}", plan.counts().why);
    let cb = plan.query_list[0].callback.as_ref().unwrap();
    assert!(cb.abort_on_commit, "shadow ray callback must detect abort_on_commit");
    assert!(matches!(cb.commit_decision, CommitDecision::Mask { .. }));
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [1, 0]);
    assert_dxil_valid(&dxil);

    // Unrecognized callback flowing candidate into committed header PHI must bail instead of `Never`.
    let bad_words = bvh64_variant_program(BvhVariant::UnrecognizedCallbackCommit);
    let bad_n = NativeProgram { vgprs: 48, ..native(&bad_words) };
    let (_, bad_rq) = lowered_native(&bad_n);
    assert_eq!(bad_rq.lifted, [0, 0]);
    assert!(bad_rq.why.is_some());
}

#[test]
fn loop_invariant_tmax_is_not_misidentified_as_tmin() {
    let words = bvh64_variant_program(BvhVariant::InvariantTMax { with_tmin: true });
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let plan = analyze_native(&n);
    assert_eq!(plan.lifted, [1, 0], "InvariantTMax lifted: {:?}", plan.counts().why);
    assert_eq!(plan.query_list[0].tmin, TMin::Zero);
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [1, 0]);
    assert_dxil_valid(&dxil);

    // Without an explicit TMin comparison, invariant `t < tmax` must NOT become `TMin::Value(tmax)`.
    let bad_words = bvh64_variant_program(BvhVariant::InvariantTMax { with_tmin: false });
    let bad_n = NativeProgram { vgprs: 48, ..native(&bad_words) };
    let bad_plan = analyze_native(&bad_n);
    assert_eq!(bad_plan.lifted, [0, 0]);
    assert!(bad_plan.counts().why.unwrap().contains("TMin"));
}

#[test]
fn instance_inclusion_mask_preserves_multi_bit_and_dynamic_masks() {
    let _g = HwRt::on(true);
    for (mode, expected) in [
        (MaskMode::AndConst(0x0F), InstanceMask::Const(0x0F)),
        (MaskMode::CmpNeZero, InstanceMask::Const(0xFF)),
        (MaskMode::ShiftedKindNe7(30), InstanceMask::Const(0x40)),
        (MaskMode::ShiftedKindNe7(31), InstanceMask::Const(0x80)),
    ] {
        let words = bvh64_variant_program(BvhVariant::Mask(mode));
        let n = NativeProgram { vgprs: 48, ..native(&words) };
        let plan = analyze_native(&n);
        assert_eq!(plan.lifted, [1, 0], "{:?}", plan.counts().why);
        assert_eq!(plan.query_list[0].instance_mask, expected);
        let (dxil, _) = lowered_native(&n);
        assert_dxil_valid(&dxil);
    }

    // Negative: `v_cndmask_b32(0, 1, non_kind_cmp)` and unrelated `(v0 & 7) != 7` guards must NOT
    // be accepted as an instance mask!
    for bad_mode in [MaskMode::ShiftedNonKindGuard, MaskMode::ShiftedUnrelatedAnd7Guard] {
        let bad_mask_words = bvh64_variant_program(BvhVariant::Mask(bad_mode));
        let bad_mask_n = NativeProgram { vgprs: 48, ..native(&bad_mask_words) };
        let bad_mask_plan = analyze_native(&bad_mask_n);
        assert_eq!(bad_mask_plan.lifted, [0, 0]);
        assert!(
            bad_mask_plan
                .counts()
                .why
                .as_deref()
                .is_some_and(|w| w.contains("cannot determine instance mask")),
            "expected instance mask rejection, got {:?}",
            bad_mask_plan.counts().why
        );
    }

    let dyn_words = bvh64_variant_program(BvhVariant::Mask(MaskMode::DynamicReg));
    let dyn_n = NativeProgram { vgprs: 48, ..native(&dyn_words) };
    let dyn_plan = analyze_native(&dyn_n);
    assert_eq!(dyn_plan.lifted, [1, 0], "{:?}", dyn_plan.counts().why);
    assert!(matches!(dyn_plan.query_list[0].instance_mask, InstanceMask::Value(_)));
    let (dxil, _) = lowered_native(&dyn_n);
    assert_dxil_valid(&dxil);
}

#[test]
fn live_out_origin_and_dir_phis_preserve_preloop_init() {
    let words = bvh64_variant_program(BvhVariant::LiveOutOriginDir);
    let n = NativeProgram { vgprs: 48, ..native(&words) };
    let _g = HwRt::on(true);
    let plan = analyze_native(&n);
    assert_eq!(plan.lifted, [1, 0], "{:?}", plan.counts().why);
    let preloop_count = plan.query_list[0]
        .live_outs
        .iter()
        .filter(|(_, k, _)| matches!(k, LiveOutKind::PreLoopInit(_)))
        .count();
    assert!(preloop_count >= 2, "expected origin/dir live-outs to use PreLoopInit, got {:?}", plan.query_list[0].live_outs);
    assert!(
        plan.query_list[0]
            .live_outs
            .iter()
            .all(|(_, k, _)| !matches!(k, LiveOutKind::DeadZero)),
        "live origin/dir PHIs must never be zeroed via DeadZero"
    );
    let (dxil, _) = lowered_native(&n);
    assert_dxil_valid(&dxil);
}

#[test]
fn lifted_query_inside_outer_loop_creates_counter_backedge_and_validates() {
    // Construct B0 -> B_outer_hdr -> B_bvh_hdr(self-loop) -> B_outer_hdr -> B_exit (`rpo[exit] < rpo[latch]`)!
    let mut w = Vec::new();
    w.push(s_mov_b32(5, 128));
    w.extend(s_load_dwordx4(8, 4, 0x0));
    w.extend(s_load_dwordx4(12, 4, 0x20));
    w.push(sop2(0x21, 16, 8, 128 + 8));
    w.push(vop1(0x01, 14, 16));
    w.push(vop1(0x01, 15, 17));
    w.push(vop1(0x01, 2, c_int(0)));
    w.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]);
    for k in 4..=6 {
        w.push(vop1(0x01, k, c_int(0)));
    }
    for k in 7..=12 {
        w.push(vop1(0x01, k, 242));
    }
    w.push(vop1(0x01, 13, c_int(0)));
    w.push(vop1(0x01, 31, c_int(0)));
    w.push(s_mov_b32(24, 128));
    w.push(0xBE99_0B81);
    w.push(s_mov_b32(26, 193));
    w.extend([s_mov_b32(27, 255), 0x8900_03FF]);
    w.push(s_mov_b32(20, 128)); // inner counter s20
    w.push(s_mov_b32(21, 128)); // outer counter s21

    // Outer loop header (B1): if s21 >= 2 goto B_exit else init ray & enter BVH loop B2!
    let outer_hdr = w.len();
    w.push(sopc(0x08, 21, 128 + 2)); // s_cmp_ge_u32 s21, 2
    let br_exit = w.len();
    w.push(0); // s_cbranch_scc1 -> B_exit
    w.push(sop2(0x00, 21, 21, 128 + 1)); // s21 += 1
    w.push(vop1(0x01, 14, 16)); // re-init v14 from s16 in outer loop body!
    w.push(vop1(0x01, 15, 17));
    w.push(vop1(0x01, 13, c_int(0)));
    w.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]);
    w.push(s_mov_b32(20, 128));

    // Inner BVH64 loop (B2): self-loop jumping back to B2, exiting to B1 (`outer_hdr`, RPO < B2)!
    let inner_hdr = w.len();
    w.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0)));
    w.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13)));
    w.push(vop1(0x01, 2, vgpr(17)));
    w.extend([0xF19C_9F07, 0x0000_1301 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    w.extend(global_load_dwordx4(24, 1, 48));
    w.push(vop2(0x16, 28, c_int(3), 13));
    w.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0)));
    w.push(vop2(0x01, 29, vgpr(28), 13));
    w.push(vop2(0x01, 30, vgpr(13), 28));
    w.push(vop2(0x16, 28, c_int(24), 24));
    w.extend([vop2(0x1B, 28, 255, 28), 0xFF]);
    w.push(vop2(0x09, 29, c_int(1), 25));
    w.push(vop2(0x1B, 30, c_int(3), 29));
    w.push(vop2(0x1C, 30, c_int(0), 30));
    w.push(vop2(0x1A, 30, c_int(2), 30));
    w.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31)));
    w.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2)));
    w.push(vop1(0x2A, 29, vgpr(20)));
    w.push(vop2(0x08, 28, vgpr(29), 19));
    w.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0)));
    w.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0)));
    w.push(vop2(0x01, 3, vgpr(3), 28));
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    w.push(sop2(0x00, 20, 20, 128 + 1));
    w.push(sopc(0x08, 20, 128 + 2)); // s_cmp_ge_u32 s20, 2 (done inner -> back to outer_hdr!)
    emit_branch_rel(&mut w, 0x05, outer_hdr); // s_cbranch_scc1 -> outer_hdr (`exit == B1 < latch`)!
    emit_branch_rel(&mut w, 0x02, inner_hdr); // s_branch -> inner_hdr (back-edge inside inner loop!)

    // Outer exit:
    let exit_word = w.len();
    patch_branch_rel(&mut w, br_exit, 0x05, exit_word);
    w.extend(buffer_store_dword(3, 12));
    w.push(0xBF81_0000);

    let n = NativeProgram { vgprs: 48, ..native(&w) };
    let _g = HwRt::on(true);
    let plan = analyze_native(&n);
    assert_eq!(plan.lifted, [1, 0], "{:?}", plan.counts().why);
    assert!(plan.query_list[0].exit < plan.query_list[0].latch);
    let (dxil, rq) = lowered_native(&n);
    assert_eq!(rq.lifted, [1, 0]);
    assert_dxil_valid(&dxil);
}

#[test]
fn bvh32_multi_exit_latch_selects_post_traversal_or_bails_on_conflict() {
    use std::collections::HashSet;

    // Build a small CFG via `ir::build`: B0 -> B1 (outer_header) -> {B4(exit), B2 -> B3 -> {B4(exit), B1}}.
    let mut w = Vec::new();
    w.push(vop1(0x01, 3, c_int(0))); // B0: v3_init = 0
    w.push(vop1(0x01, 4, c_int(1))); // v4_other = 1
    w.push(s_mov_b32(20, 128)); // s20 = 0
    let b1_word = w.len();
    w.push(sopc(0x08, 20, 128 + 5)); // s_cmp_ge_u32 s20, 5
    let br_early = w.len();
    w.push(0); // s_cbranch_scc1 -> B4
    // B2: update v3 inside outer_blocks
    w.push(vop1(0x01, 3, c_int(2)));
    w.push(vop1(0x01, 4, c_int(2)));
    // B3: latch branching back to B1 or falling through to B4
    w.push(sop2(0x00, 20, 20, 128 + 1));
    w.push(sopc(0x0A, 20, 128 + 2));
    emit_branch_rel(&mut w, 0x05, b1_word);
    // B4 (exit): read v3 so its exit PHI stays live
    let b4_word = w.len();
    patch_branch_rel(&mut w, br_early, 0x05, b4_word);
    w.push(vop1(0x01, 5, vgpr(3)));
    w.push(vop1(0x01, 6, vgpr(4)));
    w.push(0xBF81_0000);

    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut p_ok = ir::build(&bytes, false, 16).expect("ir::build");
    let v3_init = p_ok.blocks[0]
        .insts
        .iter()
        .find_map(|ins| ins.write(ir::Reg::V(3)))
        .expect("v3_init");
    let v4_init = p_ok.blocks[0]
        .insts
        .iter()
        .find_map(|ins| ins.write(ir::Reg::V(4)))
        .expect("v4_init");
    let v3_hdr = p_ok.blocks[1]
        .phis
        .iter()
        .find(|ph| ph.reg == ir::Reg::V(3))
        .expect("v3 header phi")
        .value;
    let v4_hdr = p_ok.blocks[1]
        .phis
        .iter()
        .find(|ph| ph.reg == ir::Reg::V(4))
        .expect("v4 header phi")
        .value;

    // Find the exit PHIs merging B1 (early) and B2 (post-traversal latch).
    let exit_b = p_ok.blocks.len() - 1;
    let idx_b1 = p_ok.blocks[exit_b].preds.iter().position(|&b| b == 1).unwrap();
    let idx_b2 = p_ok.blocks[exit_b].preds.iter().position(|&b| b == 2).unwrap();
    for ph in &mut p_ok.blocks[exit_b].phis {
        if ph.reg == ir::Reg::V(3) {
            ph.args[idx_b1] = v3_init; // pre-loop miss value
            ph.args[idx_b2] = v3_hdr; // header PHI traversal result
        } else if ph.reg == ir::Reg::V(4) {
            ph.args[idx_b1] = v4_init;
            ph.args[idx_b2] = v4_hdr;
        }
    }
    let st_ok = structure::structure(&p_ok).expect("structure");
    let outer_blocks = HashSet::from([1usize, 2]);
    let chosen = select_bvh32_exit_latch(&p_ok, &st_ok, exit_b, &[1, 2], &outer_blocks)
        .expect("consistent header PHI / entry val exit should select B2");
    assert_eq!(chosen, 2);

    // Case B: Incompatible values (`v4_hdr` vs `v3_hdr`) across exit edges MUST bail!
    let mut p_bad = p_ok;
    for ph in &mut p_bad.blocks[exit_b].phis {
        if ph.reg == ir::Reg::V(3) {
            ph.args[idx_b1] = v4_hdr;
            ph.args[idx_b2] = v3_hdr;
        }
    }
    let st_bad = structure::structure(&p_bad).expect("structure");
    assert!(select_bvh32_exit_latch(&p_bad, &st_bad, exit_b, &[1, 2], &outer_blocks).is_err());

    // Case C: Scratch VGPR `v7` whose `exit` PHI only feeds an unguarded implicit old-dst overwrite
    // (`v_mov_b32 v7, 0` in `exit`) must be ignored; an explicit read or guarded `v_mov_b32` of `v7`
    // (which preserves old lanes when masked off) must still bail!
    #[derive(Clone, Copy)]
    enum CaseCMode {
        ImplicitOverwrite,
        ExplicitRead,
        GuardedOverwrite,
        PartialF16,
        WriteLane,
        MovrelD,
        MacLegacy,
    }
    let make_case_c = |mode: CaseCMode| -> Vec<u32> {
        let mut cw = vec![
            vop1(0x01, 3, c_int(0)),
            vop1(0x01, 7, c_int(1)), // v7_init
            s_mov_b32(124, 128),     // m0 = 0
            s_mov_b32(20, 128),
        ];
        let b1 = cw.len();
        cw.push(sopc(0x08, 20, 128 + 5));
        let br_e = cw.len();
        cw.push(0); // s_cbranch_scc1 -> exit
        cw.push(vop1(0x01, 7, c_int(2))); // disagreeing scratch v7 inside loop
        cw.push(sop2(0x00, 20, 20, 128 + 1));
        cw.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut cw, 0x05, b1);
        let ex = cw.len();
        patch_branch_rel(&mut cw, br_e, 0x05, ex);
        cw.push(vop1(0x01, 5, vgpr(3)));
        match mode {
            CaseCMode::ImplicitOverwrite => {
                cw.push(vop1(0x01, 7, c_int(0))); // unguarded implicit old-dst overwrite only!
            }
            CaseCMode::ExplicitRead => {
                cw.push(vop1(0x01, 8, vgpr(7))); // explicit read of v7!
            }
            CaseCMode::GuardedOverwrite => {
                cw.push(vopc(0xC5, c_int(0), 3)); // v_cmp_ne_u32 vcc_lo, 0, v3
                cw.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                cw.push(vop1(0x01, 7, c_int(0))); // guarded v_mov_b32 v7, 0 (preserves masked-off lanes!)
                cw.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
            }
            CaseCMode::PartialF16 => {
                cw.push(vop1(0x0A, 7, vgpr(3))); // v_cvt_f16_f32 v7, v3 (writes low 16 bits, preserves [31:16])
            }
            CaseCMode::WriteLane => {
                cw.extend(vop3(0x361, 7, c_int(1), c_int(0), c_int(0))); // v_writelane_b32 v7, 1, 0
            }
            CaseCMode::MovrelD => {
                cw.push(vop1(0x42, 7, vgpr(3))); // v_movreld_b32 v7, v3 (M0-relative VGPR range)
            }
            CaseCMode::MacLegacy => {
                cw.push(vop2(0x06, 7, vgpr(3), 3)); // v_mac_legacy_f32 v7, v3, v3 (RMW accumulator)
            }
        }
        cw.push(0xBF81_0000);
        cw
    };
    let c_ok_bytes: Vec<u8> = make_case_c(CaseCMode::ImplicitOverwrite)
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let p_c_ok = ir::build(&c_ok_bytes, false, 16).expect("ir::build case C ok");
    let st_c_ok = structure::structure(&p_c_ok).expect("structure case C ok");
    let ex_c = p_c_ok.blocks.len() - 1;
    let outer_c = HashSet::from([1usize, 2]);
    assert!(
        select_bvh32_exit_latch(&p_c_ok, &st_c_ok, ex_c, &[1, 2], &outer_c).is_ok(),
        "implicit old-dst scratch exit PHI should be ignored"
    );

    let c_bad_bytes: Vec<u8> = make_case_c(CaseCMode::ExplicitRead)
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let p_c_bad = ir::build(&c_bad_bytes, false, 16).expect("ir::build case C bad");
    let st_c_bad = structure::structure(&p_c_bad).expect("structure case C bad");
    assert!(
        select_bvh32_exit_latch(&p_c_bad, &st_c_bad, ex_c, &[1, 2], &outer_c).is_err(),
        "explicit read of disagreeing v7 exit PHI must still bail"
    );

    let c_guarded_bytes: Vec<u8> = make_case_c(CaseCMode::GuardedOverwrite)
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let p_c_guarded = ir::build(&c_guarded_bytes, false, 16).expect("ir::build case C guarded");
    let st_c_guarded = structure::structure(&p_c_guarded).expect("structure case C guarded");
    assert!(
        select_bvh32_exit_latch(&p_c_guarded, &st_c_guarded, ex_c, &[1, 2], &outer_c).is_err(),
        "guarded v_mov_b32 on disagreeing v7 exit PHI must bail"
    );

    for (mode, label) in [
        (CaseCMode::PartialF16, "unguarded partial v_cvt_f16_f32"),
        (CaseCMode::WriteLane, "unguarded cross-lane v_writelane_b32"),
        (CaseCMode::MovrelD, "unguarded M0-relative v_movreld_b32"),
        (CaseCMode::MacLegacy, "unguarded RMW v_mac_legacy_f32"),
    ] {
        let bytes: Vec<u8> = make_case_c(mode).iter().flat_map(|x| x.to_le_bytes()).collect();
        let ir_prog = ir::build(&bytes, false, 16).unwrap_or_else(|e| panic!("ir::build {label}: {e}"));
        let st_prog = structure::structure(&ir_prog).unwrap_or_else(|e| panic!("structure {label}: {e}"));
        assert!(
            select_bvh32_exit_latch(&ir_prog, &st_prog, ex_c, &[1, 2], &outer_c).is_err(),
            "{label} on disagreeing v7 exit PHI must bail"
        );
    }

    // Case D: Structurally equivalent duplicate rejoin PHIs across a 1-pred `s_nop` bridge pass;
    // changing one arm's value must still bail!
    let make_case_d = |mismatch: bool| -> Vec<u32> {
        let mut dw = vec![
            vop1(0x01, 3, c_int(1)), // B0: X = 1
            vop1(0x01, 4, c_int(2)), // Y = 2
            vop1(0x01, 9, c_int(9)), // Z = 9
            s_mov_b32(20, 128),
        ];
        // B1 (header):
        let b1 = dw.len();
        dw.push(vopc(0xC5, c_int(0), 0));
        let br_y = dw.len();
        dw.push(0); // s_cbranch_vccz -> B_src_y
        // B_src_x: sets v3 = 1, branches to B_merge1 or B_bridge -> B_merge2
        dw.push(vop1(0x01, 3, vgpr(3)));
        dw.push(vopc(0xC5, c_int(1), 0));
        let br_m1_x = dw.len();
        dw.push(0); // s_cbranch_vccnz -> B_merge1
        // B_bridge (1-pred pass-through of B_src_x!):
        dw.push(sopp(0x00, 0)); // s_nop 0
        let br_m2_x = dw.len();
        dw.push(0); // s_branch -> B_merge2
        // B_src_y: sets v3 = v4 (or v9 on mismatch path) and branches to B_merge1 or B_merge2
        let src_y = dw.len();
        patch_branch_rel(&mut dw, br_y, 0x06, src_y);
        dw.push(vop1(0x01, 3, vgpr(4)));
        dw.push(vopc(0xC5, c_int(2), 0));
        let br_m1_y = dw.len();
        dw.push(0); // s_cbranch_vccnz -> B_merge1
        if mismatch {
            dw.push(vop1(0x01, 3, vgpr(9))); // differs on B_merge2!
        }
        let br_m2_y = dw.len();
        dw.push(0); // s_branch -> B_merge2
        // B_merge1 (pred: B_src_x, B_src_y) -> exits to B_exit or loops back to B1
        let m1 = dw.len();
        patch_branch_rel(&mut dw, br_m1_x, 0x07, m1);
        patch_branch_rel(&mut dw, br_m1_y, 0x07, m1);
        dw.push(sop2(0x00, 20, 20, 128 + 1));
        dw.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut dw, 0x05, b1);
        let br_ex_1 = dw.len();
        dw.push(0); // s_branch -> B_exit
        // B_merge2 (pred: B_bridge, B_src_y) -> exits to B_exit
        let m2 = dw.len();
        patch_branch_rel(&mut dw, br_m2_x, 0x02, m2);
        patch_branch_rel(&mut dw, br_m2_y, 0x02, m2);
        dw.push(sopp(0x00, 0));
        // B_exit: explicitly reads v3
        let ex = dw.len();
        patch_branch_rel(&mut dw, br_ex_1, 0x02, ex);
        dw.push(vop1(0x01, 5, vgpr(3)));
        dw.push(0xBF81_0000);
        dw
    };
    let d_ok_bytes: Vec<u8> = make_case_d(false).iter().flat_map(|x| x.to_le_bytes()).collect();
    let p_d_ok = ir::build(&d_ok_bytes, false, 16).expect("ir::build case D ok");
    let st_d_ok = structure::structure(&p_d_ok).expect("structure case D ok");
    let ex_d = p_d_ok.blocks.len() - 1;
    let preds_d = p_d_ok.blocks[ex_d].preds.clone();
    let outer_d: HashSet<usize> = (1..ex_d).collect();
    assert_eq!(preds_d.len(), 2, "expected 2 split rejoin exits in Case D");
    assert!(
        select_bvh32_exit_latch(&p_d_ok, &st_d_ok, ex_d, &preds_d, &outer_d).is_ok(),
        "structurally equivalent rejoin PHIs across 1-pred s_nop bridge should match"
    );

    let d_bad_bytes: Vec<u8> = make_case_d(true).iter().flat_map(|x| x.to_le_bytes()).collect();
    let p_d_bad = ir::build(&d_bad_bytes, false, 16).expect("ir::build case D bad");
    let st_d_bad = structure::structure(&p_d_bad).expect("structure case D bad");
    let ex_d_bad = p_d_bad.blocks.len() - 1;
    let preds_d_bad = p_d_bad.blocks[ex_d_bad].preds.clone();
    let outer_d_bad: HashSet<usize> = (1..ex_d_bad).collect();
    assert!(
        select_bvh32_exit_latch(&p_d_bad, &st_d_bad, ex_d_bad, &preds_d_bad, &outer_d_bad).is_err(),
        "mismatched arm in duplicate rejoin PHI must still bail"
    );

    // Case E: Disagreeing `Reg::Scc` or `Reg::S(VCC)` exit PHI must bail even when only
    // consumed implicitly (e.g. `s_cselect_b32` reading `Reg::Scc` or `s_cbranch_vccz` reading `Reg::S(VCC)`).
    let mut e_scc = vec![vop1(0x01, 3, c_int(0)), s_mov_b32(20, 128)];
    let e_b1 = e_scc.len();
    e_scc.push(sopc(0x08, 20, 128 + 5)); // s_cmp_ge_u32 s20, 5
    let e_br = e_scc.len();
    e_scc.push(0); // s_cbranch_scc1 -> exit
    e_scc.push(sop2(0x00, 20, 20, 128 + 1));
    e_scc.push(sopc(0x0A, 20, 128 + 2)); // s_cmp_lt_u32 s20, 2 (different scc SSA val on fallthrough!)
    emit_branch_rel(&mut e_scc, 0x05, e_b1);
    let e_ex = e_scc.len();
    patch_branch_rel(&mut e_scc, e_br, 0x05, e_ex);
    e_scc.push(vop1(0x01, 5, vgpr(3)));
    e_scc.push(sop2(0x0A, 21, 129, 128)); // s_cselect_b32 s21, 1, 0 (reads Reg::Scc implicitly!)
    e_scc.push(0xBF81_0000);
    let e_scc_bytes: Vec<u8> = e_scc.iter().flat_map(|x| x.to_le_bytes()).collect();
    let p_e_scc = ir::build(&e_scc_bytes, false, 16).expect("ir::build case E scc");
    let st_e_scc = structure::structure(&p_e_scc).expect("structure case E scc");
    let ex_e_scc = p_e_scc.blocks.len() - 1;
    assert!(
        p_e_scc.blocks[ex_e_scc]
            .phis
            .iter()
            .any(|ph| ph.reg == ir::Reg::Scc),
        "expected Reg::Scc exit PHI in Case E"
    );
    assert!(
        select_bvh32_exit_latch(&p_e_scc, &st_e_scc, ex_e_scc, &[1, 2], &outer_c).is_err(),
        "disagreeing Reg::Scc exit PHI must bail"
    );

    let mut e_vcc = vec![
        vop1(0x01, 3, c_int(0)),
        vop1(0x01, 4, c_int(1)),
        s_mov_b32(20, 128),
        vopc(0xC5, c_int(0), 3), // v_cmp_ne_u32 vcc_lo, 0, v3
    ];
    let v_b1 = e_vcc.len();
    e_vcc.push(sopc(0x08, 20, 128 + 5));
    let v_br = e_vcc.len();
    e_vcc.push(0); // s_cbranch_scc1 -> exit
    e_vcc.push(vopc(0xC5, c_int(0), 4)); // v_cmp_ne_u32 vcc_lo, 0, v4 (disagreeing VCC in B2!)
    e_vcc.push(sop2(0x00, 20, 20, 128 + 1));
    e_vcc.push(sopc(0x0A, 20, 128 + 2));
    emit_branch_rel(&mut e_vcc, 0x05, v_b1);
    let v_ex = e_vcc.len();
    patch_branch_rel(&mut e_vcc, v_br, 0x05, v_ex);
    e_vcc.push(vop1(0x01, 5, vgpr(3)));
    let v_br_done = e_vcc.len();
    e_vcc.push(0); // s_cbranch_vccz -> done (reads Reg::S(VCC) implicitly!)
    e_vcc.push(vop1(0x01, 8, c_int(1)));
    let v_done = e_vcc.len();
    patch_branch_rel(&mut e_vcc, v_br_done, 0x06, v_done);
    e_vcc.push(0xBF81_0000);
    let e_vcc_bytes: Vec<u8> = e_vcc.iter().flat_map(|x| x.to_le_bytes()).collect();
    let p_e_vcc = ir::build(&e_vcc_bytes, false, 16).expect("ir::build case E vcc");
    let st_e_vcc = structure::structure(&p_e_vcc).expect("structure case E vcc");
    let ex_e_vcc = p_e_vcc
        .blocks
        .iter()
        .position(|b| b.preds.contains(&1) && b.preds.contains(&2))
        .expect("Case E vcc exit block");
    assert!(
        p_e_vcc.blocks[ex_e_vcc]
            .phis
            .iter()
            .any(|ph| ph.reg == ir::Reg::S(ir::VCC)),
        "expected Reg::S(VCC) exit PHI in Case E"
    );
    assert!(
        select_bvh32_exit_latch(&p_e_vcc, &st_e_vcc, ex_e_vcc, &[1, 2], &outer_c).is_err(),
        "disagreeing Reg::S(VCC) exit PHI must bail"
    );
}

#[test]
fn tlas_coalesced_x8_and_heap_dynamic2_nonuniform_lift_cleanly() {
    let _g = HwRt::on(true);

    // Case A: `s_load_dwordx8 s[8:15], s[4:5], 0` with TLAS descriptor in `s[12:13]` (`dword_off=4`, offset=16).
    let mut w_x8 = Vec::new();
    w_x8.push(s_mov_b32(5, 128));
    w_x8.extend(s_load_dwordx8(8, 4, 125, 0)); // coalesced x8 into s[8:15]
    w_x8.extend(s_load_dwordx4(16, 4, 0x20)); // UAV in s[16:19]
    w_x8.push(sop2(0x21, 18, 12, 128 + 8)); // s_lshr_b64 s[18:19]?, wait UAV in s[16:19], put base in s[20:21]!
    w_x8.pop();
    w_x8.push(sop2(0x21, 20, 12, 128 + 8)); // s_lshr_b64 s[20:21], s[12:13], 8
    w_x8.push(vop1(0x01, 14, 20));
    w_x8.push(vop1(0x01, 15, 21));
    // Read remaining words from synthetic BVH64 after `v15` setup (`s_load` block replaced):
    let base_prog = bvh64_variant_program(BvhVariant::Normal);
    // Splice loop body from first v_lshlrev_b64 onward, shifting UAV s12 -> s16 via buffer_store_dword below:
    w_x8.push(vop1(0x01, 2, c_int(0)));
    w_x8.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]);
    for k in 4..=6 {
        w_x8.push(vop1(0x01, k, c_int(0)));
    }
    for k in 7..=12 {
        w_x8.push(vop1(0x01, k, 242));
    }
    w_x8.push(vop1(0x01, 13, c_int(0)));
    w_x8.push(vop1(0x01, 31, c_int(0)));
    w_x8.push(s_mov_b32(24, 128));
    w_x8.push(0xBE99_0B81);
    w_x8.push(s_mov_b32(26, 193));
    w_x8.extend([s_mov_b32(27, 255), 0x8900_03FF]);
    w_x8.push(s_mov_b32(22, 128));
    let hdr = w_x8.len();
    w_x8.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0)));
    w_x8.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13)));
    w_x8.push(vop1(0x01, 2, vgpr(17)));
    w_x8.extend([0xF19C_9F07, 0x0000_1301 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    w_x8.extend(global_load_dwordx4(24, 1, 48));
    w_x8.push(vop2(0x16, 28, c_int(3), 13));
    w_x8.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0)));
    w_x8.push(vop2(0x01, 29, vgpr(28), 13));
    w_x8.push(vop2(0x01, 30, vgpr(13), 28));
    w_x8.push(vop2(0x16, 28, c_int(24), 24));
    w_x8.extend([vop2(0x1B, 28, 255, 28), 0xFF]);
    w_x8.push(vop2(0x09, 29, c_int(1), 25));
    w_x8.push(vop2(0x1B, 30, c_int(3), 29));
    w_x8.push(vop2(0x1C, 30, c_int(0), 30));
    w_x8.push(vop2(0x1A, 30, c_int(2), 30));
    w_x8.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31)));
    w_x8.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2)));
    w_x8.push(vop1(0x2A, 35, vgpr(20)));
    w_x8.push(vop2(0x08, 28, vgpr(35), 19));
    w_x8.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0)));
    w_x8.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0)));
    w_x8.push(vop2(0x01, 3, vgpr(3), 28));
    w_x8.push(vop1(0x01, 14, vgpr(14)));
    w_x8.push(vop1(0x01, 15, vgpr(15)));
    w_x8.push(vop1(0x01, 13, vgpr(13)));
    w_x8.push(sop2(0x00, 22, 22, 128 + 1));
    w_x8.push(sopc(0x0A, 22, 128 + 2));
    emit_branch_rel(&mut w_x8, 0x05, hdr);
    w_x8.extend(buffer_store_dword(3, 16));
    w_x8.push(0xBF81_0000);
    let _ = base_prog;

    let n_x8 = NativeProgram { vgprs: 48, ..native(&w_x8) };
    let plan_x8 = analyze_native(&n_x8);
    assert_eq!(plan_x8.lifted, [1, 0], "coalesced x8 TLAS lifted: {:?}", plan_x8.counts().why);
    assert_eq!(plan_x8.tlas_bindings, vec![(super::shader::SLOT_TLAS_BASE, 1, 4)]);

    // Case B: `ResourceHeap` TLAS with `dynamic` + `dynamic2` AND `v_readfirstlane_b32` (`nonuniform=true`)!
    let mut w_heap = vec![
        s_mov_b32(5, 128),
        s_mov_b32(23, 128), // high half of heap pointer s[22:23]
        // s10 = v_readfirstlane_b32(v0) << 5 -> added to heap base (`s22 = s6 + s10`); s11 = s1 << 5 -> `soff` (`dynamic2`)!
        0x7E00_0000 | (10 << 17) | (0x02 << 9) | vgpr(0) as u32, // v_readfirstlane_b32 s10, v0
        sop2(0x1E, 10, 10, 128 + 5), // s_lshl_b32 s10, s10, 5
        sop2(0x00, 22, 6, 10), // s_add_u32 s22, s6, s10 (`dynamic` in base lo)
        sop2(0x1E, 11, 1, 128 + 5), // s_lshl_b32 s11, s1, 5 (`dynamic2` in soff)
    ];
    w_heap.extend(s_load_dwordx4_soff(8, 22, 11, 0x40)); // heap load at s[22:23] + s11 + 64!
    w_heap.extend(s_load_dwordx4(12, 4, 0x20)); // UAV
    w_heap.push(sop2(0x21, 16, 8, 128 + 8));
    w_heap.push(vop1(0x01, 14, 16));
    w_heap.push(vop1(0x01, 15, 17));
    w_heap.push(vop1(0x01, 2, c_int(0)));
    w_heap.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]);
    for k in 4..=6 {
        w_heap.push(vop1(0x01, k, c_int(0)));
    }
    for k in 7..=12 {
        w_heap.push(vop1(0x01, k, 242));
    }
    w_heap.push(vop1(0x01, 13, c_int(0)));
    w_heap.push(vop1(0x01, 31, c_int(0)));
    w_heap.push(s_mov_b32(24, 128));
    w_heap.push(0xBE99_0B81);
    w_heap.push(s_mov_b32(26, 193));
    w_heap.extend([s_mov_b32(27, 255), 0x8900_03FF]);
    w_heap.push(s_mov_b32(20, 128));
    let hdr_h = w_heap.len();
    w_heap.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0)));
    w_heap.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13)));
    w_heap.push(vop1(0x01, 2, vgpr(17)));
    w_heap.extend([0xF19C_9F07, 0x0000_1301 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    w_heap.extend(global_load_dwordx4(24, 1, 48));
    w_heap.push(vop2(0x16, 28, c_int(3), 13));
    w_heap.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0)));
    w_heap.push(vop2(0x01, 29, vgpr(28), 13));
    w_heap.push(vop2(0x01, 30, vgpr(13), 28));
    w_heap.push(vop2(0x16, 28, c_int(24), 24));
    w_heap.extend([vop2(0x1B, 28, 255, 28), 0xFF]);
    w_heap.push(vop2(0x09, 29, c_int(1), 25));
    w_heap.push(vop2(0x1B, 30, c_int(3), 29));
    w_heap.push(vop2(0x1C, 30, c_int(0), 30));
    w_heap.push(vop2(0x1A, 30, c_int(2), 30));
    w_heap.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31)));
    w_heap.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2)));
    w_heap.push(vop1(0x2A, 35, vgpr(20)));
    w_heap.push(vop2(0x08, 28, vgpr(35), 19));
    w_heap.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0)));
    w_heap.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0)));
    w_heap.push(vop2(0x01, 3, vgpr(3), 28));
    w_heap.push(vop1(0x01, 14, vgpr(14)));
    w_heap.push(vop1(0x01, 15, vgpr(15)));
    w_heap.push(vop1(0x01, 13, vgpr(13)));
    w_heap.push(sop2(0x00, 20, 20, 128 + 1));
    w_heap.push(sopc(0x0A, 20, 128 + 2));
    emit_branch_rel(&mut w_heap, 0x05, hdr_h);
    w_heap.extend(buffer_store_dword(3, 12));
    w_heap.push(0xBF81_0000);

    let mut n_heap = native(&w_heap);
    n_heap.vgprs = 48;
    n_heap.layout.push(RootParam {
        root: RootType::ResourceHeap,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 6,
        slot: 2,
    });
    n_heap.code = w_heap.iter().flat_map(|x| x.to_le_bytes()).collect();
    let plan_heap = analyze_native(&n_heap);
    assert_eq!(plan_heap.lifted, [1, 0], "heap dynamic2 TLAS lifted: {:?}", plan_heap.counts().why);
    assert!(matches!(
        plan_heap.query_list[0].tlas,
        TlasSource::Heap {
            const_off: 64,
            dynamic: Some(_),
            dynamic2: Some(_),
            nonuniform: true,
        }
    ));
    let (dxil_heap, _) = lowered_native(&n_heap);
    assert_dxil_valid(&dxil_heap);
}

#[test]
fn opacity_cull_polarity_postloop_attr_load_and_is_eliminated() {
    let _g = HwRt::on(true);

    // Inverted opacity cull: `v_cmp_eq_u32 1, op` + `s_cbranch_vccnz skip` => CULL_OPAQUE!
    let words_op = bvh64_variant_program(BvhVariant::OpacityCullInverted);
    let n_op = NativeProgram { vgprs: 48, ..native(&words_op) };
    let plan_op = analyze_native(&n_op);
    assert_eq!(plan_op.lifted, [1, 0], "{:?}", plan_op.counts().why);
    let flags = plan_op.query_list[0].const_ray_flags;
    assert_ne!(flags & ray_flag::CULL_OPAQUE, 0, "expected CULL_OPAQUE, got {flags:#x}");
    assert_eq!(flags & ray_flag::CULL_NON_OPAQUE, 0, "unexpected CULL_NON_OPAQUE: {flags:#x}");
    let (dxil_op, _) = lowered_native(&n_op);
    assert_dxil_valid(&dxil_op);

    // Post-loop attribute load on `hit_inst_phi` (`AttrSource::Single`) validates with COMMITTED_STATUS check.
    let words_attr = bvh64_variant_program(BvhVariant::PostLoopAttrLoad);
    let n_attr = NativeProgram { vgprs: 48, ..native(&words_attr) };
    let plan_attr = analyze_native(&n_attr);
    assert_eq!(plan_attr.lifted, [1, 0], "{:?}", plan_attr.counts().why);
    assert!(!plan_attr.attr_loads.is_empty(), "expected post-loop attr_load");
    let (dxil_attr, _) = lowered_native(&n_attr);
    assert_dxil_valid(&dxil_attr);

    // Inline Plan::is_eliminated keeps inline callback slices while skipping non-callback loop blocks.
    let mut plan = Plan::default();
    plan.skipped_blocks.insert(2);
    plan.inline_callbacks.insert(2, vec![(4, 7)]);
    assert!(plan.is_eliminated(2, 3));
    assert!(!plan.is_eliminated(2, 4));
    assert!(!plan.is_eliminated(2, 6));
    assert!(plan.is_eliminated(2, 7));
}

#[test]
fn bvh32_multi_exit_exhaustive_if_else_overwrite_ignores_dead_phi_and_partial_bails() {
    #[derive(Clone, Copy)]
    enum PartitionMode {
        ExhaustiveIfElseThenRead,
        ExplicitReadBeforeElse,
        IncompleteElseGuard,
    }
    let build = |mode: PartitionMode| -> Vec<u32> {
        let mut w = vec![
            vop1(0x01, 3, c_int(0)),
            vop1(0x01, 4, c_int(1)),
            vop1(0x01, 7, c_int(1)), // v7_init
            s_mov_b32(20, 128),
        ];
        let b1 = w.len();
        w.push(sopc(0x08, 20, 128 + 5)); // s_cmp_gt_u32 s20, 5
        let br_exit = w.len();
        w.push(0); // s_cbranch_scc1 -> exit
        w.push(vop1(0x01, 7, c_int(2))); // disagreeing v7 inside loop B2
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, b1);
        let ex = w.len();
        patch_branch_rel(&mut w, br_exit, 0x05, ex);
        // Exit block: if (v3 != 0) { v7 = 1 } else { ... v7 = 2 }; v8 = v7
        w.push(vop1(0x01, 5, vgpr(3)));
        w.push(vopc(0xC5, c_int(0), 3)); // v_cmp_ne_u32 vcc_lo, 0, v3
        w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
        w.push(vop1(0x01, 7, c_int(1))); // guarded overwrite under then-mask
        if matches!(mode, PartitionMode::ExplicitReadBeforeElse) {
            w.push(sop2(0x14, 126, 19, 126)); // s_andn2_b32 exec_lo, s19, exec_lo (else-mask)
            w.push(vop1(0x01, 8, vgpr(7))); // explicit read of v7 before else overwrite!
            w.push(vop1(0x01, 7, c_int(2)));
        } else {
            w.push(sop2(0x14, 126, 19, 126)); // s_andn2_b32 exec_lo, s19, exec_lo (else-mask)
            if matches!(mode, PartitionMode::IncompleteElseGuard) {
                w.push(vopc(0xC5, c_int(1), 4)); // v_cmp_ne_u32 vcc_lo, 1, v4
                w.push(sop1(0x3C, 21, 106)); // s_and_saveexec_b32 s21, vcc_lo (partial else!)
            }
            w.push(vop1(0x01, 7, c_int(2))); // guarded overwrite under else-mask
            if matches!(mode, PartitionMode::IncompleteElseGuard) {
                w.push(sop1(0x03, 126, 21));
            }
        }
        w.push(sop1(0x03, 126, 19)); // restore exec_lo
        w.push(vop1(0x01, 8, vgpr(7))); // downstream explicit read of v7
        w.push(0xBF81_0000);
        w
    };

    let outer = std::collections::HashSet::from([1usize, 2]);
    let to_ir = |words: &[u32]| {
        let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
        let p = ir::build(&bytes, false, 16).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let ex = p.blocks.len() - 1;
        (p, st, ex)
    };

    let (p_ok, st_ok, ex_ok) = to_ir(&build(PartitionMode::ExhaustiveIfElseThenRead));
    assert!(
        select_bvh32_exit_latch(&p_ok, &st_ok, ex_ok, &[1, 2], &outer).is_ok(),
        "exhaustive if/else full-32-bit overwrite of disagreeing v7 exit PHI must be treated as dead"
    );

    let (p_mid, st_mid, ex_mid) = to_ir(&build(PartitionMode::ExplicitReadBeforeElse));
    assert!(
        select_bvh32_exit_latch(&p_mid, &st_mid, ex_mid, &[1, 2], &outer).is_err(),
        "explicit read before closing else overwrite must still bail"
    );

    let (p_inc, st_inc, ex_inc) = to_ir(&build(PartitionMode::IncompleteElseGuard));
    assert!(
        select_bvh32_exit_latch(&p_inc, &st_inc, ex_inc, &[1, 2], &outer).is_err(),
        "non-exhaustive else overwrite must still bail"
    );
}

#[test]
fn nested_bvh32_staged_cndmask_callback_does_not_pollute_inner_header_phis() {
    #[derive(Clone, Copy)]
    enum CallbackMode {
        PatternBCndmask,
        AlwaysCommitReadsInnerInstPhi,
    }

    let build = |split_inner_header: bool, mode: CallbackMode| -> Vec<u32> {
        let mut w = Vec::new();
        // Pre-loop setup (B0): load TLAS + UAV descriptors, init ray state and committed hit registers.
        w.push(s_mov_b32(5, 128)); // s5 = 0
        w.extend(s_load_dwordx4(8, 4, 0x0)); // s[8:11] = TLAS descriptor
        w.extend(s_load_dwordx4(12, 4, 0x20)); // s[12:15] = UAV descriptor
        w.push(sop2(0x21, 16, 8, 128 + 8)); // s_lshr_b64 s[16:17], s[8:9], 8
        w.push(s_mov_b32(24, 16)); // rsrc[0] traces back to s_lshr_b64
        w.push(0xBE99_0B81); // s_brev_b32 s25, 1 (constant word(1) for BvhNodes::Memory)
        w.push(s_mov_b32(26, 193)); // -1
        w.extend([s_mov_b32(27, 255), 0x8900_03FF]);
        w.push(s_mov_b32(18, 128)); // s18 = s_node init = 0
        w.push(s_mov_b32(20, 128)); // s20 = outer loop counter
        w.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]); // v3 = committed tmax = 100.0
        for k in 4..=6 {
            w.push(vop1(0x01, k, c_int(0))); // origin = 0
        }
        for k in 7..=12 {
            w.push(vop1(0x01, k, 242)); // dir / inv_dir = 1.0
        }
        w.push(vop1(0x01, 31, c_int(0))); // v31 = ray flags
        w.push(vop1(0x01, 33, c_int(0))); // v33 = committed_tri init
        w.push(vop1(0x01, 38, c_int(0))); // v38 = committed_inst init
        if matches!(mode, CallbackMode::AlwaysCommitReadsInnerInstPhi) {
            w.push(vop1(0x01, 39, c_int(0))); // v39 = accumulator init
        }

        // Outer BVH32 loop header (outer_header):
        let outer_hdr_word = w.len();
        w.push(vop1(0x01, 1, 18)); // v_mov_b32 v1, s18 (outer addr[0] = v_node from s_node_phi)
        // image_bvh_intersect_ray v[13:16], [v1, v3..v12], s[24:27]
        w.extend([0xF198_9F07, 0x0000_0D01 | (24 >> 2) << 16, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
        // Outer instance fetch & mask check in outer_blocks \ inner_blocks:
        w.extend(s_load_dwordx4(32, 16, 0x0)); // s[32:35] = instance dw0..dw3
        w.extend([sop2(0x0E, 36, 32, 255), 0xFF00_0000]); // s_and_b32 s36, s32, 0xFF000000 -> Const(0xFF)
        w.push(vop1(0x01, 25, 33)); // v25 = instance dw1 (cull flags source)
        w.push(vop2(0x09, 29, c_int(1), 25)); // v_mul_i32_i24 v29, 1, v25 (cull back)
        w.push(vop2(0x1B, 30, c_int(3), 29)); // v_and_b32 v30, 3, v29
        w.push(vop2(0x1C, 30, c_int(0), 30)); // v_or_b32 v30, 0, v30
        w.push(vop2(0x1A, 30, c_int(2), 30)); // v_lshlrev_b32 v30, 2, v30
        w.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31))); // v_bfi_b32 v31, 60, v30, v31
        w.push(vop1(0x01, 20, vgpr(14))); // v20 = inner v_node init
        w.push(vop1(0x01, 44, 18)); // v44 = copy of cur_inst (s18) entering inner loop
        w.push(s_mov_b32(21, 128)); // s21 = inner loop counter

        // Inner BVH32 triangle loop header (inner_header):
        // When `split_inner_header` is true, `inner_header` is a pre-test block branching
        // to `outer_latch` or falling through into the `inner_bvh.0` body block (`inner_header != inner_bvh.0`).
        let inner_hdr_word = w.len();
        let br_inner_exit = if split_inner_header {
            w.push(sopc(0x09, 21, 128 + 2)); // s_cmp_ge_u32 s21, 2
            let br = w.len();
            w.push(0); // s_cbranch_scc1 -> outer_latch
            Some(br)
        } else {
            None
        };
        w.push(vop2(0x1C, 22, c_int(48), 20)); // v_or_b32 v22, 48, v20
        w.extend(global_load_dword(23, 22, 0)); // [tri + 48] dword12
        w.push(vop1(0x01, 36, vgpr(20))); // v36 = cur_tri copy beside [tri+48]
        // image_bvh_intersect_ray v[13:16], [v20, v3..v12], s[24:27]
        w.extend([0xF198_9F07, 0x0000_0D14 | (24 >> 2) << 16, 0x0605_0403, 0x0A09_0807, 0x0000_0C0B]);
        w.push(vop1(0x2A, 29, vgpr(14))); // v_rcp_f32 v29, v14 (inv_d)
        w.push(vop2(0x08, 28, vgpr(29), 13)); // v_mul_f32 v28, v29, v13 (v_t)
        w.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0))); // v_cmp_gt_f32 vcc_lo, 0, v28
        w.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0))); // v_cmp_gt_f32 vcc_lo, tmax, v28
        let br_skip_hit = w.len();
        w.push(0); // s_cbranch_vccz -> inner_latch
        // Stage candidates BEFORE v_cmpx_ne_u32 so the direct search_blk->tri_merge edge carries
        // raw candidates while committed merge PHIs wrap around `inner_header`'s backedge into v33/v38!
        w.push(vop1(0x01, 41, vgpr(36))); // v41 = staged cur_tri
        w.push(vop1(0x01, 42, vgpr(44))); // v42 = staged cur_inst
        w.push(vop1(0x01, 43, vgpr(28))); // v43 = staged v_t
        w.extend(vop3(0x371, 34, vgpr(23), c_int(1), c_int(0)));
        w.push(sop1(0x03, 30, 126)); // s_mov_b32 s30, exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(0); // s_cbranch_execz -> tri_merge
        match mode {
            CallbackMode::PatternBCndmask => {
                // B_cb: Pattern B v_cndmask_b32 selecting old_committed vs candidate.
                w.push(vopc(0xC5, c_int(0), 36)); // v_cmp_ne_u32 vcc_lo, 0, v36
                w.push(vop2(0x01, 43, vgpr(3), 28)); // v_cndmask_b32 v43, v3(old_t), v28(cand_t), vcc_lo
                w.push(vop2(0x01, 41, vgpr(33), 36)); // v_cndmask_b32 v41, v33(old_tri), v36(cand_tri), vcc_lo
                w.push(vop2(0x01, 42, vgpr(38), 44)); // v_cndmask_b32 v42, v38(old_inst), v44(cand_inst), vcc_lo
            }
            CallbackMode::AlwaysCommitReadsInnerInstPhi => {
                // B_cb: reads inner_header committed-state PHI `v38` into accumulator `v39`
                // while leaving staged `v41/v42/v43` to commit unconditionally (`CommitDecision::Always`).
                w.push(vop1(0x01, 45, c_int(1))); // v45 = 1
                w.push(vopc(0xC5, c_int(0), 38)); // v_cmp_ne_u32 vcc_lo, 0, v38
                w.push(vop2(0x01, 39, vgpr(39), 45)); // v_cndmask_b32 v39, v39, v45, vcc_lo
            }
        }
        // tri_merge: restore EXEC and write merge PHIs into committed inner_header registers v3/v33/v38!
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 30)); // s_mov_b32 exec_lo, s30
        w.push(vop1(0x01, 3, vgpr(43)));
        w.push(vop1(0x01, 33, vgpr(41)));
        w.push(vop1(0x01, 38, vgpr(42)));
        // inner_latch:
        let inner_latch_word = w.len();
        patch_branch_rel(&mut w, br_skip_hit, 0x06, inner_latch_word);
        w.push(vop1(0x01, 20, vgpr(15))); // advance inner v_node -> backedge PHI
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 38, vgpr(38)));
        if matches!(mode, CallbackMode::AlwaysCommitReadsInnerInstPhi) {
            w.push(vop1(0x01, 39, vgpr(39)));
        }
        w.push(sop2(0x00, 21, 21, 128 + 1)); // s_add_u32 s21, s21, 1
        if split_inner_header {
            emit_branch_rel(&mut w, 0x02, inner_hdr_word); // s_branch -> inner_header
        } else {
            w.push(sopc(0x0A, 21, 128 + 2)); // s_cmp_lt_u32 s21, 2
            emit_branch_rel(&mut w, 0x05, inner_hdr_word);
        }
        // outer_latch:
        let outer_latch_word = w.len();
        if let Some(br) = br_inner_exit {
            patch_branch_rel(&mut w, br, 0x05, outer_latch_word);
        }
        w.push(s_mov_b32(18, 33)); // s18 = next instance node -> backedge PHI
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 38, vgpr(38)));
        if matches!(mode, CallbackMode::AlwaysCommitReadsInnerInstPhi) {
            w.push(vop1(0x01, 39, vgpr(39)));
        }
        w.push(sop2(0x00, 20, 20, 128 + 1)); // s_add_u32 s20, s20, 1
        w.push(sopc(0x0A, 20, 128 + 2)); // s_cmp_lt_u32 s20, 2
        emit_branch_rel(&mut w, 0x05, outer_hdr_word);
        // Exit (use committed t, tri, and inst so their header PHIs stay live):
        w.push(vop2(0x1C, 3, vgpr(3), 33)); // v_or_b32 v3, v3, v33
        w.push(vop2(0x1C, 3, vgpr(3), 38)); // v_or_b32 v3, v3, v38
        if matches!(mode, CallbackMode::AlwaysCommitReadsInnerInstPhi) {
            w.push(vop2(0x1C, 3, vgpr(3), 39)); // v_or_b32 v3, v3, v39
        }
        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        w
    };

    let _g = HwRt::on(true);
    for split_inner_header in [false, true] {
        let w = build(split_inner_header, CallbackMode::PatternBCndmask);
        if split_inner_header {
            let nat = native(&w);
            let p = ir::build(&nat.code, nat.wave64, nat.vgprs).expect("ir::build");
            let inner_bvh_blk = p
                .blocks
                .iter()
                .enumerate()
                .filter(|(_, blk)| blk.insts.iter().any(|i| i.name() == "image_bvh_intersect_ray"))
                .map(|(b, _)| b)
                .nth(1)
                .expect("inner image_bvh_intersect_ray block");
            assert_eq!(
                p.blocks[inner_bvh_blk].preds.len(),
                1,
                "split inner_header must precede inner_bvh.0 (`inner_header != inner_bvh.0`)"
            );
            let inner_hdr_blk = p.blocks[inner_bvh_blk].preds[0];
            assert!(
                p.blocks[inner_hdr_blk].preds.iter().any(|&pr| pr > inner_bvh_blk),
                "inner_header B{inner_hdr_blk} must carry the inner loop backedge, distinct from inner_bvh.0 B{inner_bvh_blk}"
            );
        }
        let (mut dxil, rq) = lowered(&w);
        assert_eq!(rq.found, [0, 1], "split={split_inner_header}: found 1 bvh32 nested query (why={:?})", rq.why);
        assert_eq!(
            rq.why, None,
            "split={split_inner_header}: nested bvh32 callback must lift without bail: {:?}",
            rq.why
        );
        assert_eq!(rq.lifted, [0, 1], "split={split_inner_header}: lifted nested bvh32 query");
        assert_dxil_valid(&mut dxil);
    }

    // Counterexample when `inner_header != inner_bvh.0`: committed-state `v38` in `inner_header`
    // read by an unconditional-commit callback accumulator must NOT enter `cand_insts` and must
    // refuse to lift rather than misbinding committed state to candidate sentinel `8`.
    let w_bad = build(true, CallbackMode::AlwaysCommitReadsInnerInstPhi);
    let nat_bad = native(&w_bad);
    let p_bad = ir::build(&nat_bad.code, nat_bad.wave64, nat_bad.vgprs).expect("ir::build");
    let inner_bvh_bad = p_bad
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, blk)| blk.insts.iter().any(|i| i.name() == "image_bvh_intersect_ray"))
        .map(|(b, _)| b)
        .nth(1)
        .expect("inner image_bvh_intersect_ray block");
    let inner_hdr_bad = p_bad.blocks[inner_bvh_bad].preds[0];
    let inner_hdr_phis: std::collections::HashSet<_> =
        p_bad.blocks[inner_hdr_bad].phis.iter().map(|phi| phi.value).collect();
    let plan_bad = analyze_native(&nat_bad);
    let q_bad = plan_bad
        .query_list
        .first()
        .unwrap_or_else(|| panic!("expected analyzed query for counterexample, skip={:?}", plan_bad.counts().why));
    let cb_bad = q_bad.callback.as_ref().expect("expected callback in counterexample");
    assert!(
        cb_bad.cand_insts.iter().all(|v| !inner_hdr_phis.contains(v)),
        "committed-state inner_header PHI must not enter cb.cand_insts: cand_insts={:?}, inner_hdr_phis={inner_hdr_phis:?}",
        cb_bad.cand_insts
    );
    assert!(
        cb_bad.cand_tris.iter().all(|v| !inner_hdr_phis.contains(v)),
        "committed-state inner_header PHI must not enter cb.cand_tris: cand_tris={:?}, inner_hdr_phis={inner_hdr_phis:?}",
        cb_bad.cand_tris
    );
    let (_dxil_bad, rq_bad) = lowered(&w_bad);
    assert_eq!(rq_bad.found, [0, 1], "found 1 bvh32 nested query in counterexample");
    assert_eq!(
        rq_bad.lifted,
        [0, 0],
        "counterexample reading uncommitted/inner committed inst PHI in Always-commit callback must refuse lift cleanly: {:?}",
        rq_bad.why
    );
    assert!(
        rq_bad.why.as_deref().is_some_and(|w| w.starts_with("lowering: ")),
        "expected clean lowering refusal for unbound inner_header committed PHI, got {:?}",
        rq_bad.why
    );
}

#[test]
fn multi_hop_forward_phi_skip_diamond_prunes_dead_loop_out_and_keeps_unoverwritten() {
    let _g = HwRt::on(true);

    // Positive: >12 forward PHI skip-diamond hops carry `c_kill` back across 14+ literals
    // to prune the unoverwritten `!c_kill` arm so loop `v35` (`inv_d`) is not live outside.
    let w_ok = bvh64_variant_program(BvhVariant::MultiHopLiveOutDiamond {
        overwrite_fallthrough: true,
    });
    let n_ok = NativeProgram { vgprs: 48, ..native(&w_ok) };
    let plan_ok = analyze_native(&n_ok);
    assert_eq!(plan_ok.lifted, [1, 0], "MultiHopLiveOutDiamond(true): {:?}", plan_ok.counts().why);
    let (dxil_ok, rq_ok) = lowered_native(&n_ok);
    assert_eq!(rq_ok.lifted, [1, 0]);
    assert_dxil_valid(&dxil_ok);

    // Negative: omitting the fallthrough overwrite leaves `v35` genuinely live on `c_kill == true`
    // and must bail cleanly to the software path.
    let w_bad = bvh64_variant_program(BvhVariant::MultiHopLiveOutDiamond {
        overwrite_fallthrough: false,
    });
    let n_bad = NativeProgram { vgprs: 48, ..native(&w_bad) };
    let plan_bad = analyze_native(&n_bad);
    assert_eq!(plan_bad.lifted, [0, 0], "unoverwritten fallthrough must not lift");
    let (dxil_bad, rq_bad) = lowered_native(&n_bad);
    assert_eq!(rq_bad.lifted, [0, 0]);
    assert!(rq_bad.why.is_some());
    assert!(!dxil_bad.is_empty());
}

#[test]
fn callback_blocks_inner_wave32_waterfall_and_guarded_scratch_mov_validate_with_restore() {
    let _g = HwRt::on(true);
    let make_prog = |restore_cb_exec: bool, restore_wrong_outer_exec: bool| {
        let words = bvh64_variant_program(BvhVariant::BlocksInnerWaterfall {
            restore_cb_exec,
            restore_wrong_outer_exec,
        });
        let mut n = native(&words);
        n.vgprs = 52;
        for at in [12u32, 16] {
            n.used.push(UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: at,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            });
        }
        n
    };

    // Positive: `restore_cb_exec = true` restores `cb_head` entry EXEC after the waterfall loop,
    // skips the internal guarded `v_mov_b32`, lifts `CommitDecision::Always`, and validates DXIL.
    let n_ok = make_prog(true, false);
    let plan_ok = analyze_native(&n_ok);
    assert_eq!(plan_ok.lifted, [1, 0], "BlocksInnerWaterfall(true): {:?}", plan_ok.counts().why);
    let cb_ok = plan_ok.query_list[0].callback.as_ref().unwrap();
    assert!(matches!(cb_ok.kind, rayquery::CallbackKind::Blocks { .. }));
    assert!(matches!(cb_ok.commit_decision, CommitDecision::Always));
    let (dxil_ok, rq_ok) = lowered_native(&n_ok);
    assert_eq!(rq_ok.lifted, [1, 0]);
    assert_dxil_valid(&dxil_ok);

    // Negative 1: `restore_cb_exec = false` leaves the waterfall's narrowed EXEC -> must bail.
    let n_no_restore = make_prog(false, false);
    let (dxil_bad1, rq_bad1) = lowered_native(&n_no_restore);
    assert_eq!(rq_bad1.lifted, [0, 0], "missing cb EXEC restore after waterfall must bail");
    assert!(
        rq_bad1
            .why
            .as_deref()
            .is_some_and(|w| w.contains("CallbackKind::Blocks move reach differs from entry")),
        "unexpected bail reason: {:?}",
        rq_bad1.why
    );
    assert!(!dxil_bad1.is_empty());

    // Negative 2: restoring outer `search_blk` EXEC instead of `cb_head` entry EXEC -> EXEC-subset invariant bails.
    let n_wrong_exec = make_prog(false, true);
    let (dxil_bad2, rq_bad2) = lowered_native(&n_wrong_exec);
    assert_eq!(rq_bad2.lifted, [0, 0], "restoring outer search_blk EXEC instead of cb_head EXEC must bail");
    assert!(
        rq_bad2
            .why
            .as_deref()
            .is_some_and(|w| w.contains("callback widens EXEC outside non-opaque entry mask")),
        "unexpected bail reason: {:?}",
        rq_bad2.why
    );
    assert!(!dxil_bad2.is_empty());
}

const fn vop3_mov_neg(vdst: u8, src0: u16) -> [u32; 2] {
    let [w0, w1] = vop3(0x181, vdst, src0, 0, 0);
    [w0, w1 | (1 << 29)]
}

fn push_bvh64_preheader(w: &mut Vec<u32>) {
    w.push(s_mov_b32(5, 128)); // s5 = 0
    w.extend(s_load_dwordx4(8, 4, 0x0)); // s[8:11] = TLAS descriptor
    w.extend(s_load_dwordx4(12, 4, 0x20)); // s[12:15] = UAV descriptor
    w.push(sop2(0x21, 16, 8, 128 + 8)); // s_lshr_b64 s[16:17], s[8:9], 8
    w.push(vop1(0x01, 14, 16)); // v_mov_b32 v14, s16 (base_lo)
    w.push(vop1(0x01, 15, 17)); // v_mov_b32 v15, s17 (base_hi)
    w.push(vop1(0x01, 2, c_int(0))); // v2 = ptr_hi init
    w.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]); // v3 = tmax (100.0)
    for k in 4..=6 {
        w.push(vop1(0x01, k, c_int(0))); // origin = 0
    }
    for k in 7..=12 {
        w.push(vop1(0x01, k, 242)); // dir / inv_dir = 1.0
    }
    w.push(vop1(0x01, 13, c_int(0))); // v13 = cur_node = 0
    w.push(vop1(0x01, 31, c_int(0))); // v31 = flags = 0
    w.push(vop1(0x01, 33, c_int(0))); // v33 = committed cur_tri = 0
    w.push(vop1(0x01, 29, c_int(0))); // v29 = inv_d init = 0
    w.push(s_mov_b32(24, 128));
    w.push(0xBE99_0B81); // s_brev_b32 s25, 1
    w.push(s_mov_b32(26, 193)); // -1
    w.extend([s_mov_b32(27, 255), 0x8900_03FF]);
}

/// Emits the synthetic BVH64 traversal loop header/body up through the
/// `tri_block` hit test, returning `(loop_hdr_word, tri_miss_branch_word)`.
fn push_bvh64_loop_to_tri_hit(w: &mut Vec<u32>) -> (usize, usize) {
    let loop_hdr_word = w.len();
    w.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0))); // v_lshlrev_b64 v[16:17], 5, v[14:15]
    w.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13))); // v_add_co_u32 v1, vcc_lo, v16, v13
    w.push(vop1(0x01, 2, vgpr(17))); // v2 = ptr_hi
    // image_bvh64_intersect_ray v[19:22], [v1..v12], s[24:27]
    w.extend([0xF19C_9F07, 0x0000_1301 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
    w.extend(global_load_dwordx4(24, 1, 48)); // v[24:27] = leaf dwords
    w.push(vop2(0x16, 28, c_int(3), 13)); // v_lshrrev_b32 v28, 3, v13
    w.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0))); // v_cmp_eq_u32 vcc_lo, 6, v13
    w.push(vop2(0x01, 29, vgpr(28), 13)); // cur_inst
    w.push(vop2(0x01, 30, vgpr(13), 28)); // cur_tri
    w.push(vop1(0x01, 36, vgpr(30))); // v36 = cur_tri
    w.push(vop1(0x01, 37, vgpr(29))); // v37 = cur_inst
    w.push(vop2(0x16, 28, c_int(24), 24)); // instance mask bits 24..31
    w.extend([vop2(0x1B, 28, 255, 28), 0xFF]); // v_and_b32 v28, 0xff, v28
    w.push(vop2(0x09, 29, c_int(1), 25)); // v_mul_i32_i24 v29, 1, v25 (cull back)
    w.push(vop2(0x1B, 30, c_int(3), 29));
    w.push(vop2(0x1C, 30, c_int(0), 30));
    w.push(vop2(0x1A, 30, c_int(2), 30));
    w.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31)));
    w.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2)));
    w.push(vop2(0x1B, 34, c_int(1), 26)); // v34 = opaque bit (leaf dw2 & 1)
    w.push(vop1(0x2A, 29, vgpr(20))); // v_rcp_f32 v29, v20 (inv_d)
    w.push(vop2(0x08, 28, vgpr(29), 19)); // v_mul_f32 v28, v29, v19 (v_t)
    w.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0))); // v_cmp_gt_f32 vcc_lo, 0, v28 (tmin=0)
    w.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0))); // v_cmp_gt_f32 vcc_lo, tmax, v28
    w.push(sop1(0x3C, 17, 106)); // s_and_saveexec_b32 s17, vcc_lo
    let br_miss = w.len();
    w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_tri_miss
    (loop_hdr_word, br_miss)
}

fn push_bvh64_latch(w: &mut Vec<u32>, loop_hdr_word: usize, br_miss: usize) {
    let miss_word = w.len();
    patch_branch_rel(w, br_miss, 0x08, miss_word);
    w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    w.push(vop1(0x01, 3, vgpr(3)));
    w.push(vop1(0x01, 33, vgpr(33)));
    w.push(sop2(0x00, 20, 20, 128 + 1)); // s_add_u32 s20, s20, 1
    w.push(sopc(0x0A, 20, 128 + 2)); // s_cmp_lt_u32 s20, 2
    emit_branch_rel(w, 0x05, loop_hdr_word); // s_cbranch_scc1 loop_hdr
}

#[test]
fn enclosing_multi_exit_loop_and_wide_branch_preserve_bvh_live_out() {
    let _g = HwRt::on(true);

    // 1. Enclosing multi-exit loop carrying BVH-internal `v29` (`inv_d`) across a
    //    `!forward` backedge and reading it only via the header's forward exit PHI join
    //    (zero direct outside instruction reads of `v29`): must NOT prune `v29` as `DeadZero`.
    let w_enclosing = {
        let mut w = Vec::new();
        w.push(s_mov_b32(5, 128)); // s5 = 0
        w.extend(s_load_dwordx4(8, 4, 0x0)); // s[8:11] = TLAS descriptor
        w.extend(s_load_dwordx4(12, 4, 0x20)); // s[12:15] = UAV descriptor
        w.push(sop2(0x21, 16, 8, 128 + 8)); // s_lshr_b64 s[16:17], s[8:9], 8
        w.push(s_mov_b32(24, 128));
        w.push(0xBE99_0B81); // s_brev_b32 s25, 1
        w.push(s_mov_b32(26, 193)); // -1
        w.extend([s_mov_b32(27, 255), 0x8900_03FF]);
        w.push(vop1(0x01, 29, c_int(0))); // v29 = 0 across enclosing loop entry
        w.push(vop1(0x01, 35, vgpr(0))); // v35 = v0 (outer loop iter)
        w.push(sop1(0x03, 21, 126)); // s21 = exec_lo (outer entry EXEC)

        // H_ext:
        let outer_hdr_word = w.len();
        w.extend(vop3(0x0C1, 106, vgpr(35), c_int(2), c_int(0))); // stay1 = v35 < 2
        w.push(sop1(0x3C, 22, 106)); // s_and_saveexec_b32 s22, vcc_lo
        let br_exit_hdr = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_exit_hdr

        // B_bvh_pre (inside H_ext, initializes BVH traversal inputs without overwriting v29):
        w.push(vop1(0x01, 14, 16)); // v_mov_b32 v14, s16 (base_lo)
        w.push(vop1(0x01, 15, 17)); // v_mov_b32 v15, s17 (base_hi)
        w.push(vop1(0x01, 2, c_int(0))); // v2 = ptr_hi init
        w.extend([vop1(0x01, 3, 255), 100.0f32.to_bits()]); // v3 = tmax (100.0)
        for k in 4..=6 {
            w.push(vop1(0x01, k, c_int(0))); // origin = 0
        }
        for k in 7..=12 {
            w.push(vop1(0x01, k, 242)); // dir / inv_dir = 1.0
        }
        w.push(vop1(0x01, 13, c_int(0))); // v13 = cur_node = 0
        w.push(vop1(0x01, 31, c_int(0))); // v31 = flags = 0
        w.push(s_mov_b32(20, 128)); // s20 = 0
        let bvh_hdr_word = w.len();
        w.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0)));
        w.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13)));
        w.push(vop1(0x01, 2, vgpr(17)));
        w.extend([0xF19C_9F07, 0x0000_1301 | (24 >> 2) << 16, 0x0504_0302, 0x0908_0706, 0x000C_0B0A]);
        w.extend(global_load_dwordx4(24, 1, 48));
        w.push(vop2(0x16, 28, c_int(3), 13));
        w.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0)));
        w.push(vop2(0x01, 29, vgpr(28), 13));
        w.push(vop2(0x01, 30, vgpr(13), 28));
        w.push(vop2(0x16, 28, c_int(24), 24));
        w.extend([vop2(0x1B, 28, 255, 28), 0xFF]);
        w.push(vop2(0x09, 29, c_int(1), 25));
        w.push(vop2(0x1B, 30, c_int(3), 29));
        w.push(vop2(0x1C, 30, c_int(0), 30));
        w.push(vop2(0x1A, 30, c_int(2), 30));
        w.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31)));
        w.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2)));
        w.push(vop1(0x2A, 29, vgpr(20))); // v29 = inv_d
        w.push(vop2(0x08, 28, vgpr(29), 19)); // v28 = v_t
        w.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0)));
        w.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0)));
        w.push(vop2(0x01, 3, vgpr(3), 28));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, bvh_hdr_word);

        // B_latch (multi-exit latch):
        w.push(vop2(0x25, 35, c_int(1), 35)); // v35 += 1
        w.extend(vop3(0x0C1, 106, vgpr(35), c_int(3), c_int(0))); // stay2 = v35 < 3
        w.push(sop1(0x3C, 23, 106)); // s_and_saveexec_b32 s23, vcc_lo
        let br_exit_latch = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_exit_latch

        // B_back (forwards v29 across !forward backedge to H_ext):
        w.push(sop1(0x03, 126, 21)); // s_mov_b32 exec_lo, s21
        emit_branch_rel(&mut w, 0x02, outer_hdr_word); // s_branch -> H_ext

        // B_exit_latch:
        let exit_latch_word = w.len();
        patch_branch_rel(&mut w, br_exit_latch, 0x08, exit_latch_word);
        w.push(vop1(0x01, 29, c_int(0))); // v29 = 0 on latch exit
        w.push(sop1(0x03, 126, 21));
        let br_join_from_latch = w.len();
        w.push(sopp(0x02, 0)); // s_branch -> E_join

        // B_exit_hdr:
        let exit_hdr_word = w.len();
        patch_branch_rel(&mut w, br_exit_hdr, 0x08, exit_hdr_word);
        w.push(sop1(0x03, 126, 21));

        // E_join:
        let join_word = w.len();
        patch_branch_rel(&mut w, br_join_from_latch, 0x02, join_word);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(29, 12));
        w.push(0xBF81_0000);
        w
    };
    let n_enclosing = NativeProgram { vgprs: 48, ..native(&w_enclosing) };
    let (dxil_enc, rq_enc) = lowered_native(&n_enclosing);
    assert_eq!(
        rq_enc.lifted, [0, 0],
        "enclosing multi-exit loop backedge must not drop live-out v29 to DeadZero"
    );
    assert!(
        rq_enc
            .why
            .as_deref()
            .is_some_and(|w| w.contains("unrecognized live-out value")),
        "expected unrecognized live-out bail across backedge, got: {:?}",
        rq_enc.why
    );
    assert!(!dxil_enc.is_empty());

    // 2. Post-BVH multi-exit loop where exit 1 from H_post is only reachable under `!c`
    //    while entry from BVH was guarded by `c`, and backedge resets `v29 = 0`:
    //    stripping loop-variant atoms preserves `DeadZero` soundness and still lifts!
    let w_post_loop = {
        let mut w = synthetic_bvh64_loop_program();
        w.truncate(w.len() - 3); // drop buffer_store_dword(3, 12); s_endpgm
        w.push(vop1(0x01, 35, vgpr(0))); // v35 = v0
        w.push(sop1(0x03, 21, 126)); // s21 = exec_lo
        w.extend(vop3(0x0C2, 106, c_int(0), vgpr(0), c_int(0))); // c = (v0 == 0)
        w.push(sop2(0x0E, 28, 126, 106)); // s28 = exec_lo & vcc_lo (c)
        w.push(sop1(0x3C, 22, 106)); // s_and_saveexec_b32 s22, vcc_lo
        let br_skip_post = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_skip_post

        // H_post (reached only under c on forward entry; backedge passes 0):
        let post_hdr_word = w.len();
        w.push(sop1(0x3C, 23, 28)); // s_and_saveexec_b32 s23, s28
        let br_exit_post_h = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_post_exit_h

        // L_post:
        w.push(vop2(0x25, 35, c_int(1), 35));
        w.extend(vop3(0x0C1, 106, vgpr(35), c_int(2), c_int(0)));
        w.push(sop1(0x3C, 29, 106));
        let br_exit_post_l = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_post_exit_l

        // L_back: resets v29 = 0 under full entry EXEC so disabled lanes keep no live-out,
        // then restores H_post EXEC (s23) before jumping back.
        w.push(sop1(0x03, 126, 21));
        w.push(vop1(0x01, 29, c_int(0)));
        w.push(sop1(0x03, 126, 23));
        emit_branch_rel(&mut w, 0x02, post_hdr_word);

        let post_exit_l_word = w.len();
        patch_branch_rel(&mut w, br_exit_post_l, 0x08, post_exit_l_word);
        w.push(sop1(0x03, 126, 21));
        w.push(vop1(0x01, 29, c_int(0)));
        let br_join_from_l = w.len();
        w.push(sopp(0x02, 0));

        let skip_word = w.len();
        patch_branch_rel(&mut w, br_skip_post, 0x08, skip_word);
        w.push(sop1(0x03, 126, 21));
        w.push(vop1(0x01, 29, c_int(0)));
        let br_join_from_skip = w.len();
        w.push(sopp(0x02, 0));

        let post_exit_h_word = w.len();
        patch_branch_rel(&mut w, br_exit_post_h, 0x08, post_exit_h_word);
        w.push(sop1(0x03, 126, 21));

        let join_word = w.len();
        patch_branch_rel(&mut w, br_join_from_l, 0x02, join_word);
        patch_branch_rel(&mut w, br_join_from_skip, 0x02, join_word);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(29, 12));
        w.push(0xBF81_0000);
        w
    };
    let n_post_loop = NativeProgram { vgprs: 48, ..native(&w_post_loop) };
    let (dxil_post, rq_post) = lowered_native(&n_post_loop);
    assert_eq!(
        rq_post.lifted, [1, 0],
        "post-BVH multi-exit loop with DeadZero exit PHI should lift cleanly: {:?}",
        rq_post.why
    );
    assert_dxil_valid(&dxil_post);

    // 3. `st.wide` wave-wide `s_cbranch_vccnz` / `s_cbranch_vccz` diamond after BVH:
    //    `B_fork` sets `vcc_lo = (v0 == 0)` (`c`) and branches directly to `B_join` on one
    //    path (`v29_bvh` preserved), while the fallthrough arm overwrites `v29 = 0`.
    //    - Negative (`s_cbranch_vccnz -> B_join`, `wave_any == Some(true)`): `taken` drops
    //      its per-lane guard under `st.wide` (`(!taken) != Some(true)`), so a `!c` lane in
    //      the wave entering `B_join` reads `v29_bvh` -> lifts when non-wide, bails under `st.wide`.
    //    - Positive (`s_cbranch_vccz -> B_join`, `wave_any == Some(false)`): `taken` keeps
    //      its guard even under `st.wide` (`(!taken) == Some(false)`), so `(c) && (!c)` stays
    //      UNSAT -> lifts and validates with DXIL under `st.wide`.
    let make_wide_diamond = |read_under_not_cond: bool| -> Vec<u32> {
        let mut w = synthetic_bvh64_loop_program();
        w.truncate(w.len() - 3);
        // B_fork:
        w.extend(vop3(0x0C2, 106, c_int(0), vgpr(0), c_int(0))); // c = (v0 == 0)
        w.push(sop2(0x0E, 30, 126, 106)); // s30 = exec_lo & vcc_lo (c)
        let br_op = if read_under_not_cond { 0x07 } else { 0x06 }; // vccnz vs vccz
        let br_join = w.len();
        w.push(sopp(br_op, 0)); // s_cbranch_vcc{nz,z} -> B_join (preserves v29_bvh)

        // Fallthrough overwrites v29 = 0, then joins B_join:
        w.push(vop1(0x01, 29, c_int(0)));

        // B_join:
        let join_word = w.len();
        patch_branch_rel(&mut w, br_join, br_op, join_word);
        if read_under_not_cond {
            w.push(sop2(0x14, 32, 126, 30)); // s_andn2_b32 s32, exec_lo, s30 (!c)
            w.push(sop1(0x3C, 31, 32)); // s_and_saveexec_b32 s31, s32
        } else {
            w.push(sop1(0x3C, 31, 30)); // s_and_saveexec_b32 s31, s30 (c)
        }
        let br_done = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_done

        // B_use:
        w.extend(buffer_store_dword(29, 12));
        w.push(sop1(0x03, 126, 31)); // s_mov_b32 exec_lo, s31

        // B_done:
        let done_word = w.len();
        patch_branch_rel(&mut w, br_done, 0x08, done_word);
        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        w
    };

    let lower_with_wide = |code: &[u32], force_wide_vcc: bool, expect_wave_any: bool| -> (Vec<u8>, super::RayQueries) {
        let n_prog = NativeProgram { vgprs: 48, ..native(code) };
        let p = ir::build(&n_prog.code, n_prog.wave64, n_prog.vgprs).expect("ir");
        let st = if force_wide_vcc {
            let b_fork = p
                .blocks
                .iter()
                .position(|b| {
                    b.insts
                        .last()
                        .is_some_and(|i| matches!(i.name(), "s_cbranch_vccnz" | "s_cbranch_vccz"))
                })
                .expect("B_fork ending in s_cbranch_vccnz/z");
            let mut wide = std::collections::HashSet::new();
            wide.insert(b_fork);
            let st_w = structure::structure_wide(&p, &wide).expect("structure_wide");
            assert!(st_w.wide.contains(&b_fork), "expected B_fork in st.wide");
            assert_eq!(st_w.wave_any[b_fork], Some(expect_wave_any), "unexpected wave_any");
            st_w
        } else {
            structure::structure(&p).expect("structure")
        };
        let res = resource::track(&p, &n_prog.layout, n_prog.stage, Some(&st)).expect("resources");
        let io = io::raise(&p, &n_prog).expect("io");
        let l = lower::lower(&lower::Parts {
            native: &n_prog,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lowered");
        (l.dxil, l.ray_queries)
    };

    let code_wide_bad = make_wide_diamond(true);
    let (dxil_wb_lane, rq_wb_lane) = lower_with_wide(&code_wide_bad, false, true);
    assert_eq!(
        rq_wb_lane.lifted, [1, 0],
        "non-wide s_cbranch_vccnz proves (!c) && c UNSAT: {:?}",
        rq_wb_lane.why
    );
    assert_dxil_valid(&dxil_wb_lane);

    let (dxil_wb, rq_wb) = lower_with_wide(&code_wide_bad, true, true);
    assert_eq!(
        rq_wb.lifted, [0, 0],
        "wave-wide s_cbranch_vccnz taken edge must NOT fabricate per-lane guard"
    );
    assert!(rq_wb.why.is_some());
    assert!(!dxil_wb.is_empty());

    let code_wide_ok = make_wide_diamond(false);
    let (dxil_wo, rq_wo) = lower_with_wide(&code_wide_ok, true, false);
    assert_eq!(
        rq_wo.lifted, [1, 0],
        "wave-wide s_cbranch_vccz taken edge safely implies !c across wave: {:?}",
        rq_wo.why
    );
    assert_dxil_valid(&dxil_wo);
}

#[test]
fn callback_blocks_waterfall_tri_merge_exec_restore_positive_negative_and_guarded() {
    let _g = HwRt::on(true);

    let make_prog = |restore_merge_exec: bool, guard_merge_mov: Option<bool>| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // search_blk: stages opaque commit values (`v28`, `v36`), saves `s18 = exec_lo`,
        // then narrows to non-opaque lanes -> s_cbranch_execz -> B_merge.
        w.push(vop1(0x01, 43, vgpr(28))); // v43 = v_t (opaque)
        w.push(vop1(0x01, 41, vgpr(36))); // v41 = cur_tri (opaque)
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_merge

        // B_cb_entry (waterfall loop):
        w.push(sop1(0x03, 19, 126)); // s19 = exec_lo (cb_head entry EXEC)
        w.push(vop1(0x01, 40, c_int(0))); // v40 = 0
        w.push(sop1(0x03, 22, 126)); // s22 = exec_lo
        let wf_word = w.len();
        w.push(vop1(0x02, 23, vgpr(36))); // v_readfirstlane_b32 s23, v36
        w.push(vopc(0xD2, 23, 36)); // v_cmpx_eq_u32 exec_lo, s23, v36
        w.push(vop1(0x01, 40, vgpr(0))); // v40 = v0 (conditional commit pred from pre-loop input)
        w.push(sop1(0x47, 22, 22)); // s_andn2_wrexec_b32 s22, s22
        emit_branch_rel(&mut w, 0x09, wf_word); // s_cbranch_execnz -> wf_word

        // B_after_wf: restores `s19`, selects staged values based on `v40 != 0`.
        w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(40), c_int(0))); // v40 != 0
        w.push(vop2(0x01, 43, vgpr(3), 28)); // v_cndmask_b32 v43, v3, v28, vcc_lo
        w.push(vop2(0x01, 41, vgpr(33), 36)); // v_cndmask_b32 v41, v33, v36, vcc_lo

        // B_merge (tri_merge_block):
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        if restore_merge_exec {
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        }
        match guard_merge_mov {
            None => {
                w.push(vop1(0x01, 3, vgpr(43))); // from_merge_phi
                w.push(vop1(0x01, 33, vgpr(41))); // from_merge_phi
            }
            Some(false) => {
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
                w.push(sop1(0x3C, 29, 106)); // s_and_saveexec_b32 s29, vcc_lo
                w.push(vop1(0x01, 3, vgpr(43)));
                w.push(vop1(0x01, 33, vgpr(41)));
                w.push(sop1(0x03, 126, 29));
            }
            Some(true) => {
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
                w.push(sop1(0x3C, 29, 106));
                let br_skip_mv = w.len();
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_merge_done
                w.push(vop1(0x01, 3, vgpr(43)));
                w.push(vop1(0x01, 33, vgpr(41)));
                let merge_done = w.len();
                patch_branch_rel(&mut w, br_skip_mv, 0x08, merge_done);
                w.push(sop1(0x03, 126, 29));
            }
        }

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    // Positive: `restore_merge_exec = true` on `tri_merge_block` -> lifts with Mask and validates.
    let n_ok = make_prog(true, None);
    let plan_ok = analyze_native(&n_ok);
    assert_eq!(plan_ok.lifted, [1, 0], "BlocksWaterfallInCallback failed: {:?}", plan_ok.counts().why);
    assert!(matches!(
        &plan_ok.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::Mask { .. }
    ));
    let (dxil_ok, rq_ok) = lowered_native(&n_ok);
    assert_eq!(rq_ok.lifted, [1, 0]);
    assert_dxil_valid(&dxil_ok);

    // Negative 1: `restore_merge_exec = false` on `from_merge_phi` moves -> must bail!
    let n_no_restore = make_prog(false, None);
    let (dxil_bad, rq_bad) = lowered_native(&n_no_restore);
    assert_eq!(rq_bad.lifted, [0, 0], "missing tri_merge_block EXEC restore must bail");
    assert!(rq_bad.why.is_some());
    assert!(!dxil_bad.is_empty());

    // Negative 2 & 3: guarded `from_merge_phi` in `tri_merge_block` (same-block & branched) -> must bail!
    for branched in [false, true] {
        let n_guarded = make_prog(true, Some(branched));
        let (dxil_g, rq_g) = lowered_native(&n_guarded);
        assert_eq!(
            rq_g.lifted, [0, 0],
            "guarded from_merge_phi move (branched={branched}) must bail"
        );
        assert!(rq_g.why.is_some());
        assert!(!dxil_g.is_empty());
    }
}

#[test]
fn callback_blocks_case_1b_wrong_outer_exec_restore_bails_and_valid_lifts() {
    let _g = HwRt::on(true);

    let lower_case1b = |use_waterfall: bool, wrong_outer_restore: bool| -> (Vec<u8>, super::RayQueries) {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Commit opaque hits cleanly, then save `s18` (outer) and `s28` (Case 1b entry)
        // before `v_cmpx_ne_u32` + `s_cbranch_execz -> B_merge`. We then rewrite that skip
        // branch into Case 1b (`ni + 1 == blk.insts.len()`, `Exit::Jump(cb_entry)`),
        // matching `without_skips`.
        w.extend(vop3(0x0C2, 106, c_int(1), vgpr(34), c_int(0))); // opaque == 1
        w.push(vop2(0x01, 3, vgpr(3), 28));
        w.push(vop2(0x01, 33, vgpr(33), 36));
        w.push(sop1(0x03, 18, 126)); // s18 = outer search_blk EXEC
        w.push(sop1(0x03, 28, 126)); // s28 = saved_sr for Case 1b (keep s[24:27] intact)
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_merge

        // B_cb_entry (cb_head):
        if !use_waterfall {
            if wrong_outer_restore {
                // Restores wrong outer EXEC (`s18`) inside `cb_head` itself!
                w.push(sop1(0x03, 126, 18));
            }
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(vop1(0x01, 33, vgpr(36)));
        } else {
            w.push(sop1(0x03, 19, 126)); // s19 = cb_head entry EXEC
            w.push(sop1(0x03, 22, 126)); // s22 = exec_lo
            let wf_word = w.len();
            w.push(vop1(0x02, 23, vgpr(36)));
            w.push(vopc(0xD2, 23, 36));
            w.push(sop1(0x47, 22, 22));
            emit_branch_rel(&mut w, 0x09, wf_word);

            // B_after_wf:
            w.push(sop1(
                0x03,
                126,
                if wrong_outer_restore { 18 } else { 19 },
            ));
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(vop1(0x01, 33, vgpr(36)));
        }

        // B_merge:
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 28)); // s_mov_b32 exec_lo, s28 (identifies merge_block in Case 1b)

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let n_prog = NativeProgram { vgprs: 48, ..native(&w) };
        let mut p = ir::build(&n_prog.code, n_prog.wave64, n_prog.vgprs).expect("ir");
        // Strip the `s_cbranch_execz -> B_merge` after `v_cmpx_ne_u32` (Case 1b `without_skips`).
        let search_b = p
            .blocks
            .iter()
            .position(|b| {
                b.insts.len() >= 2
                    && b.insts[b.insts.len() - 2].name() == "v_cmpx_ne_u32"
                    && b.insts[b.insts.len() - 1].name() == "s_cbranch_execz"
            })
            .expect("search_blk with v_cmpx_ne_u32 + s_cbranch_execz");
        let crate::ir::Exit::Branch { taken: merge_b, not_taken: cb_entry_b } = p.blocks[search_b].exit
        else {
            panic!("expected Branch exit in search_blk");
        };
        p.blocks[search_b].insts.pop();
        p.blocks[search_b].exit = crate::ir::Exit::Jump(cb_entry_b);
        if let Some(pos) = p.blocks[merge_b].preds.iter().position(|&pr| pr == search_b) {
            p.blocks[merge_b].preds.remove(pos);
            for phi in &mut p.blocks[merge_b].phis {
                phi.args.remove(pos);
            }
        }
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n_prog.layout, n_prog.stage, Some(&st)).expect("resources");
        let io = io::raise(&p, &n_prog).expect("io");
        let l = lower::lower(&lower::Parts {
            native: &n_prog,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lowered");
        (l.dxil, l.ray_queries)
    };

    for use_wf in [false, true] {
        // Positive Case 1b: commits under valid non-opaque entry EXEC (`use_wf` restores `s19`).
        let (dxil_ok, rq_ok) = lower_case1b(use_wf, false);
        assert_eq!(
            rq_ok.lifted, [1, 0],
            "Case 1b valid Exec (use_waterfall={use_wf}) should lift: {:?}",
            rq_ok.why
        );
        assert_dxil_valid(&dxil_ok);

        // Negative Case 1b: restores outer `search_blk` EXEC (`s18`) inside CallbackKind::Blocks -> must bail!
        let (dxil_bad, rq_bad) = lower_case1b(use_wf, true);
        assert_eq!(
            rq_bad.lifted, [0, 0],
            "Case 1b wrong outer EXEC restore (use_waterfall={use_wf}) must bail"
        );
        assert!(rq_bad.why.is_some());
        assert!(!dxil_bad.is_empty());
    }
}

#[test]
fn callback_guarded_mov_forwarded_to_tri_merge_requires_old_val_and_plain_mov() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        ProperOldVal,
        MissingZeroInit,
        NonPlainNegInCb,
    }

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // search_blk: stages opaque commit (`v28`, `v36`), then branches non-opaque to `B_cb_entry`.
        w.push(vop1(0x01, 43, vgpr(28)));
        w.push(vop1(0x01, 41, vgpr(36)));
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34));
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_merge

        // B_cb_entry: initializes staged regs either to `old v3/v33` or to uninitialized `0`,
        // then performs a guarded `s_and_saveexec_b32` write inside `cb_site_set` forwarded
        // directly to `tri_merge_block`.
        match mode {
            Mode::ProperOldVal | Mode::NonPlainNegInCb => {
                w.push(vop1(0x01, 43, vgpr(3)));
                w.push(vop1(0x01, 41, vgpr(33)));
            }
            Mode::MissingZeroInit => {
                w.push(vop1(0x01, 43, c_int(0)));
                w.push(vop1(0x01, 41, c_int(0)));
            }
        }
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // guard pred = (v0 != 0)
        w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
        match mode {
            Mode::NonPlainNegInCb => w.extend(vop3_mov_neg(43, vgpr(28))),
            Mode::ProperOldVal | Mode::MissingZeroInit => w.push(vop1(0x01, 43, vgpr(28))),
        }
        w.push(vop1(0x01, 41, vgpr(36)));
        w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19

        // B_merge (`tri_merge_block`): forwards merge PHI via plain `v_mov_b32`.
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 3, vgpr(43)));
        w.push(vop1(0x01, 33, vgpr(41)));

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    // Positive: properly staged `old v3/v33` -> `CommitDecision::GuardBool`, never `Always`.
    let n_ok = make_prog(Mode::ProperOldVal);
    let plan_ok = analyze_native(&n_ok);
    assert_eq!(plan_ok.lifted, [1, 0], "guarded cb mov with old val should lift: {:?}", plan_ok.counts().why);
    assert!(matches!(
        &plan_ok.query_list[0].callback.as_ref().unwrap().commit_decision,
        CommitDecision::GuardBool(_)
    ));
    let (dxil_ok, rq_ok) = lowered_native(&n_ok);
    assert_eq!(rq_ok.lifted, [1, 0]);
    assert_dxil_valid(&dxil_ok);

    // Negative 1: uninitialized `0` staged false arm forwarded to `tri_merge_block` -> must bail!
    let n_zero = make_prog(Mode::MissingZeroInit);
    let (dxil_zero, rq_zero) = lowered_native(&n_zero);
    assert_eq!(rq_zero.lifted, [0, 0], "guarded cb mov with non-old false arm must bail");
    assert!(rq_zero.why.is_some());
    assert!(!dxil_zero.is_empty());

    // Negative 2: non-plain VOP3 `neg` modifier on `v_mov_b32` inside `cb_site_set` -> must bail!
    let n_neg = make_prog(Mode::NonPlainNegInCb);
    let (dxil_neg, rq_neg) = lowered_native(&n_neg);
    assert_eq!(rq_neg.lifted, [0, 0], "non-plain v_mov_b32_e64 -src in callback must bail");
    assert!(rq_neg.why.is_some());
    assert!(!dxil_neg.is_empty());
}

#[test]
fn callback_blocks_tri_merge_conditional_cndmask_and_state_mov_checks() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        Valid,
        MergeCndmaskAttr,
        MergeCndmaskState,
        MergeGuardedState,
        MergeUnrestoredState,
        MergeNegState,
    }

    let push_state_latch = |w: &mut Vec<u32>, loop_hdr_word: usize, br_miss: usize| {
        let miss_word = w.len();
        patch_branch_rel(w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(w, 0x05, loop_hdr_word);
    };

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // search_blk: stage opaque v43 = v3, v42 = v32, save s18 = exec_lo, branch non-opaque.
        w.push(vop1(0x01, 43, vgpr(3)));
        w.push(vop1(0x01, 42, vgpr(32)));
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_merge

        match mode {
            Mode::MergeCndmaskAttr => {
                // Pattern B stages v43, while v42 stays 32; B_merge tries conditional v_cndmask on v3.
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
                w.push(vop2(0x01, 43, vgpr(3), 28)); // v_cndmask_b32 v43, v3, v28, vcc_lo
                w.push(vop1(0x01, 42, vgpr(32)));
            }
            Mode::MergeCndmaskState => {
                // Single-block callback commits v43 = v28 and v42 = 0.
                w.push(vop1(0x01, 43, vgpr(28)));
                w.push(vop1(0x01, 42, c_int(0)));
            }
            Mode::Valid | Mode::MergeGuardedState | Mode::MergeUnrestoredState | Mode::MergeNegState => {
                // Pattern A branched callback: B_cb_commit (v43=v28, v42=0) vs B_cb_skip (v43=v3, v42=v32).
                w.push(vopc(0xC5, c_int(0), 36));
                let br_skip = w.len();
                w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B_cb_skip
                // B_cb_commit:
                w.push(vop1(0x01, 43, vgpr(28)));
                w.push(vop1(0x01, 42, c_int(0)));
                let br_end_commit = w.len();
                w.push(sopp(0x02, 0)); // s_branch -> B_merge
                // B_cb_skip:
                let skip_word = w.len();
                patch_branch_rel(&mut w, br_skip, 0x06, skip_word);
                w.push(vop1(0x01, 43, vgpr(3)));
                w.push(vop1(0x01, 42, vgpr(32)));
                let merge_word = w.len();
                patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
                patch_branch_rel(&mut w, br_end_commit, 0x02, merge_word);
            }
        }

        if matches!(mode, Mode::MergeCndmaskAttr | Mode::MergeCndmaskState) {
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        }

        // B_merge (`tri_merge_block`):
        match mode {
            Mode::Valid => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(43)));
                w.push(vop1(0x01, 32, vgpr(42)));
            }
            Mode::MergeCndmaskAttr => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // post_cond
                w.push(vop2(0x01, 3, vgpr(3), 43)); // conditional v_cndmask_b32 v3, v3, phi_43, post_cond!
                w.push(vop1(0x01, 32, vgpr(42)));
            }
            Mode::MergeCndmaskState => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(43)));
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // post_cond
                w.push(vop2(0x01, 32, c_int(3), 42)); // conditional v_cndmask_b32 v32, 3, phi_42, post_cond!
            }
            Mode::MergeGuardedState => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(43)));
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // post_cond
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(vop1(0x01, 32, vgpr(42))); // guarded state move in tri_merge_block!
                w.push(sop1(0x03, 126, 19));
            }
            Mode::MergeUnrestoredState => {
                w.push(vop1(0x01, 32, vgpr(42))); // state move BEFORE exec_lo restore!
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(43)));
            }
            Mode::MergeNegState => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(43)));
                w.extend(vop3_mov_neg(32, vgpr(42))); // non-plain -phi_42 on v_state!
            }
        }

        push_state_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    // Positive control: plain, unguarded, EXEC-restored `tri_merge_block` attribute + state moves lift.
    let n_ok = make_prog(Mode::Valid);
    let plan_ok = analyze_native(&n_ok);
    assert_eq!(plan_ok.lifted, [1, 0], "valid Blocks tri_merge state+attr should lift: {:?}", plan_ok.counts().why);
    let cb_ok = plan_ok.query_list[0].callback.as_ref().unwrap();
    assert!(cb_ok.abort_on_commit);
    assert!(matches!(cb_ok.commit_decision, CommitDecision::MergeEdges { .. }));
    let (dxil_ok, rq_ok) = lowered_native(&n_ok);
    assert_eq!(rq_ok.lifted, [1, 0]);
    assert_dxil_valid(&dxil_ok);

    // Negative controls for Blocker 1: all conditional/guarded/unrestored/modified tri_merge_block moves bail.
    for (mode, label, expected_why) in [
        (
            Mode::MergeCndmaskAttr,
            "v_cndmask_b32 on attr in tri_merge_block",
            "post-merge commit flow uses conditional or modified move",
        ),
        (
            Mode::MergeCndmaskState,
            "v_cndmask_b32 on v_state in tri_merge_block",
            "post-merge commit flow uses conditional or modified move",
        ),
        (
            Mode::MergeGuardedState,
            "guarded v_mov_b32 on v_state in tri_merge_block",
            "post-merge commit forwarding move is guarded or narrowed",
        ),
        (
            Mode::MergeUnrestoredState,
            "unrestored EXEC v_mov_b32 on v_state in tri_merge_block",
            "post-merge commit forwarding move is guarded or narrowed",
        ),
        (
            Mode::MergeNegState,
            "non-plain v_mov_b32_e64 -src on v_state in tri_merge_block",
            "post-merge commit flow uses conditional or modified move",
        ),
    ] {
        let n_bad = make_prog(mode);
        let (dxil_bad, rq_bad) = lowered_native(&n_bad);
        assert_eq!(rq_bad.lifted, [0, 0], "{label} must bail cleanly");
        assert!(
            rq_bad.why.as_deref().is_some_and(|w| w.contains(expected_why)),
            "expected `{expected_why}` for {label}, got: {:?}",
            rq_bad.why
        );
        assert!(!dxil_bad.is_empty());
    }
}

#[test]
fn callback_state_write_post_merge_flow_guard_old_val_and_cndmask_bail() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        ValidBlocksGuardedState,
        ValidInlineState,
        BlocksPostBranchStateReset,
        BlocksGuardedStateWrongOldVal,
        BlocksPostMergeCndmaskStateWithAttrCommit,
        InlinePostEndGuardedStateReset,
        InlinePostEndCndmaskStateWithAttrCommit,
        InlinePostBlockCndmaskStateWithAttrCommit,
    }

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        let mut br_post_then_to_latch = None;
        let mut br_merge = None;

        match mode {
            Mode::ValidBlocksGuardedState
            | Mode::BlocksPostBranchStateReset
            | Mode::BlocksGuardedStateWrongOldVal
            | Mode::BlocksPostMergeCndmaskStateWithAttrCommit => {
                // search_blk (`CallbackKind::Blocks`):
                w.push(vop1(0x01, 43, vgpr(3)));
                w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
                w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
                let bm = w.len();
                br_merge = Some(bm);
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_merge

                // B_cb_entry (cb_preds.len() == 1):
                match mode {
                    Mode::ValidBlocksGuardedState => {
                        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // guard = (v0 != 0)
                        w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                        w.push(vop1(0x01, 43, vgpr(28))); // GuardBool commit v3
                        w.push(vop1(0x01, 32, c_int(0))); // GuardBool state write with old_state = 3
                        w.push(sop1(0x03, 126, 19));
                    }
                    Mode::BlocksGuardedStateWrongOldVal => {
                        w.push(vop1(0x01, 32, c_int(1))); // clobber v32 = 1 before guarded v32 = 0!
                        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
                        w.push(sop1(0x3C, 19, 106));
                        w.push(vop1(0x01, 43, vgpr(28)));
                        w.push(vop1(0x01, 32, c_int(0))); // wreg_old is 1, NOT 3!
                        w.push(sop1(0x03, 126, 19));
                    }
                    Mode::BlocksPostBranchStateReset | Mode::BlocksPostMergeCndmaskStateWithAttrCommit => {
                        w.push(vop1(0x01, 43, vgpr(28))); // Always commit v3
                        w.push(vop1(0x01, 32, c_int(0))); // v_mov_b32 v32, 0 inside B_cb
                    }
                    _ => unreachable!(),
                }

                // B_merge (`tri_merge_block`):
                let merge_word = w.len();
                patch_branch_rel(&mut w, bm, 0x08, merge_word);
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(43)));

                if matches!(mode, Mode::BlocksPostBranchStateReset) {
                    // Post-merge branch diamond (`B_merge -> {B_post_then, B_post_else} -> B_latch`):
                    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
                    let br_post_else = w.len();
                    w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B_post_else
                    // B_post_then: keeps v32 from callback/merge PHI
                    let bt = w.len();
                    br_post_then_to_latch = Some(bt);
                    w.push(sopp(0x02, 0)); // s_branch -> B_latch
                    // B_post_else: resets v32 = 3!
                    let post_else_word = w.len();
                    patch_branch_rel(&mut w, br_post_else, 0x06, post_else_word);
                    w.push(vop1(0x01, 32, c_int(3)));
                } else if matches!(mode, Mode::BlocksPostMergeCndmaskStateWithAttrCommit) {
                    // Separate post-merge block B_post after B_merge selects `v32 = cndmask(3, phi_32, post_cond)`.
                    let br_post = w.len();
                    w.push(sopp(0x02, 0)); // s_branch -> B_post (separate block after tri_merge_block)
                    let post_word = w.len();
                    patch_branch_rel(&mut w, br_post, 0x02, post_word);
                    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
                    w.push(vop2(0x01, 32, c_int(3), 32)); // v_cndmask_b32 v32, 3, phi_32, vcc_lo
                }
            }
            Mode::ValidInlineState
            | Mode::InlinePostEndGuardedStateReset
            | Mode::InlinePostEndCndmaskStateWithAttrCommit
            | Mode::InlinePostBlockCndmaskStateWithAttrCommit => {
                // search_blk (`CallbackKind::Inline`):
                w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
                w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
                w.push(vop1(0x01, 3, vgpr(28))); // Always commit v3 inside [start..end)
                w.push(vop1(0x01, 32, c_int(0))); // v_mov_b32 v32, 0 inside [start..end)
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (`end`)

                match mode {
                    Mode::ValidInlineState => {}
                    Mode::InlinePostEndGuardedStateReset => {
                        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // post_cond
                        w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                        w.push(vop1(0x01, 32, c_int(3))); // guarded reset to 3 in search_blk[end..]!
                        w.push(sop1(0x03, 126, 19));
                    }
                    Mode::InlinePostEndCndmaskStateWithAttrCommit => {
                        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // post_cond
                        w.push(vop2(0x01, 32, c_int(3), 32)); // v_cndmask_b32 v32, 3, v32, post_cond in search_blk[end..]!
                    }
                    Mode::InlinePostBlockCndmaskStateWithAttrCommit => {
                        // Separate post-merge block B_post after search_blk (no tri_merge_block state PHI):
                        let br_post = w.len();
                        w.push(sopp(0x02, 0)); // s_branch -> B_post
                        let post_word = w.len();
                        patch_branch_rel(&mut w, br_post, 0x02, post_word);
                        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // post_cond
                        w.push(vop2(0x01, 32, c_int(3), 32)); // v_cndmask_b32 v32, 3, v32_cb, post_cond in B_post!
                    }
                    _ => unreachable!(),
                }
            }
        }
        let _ = br_merge;

        // B_latch:
        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        if let Some(bt) = br_post_then_to_latch {
            patch_branch_rel(&mut w, bt, 0x02, miss_word);
        }
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    // Positive controls: GuardBool (Blocks) and Always (Inline) v_state = 0 lift cleanly.
    for (mode, expect_guard, label) in [
        (Mode::ValidBlocksGuardedState, true, "Blocks GuardBool state write"),
        (Mode::ValidInlineState, false, "Inline Always state write"),
    ] {
        let n_ok = make_prog(mode);
        let plan_ok = analyze_native(&n_ok);
        assert_eq!(plan_ok.lifted, [1, 0], "{label} should lift: {:?}", plan_ok.counts().why);
        let cb_ok = plan_ok.query_list[0].callback.as_ref().unwrap();
        assert!(cb_ok.abort_on_commit, "{label} must set abort_on_commit");
        if expect_guard {
            assert!(matches!(cb_ok.commit_decision, CommitDecision::GuardBool(_)));
        } else {
            assert!(matches!(cb_ok.commit_decision, CommitDecision::Always));
        }
        let (dxil_ok, rq_ok) = lowered_native(&n_ok);
        assert_eq!(rq_ok.lifted, [1, 0]);
        assert_dxil_valid(&dxil_ok);
    }

    // Negative controls for Blocker 2:
    for (mode, label, expected_why) in [
        (
            Mode::BlocksPostBranchStateReset,
            "Blocks post-merge diamond resetting v_state = 3",
            "post-merge commit flow uses conditional or modified move",
        ),
        (
            Mode::BlocksGuardedStateWrongOldVal,
            "guarded v_mov_b32 v_state, 0 with wreg_old == 1",
            "guarded callback state write does not preserve old traversal state",
        ),
        (
            Mode::BlocksPostMergeCndmaskStateWithAttrCommit,
            "Blocks B_post v_cndmask_b32 on v_state with attr commit",
            "post-merge commit flow uses conditional or modified move",
        ),
        (
            Mode::InlinePostEndGuardedStateReset,
            "Inline search_blk[end..] guarded reset v_state = 3",
            "post-merge commit flow uses conditional or modified move",
        ),
        (
            Mode::InlinePostEndCndmaskStateWithAttrCommit,
            "Inline search_blk[end..] v_cndmask_b32 on v_state with attr commit",
            "post-merge commit flow uses conditional or modified move",
        ),
        (
            Mode::InlinePostBlockCndmaskStateWithAttrCommit,
            "Inline separate B_post v_cndmask_b32 on v_state with attr commit",
            "unhandled abort state write in callback",
        ),
    ] {
        let n_bad = make_prog(mode);
        let (dxil_bad, rq_bad) = lowered_native(&n_bad);
        assert_eq!(rq_bad.lifted, [0, 0], "{label} must bail cleanly");
        assert!(
            rq_bad.why.as_deref().is_some_and(|w| w.contains(expected_why)),
            "expected `{expected_why}` for {label}, got: {:?}",
            rq_bad.why
        );
        assert!(!dxil_bad.is_empty());
    }
}

#[test]
fn callback_cndmask_old_state_and_inline_zero_abort_state_validation() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        ValidOldStateInlineZeroCndmask,
        UnhandledOtherStateInlineZeroCndmask,
        UnhandledNonMovStateWrite,
    }

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3 (header PHI)
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // search_blk (`CallbackKind::Blocks`):
        w.push(vop1(0x01, 43, vgpr(3))); // stage old tmax
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_merge

        // B_cb:
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        match mode {
            Mode::ValidOldStateInlineZeroCndmask => {
                // Pattern B committing v_t AND aborting via `v_cndmask_b32 v32, v32_hdr, 0, vcc_lo`.
                w.push(vop2(0x01, 43, vgpr(3), 28)); // v_cndmask_b32 v43, v3, v28, vcc_lo
                w.extend(vop3(0x101, 32, vgpr(32), c_int(0), 106)); // v_cndmask_b32_e64 v32, v32, 0, vcc_lo
            }
            Mode::UnhandledOtherStateInlineZeroCndmask => {
                // Unconditional v_t commit paired with unrecognized `v_cndmask_b32 v32, v0, 0, vcc_lo`:
                // must NOT silently lift with `abort_on_commit = false`!
                w.push(vop1(0x01, 43, vgpr(28)));
                w.extend(vop3(0x101, 32, vgpr(0), c_int(0), 106)); // v_cndmask_b32_e64 v32, v0, 0, vcc_lo
            }
            Mode::UnhandledNonMovStateWrite => {
                // Unconditional v_t commit paired with non-`v_mov_b32` state write `v_and_b32 v32, v32, v0`:
                // must bail instead of lifting with `abort_on_commit = false`.
                w.push(vop1(0x01, 43, vgpr(28)));
                w.push(vop2(0x1B, 32, vgpr(32), 0)); // v_and_b32 v32, v32, v0
            }
        }

        // B_merge (`tri_merge_block`):
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 3, vgpr(43)));

        // B_latch:
        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    // Positive: `v_cndmask_b32 v_state, v_state_hdr, 0, cond` lifts with `abort_on_commit = true`.
    let n_ok = make_prog(Mode::ValidOldStateInlineZeroCndmask);
    let plan_ok = analyze_native(&n_ok);
    assert_eq!(
        plan_ok.lifted, [1, 0],
        "v_cndmask_b32 v_state, v_state_hdr, 0, cond should lift: {:?}",
        plan_ok.counts().why
    );
    let cb_ok = plan_ok.query_list[0].callback.as_ref().unwrap();
    assert!(cb_ok.abort_on_commit, "old-state inline-0 cndmask must set abort_on_commit");
    assert!(matches!(cb_ok.commit_decision, CommitDecision::Mask { .. }));
    let (dxil_ok, rq_ok) = lowered_native(&n_ok);
    assert_eq!(rq_ok.lifted, [1, 0]);
    assert_dxil_valid(&dxil_ok);

    // Negative 1: unrecognized `v_cndmask_b32 v_state, v_other, 0, cond` must bail cleanly.
    let n_bad1 = make_prog(Mode::UnhandledOtherStateInlineZeroCndmask);
    let (dxil_bad1, rq_bad1) = lowered_native(&n_bad1);
    assert_eq!(rq_bad1.lifted, [0, 0], "unrecognized inline-0 state cndmask must bail");
    assert!(
        rq_bad1.why.as_deref().is_some_and(|w| {
            w.contains("unrecognized abort state flow through tri_merge_block PHI")
                || w.contains("unhandled abort state write in callback")
        }),
        "unexpected bail reason for unrecognized inline-0 state cndmask: {:?}",
        rq_bad1.why
    );
    assert!(!dxil_bad1.is_empty());

    // Negative 2: non-`v_mov_b32` state write `v_and_b32 v_state, v_state, v0` must bail cleanly.
    let n_bad2 = make_prog(Mode::UnhandledNonMovStateWrite);
    let (dxil_bad2, rq_bad2) = lowered_native(&n_bad2);
    assert_eq!(rq_bad2.lifted, [0, 0], "non-v_mov_b32 abort-state write must bail");
    assert!(
        rq_bad2.why.as_deref().is_some_and(|w| {
            w.contains("unhandled abort state write in callback")
                || w.contains("unrecognized abort state flow through tri_merge_block PHI")
        }),
        "unexpected bail reason for non-v_mov_b32 state write: {:?}",
        rq_bad2.why
    );
    assert!(!dxil_bad2.is_empty());
}

#[test]
fn callback_unguarded_post_merge_overwrite_does_not_masquerade_as_forwarding() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        PostMergeOverwriteTWithOld,
        PostMergeOverwriteStateWithThree,
    }

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // search_blk (`CallbackKind::Inline`):
        w.push(vop1(0x01, 44, vgpr(3))); // v44 = copy of old v_t before callback
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        match mode {
            Mode::PostMergeOverwriteTWithOld => {
                // Pattern B commits v_t into v3 inside [start..end), then search_blk[end..]
                // unconditionally overwrites `v_mov_b32 v3, v44` (`v_t_old`)!
                w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3_old, v28, vcc_lo
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (`end`)
                w.push(vop1(0x01, 3, vgpr(44))); // unguarded post-merge overwrite v_t = v_t_old!
            }
            Mode::PostMergeOverwriteStateWithThree => {
                // Callback commits v_t and writes `v_mov_b32 v32, 0`, then search_blk[end..]
                // unconditionally overwrites `v_mov_b32 v32, 3` (killing the abort state write).
                w.push(vop1(0x01, 3, vgpr(28))); // Always commit v_t
                w.push(vop1(0x01, 32, c_int(0))); // killed by unguarded v_mov_b32 v32, 3 below
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (`end`)
                w.push(vop1(0x01, 32, c_int(3))); // unguarded post-merge overwrite v_state = 3!
            }
        }

        // B_latch:
        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    // 1. Unguarded post-merge overwrite `v_mov_b32 v_t, v_t_old` kills `v_cndmask_b32 v3, v3_old, v28, vcc_lo`,
    //    so it must NOT lift as `CommitDecision::Mask` (it either bails or lifts as `CommitDecision::Never`).
    let n_overwrite_t = make_prog(Mode::PostMergeOverwriteTWithOld);
    let plan_t = analyze_native(&n_overwrite_t);
    if plan_t.lifted == [1, 0] {
        assert!(
            matches!(
                plan_t.query_list[0].callback.as_ref().unwrap().commit_decision,
                CommitDecision::Never
            ),
            "killed v_cndmask_b32 overwritten by v_t_old must not lift as Mask, got: {:?}",
            plan_t.query_list[0].callback.as_ref().unwrap().commit_decision
        );
    }
    let (dxil_t, rq_t) = lowered_native(&n_overwrite_t);
    assert!(!dxil_t.is_empty());
    if rq_t.lifted == [1, 0] {
        assert_dxil_valid(&dxil_t);
    }

    // 2. Unguarded post-merge overwrite `v_mov_b32 v_state, 3` kills `v_mov_b32 v_state, 0`,
    //    so `feeds_latch_state_impl` and `verify_post_merge_flow_unconditional` must not follow
    //    the implicit old-dst read into a false `abort_on_commit = true` lift.
    let n_overwrite_state = make_prog(Mode::PostMergeOverwriteStateWithThree);
    let (dxil_state, rq_state) = lowered_native(&n_overwrite_state);
    assert_eq!(
        rq_state.lifted, [0, 0],
        "killed v_state = 0 followed by unguarded v_state = 3 must not lift as abort_on_commit"
    );
    assert!(rq_state.why.is_some());
    assert!(!dxil_state.is_empty());
}

#[test]
fn callback_post_merge_latch_and_in_callback_consumers_must_be_plain_unconditional() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        LatchCndmaskT,
        LatchCndmaskState,
        LatchNegMovT,
        LatchGuardedMovT,
        InCbSecondCndmaskT,
        InCbGuardedForwardT,
        BlocksInCbSkipBranch,
    }

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Save old v_t before callback.
        w.push(vop1(0x01, 44, vgpr(3)));
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34

        if matches!(mode, Mode::BlocksInCbSkipBranch) {
            // CallbackKind::Blocks (Case 1b without_skips: tri_merge_block has 1 pred):
            // cb_entry computes Pattern B `v45`, then branches to cb_arm1 (v45) vs cb_arm2 (v3_old),
            // joining at cb_join -> tri_merge_block -> B_latch.
            let br_merge = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
            // cb_entry:
            w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
            w.push(vop2(0x01, 45, vgpr(3), 28)); // v_cndmask_b32 v45, v3_old, v28, vcc_lo
            w.push(vopc(0xC5, c_int(1), 0)); // vcc_lo = (v0 != 1)
            let br_arm2 = w.len();
            w.push(sopp(0x06, 0)); // s_cbranch_vccz -> cb_arm2
            // cb_arm1:
            w.push(vop1(0x01, 46, vgpr(45)));
            let br_join = w.len();
            w.push(sopp(0x02, 0)); // s_branch -> cb_join
            // cb_arm2 (skip arm):
            let arm2_word = w.len();
            patch_branch_rel(&mut w, br_arm2, 0x06, arm2_word);
            w.push(vop1(0x01, 46, vgpr(44))); // v3_old!
            // cb_join:
            let join_word = w.len();
            patch_branch_rel(&mut w, br_join, 0x02, join_word);
            w.push(vop1(0x01, 3, vgpr(46)));
            // tri_merge_block:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        } else {
            // CallbackKind::Inline:
            w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
            match mode {
                Mode::LatchCndmaskT | Mode::LatchNegMovT | Mode::LatchGuardedMovT => {
                    w.push(vop2(0x01, 3, vgpr(3), 28)); // Pattern B v_t commit
                }
                Mode::LatchCndmaskState => {
                    w.push(vop2(0x01, 3, vgpr(3), 28)); // Pattern B v_t commit
                    w.push(vop2(0x01, 32, c_int(3), 32)); // keep v32 = 3? No, commit 0 on vcc_lo:
                    w.push(vop1(0x01, 40, c_int(0)));
                    w.push(vop2(0x01, 32, c_int(3), 40)); // v_cndmask_b32 v32, 3, 0, vcc_lo
                }
                Mode::InCbSecondCndmaskT => {
                    w.push(vop2(0x01, 45, vgpr(3), 28)); // Pattern B v45 = sel(v3_old, v28, cond1)
                    w.extend(vop3(0x0C5, 106, c_int(1), vgpr(0), c_int(0))); // cond2 = (v0 != 1)
                    w.push(vop2(0x01, 3, vgpr(3), 45)); // second v_cndmask_b32 inside cb_site_set!
                }
                Mode::InCbGuardedForwardT => {
                    w.push(vop2(0x01, 45, vgpr(3), 28)); // Pattern B v45 = sel(v3_old, v28, cond1)
                    w.extend(vop3(0x0C5, 106, c_int(1), vgpr(0), c_int(0))); // cond2
                    w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                    w.push(vop1(0x01, 3, vgpr(45))); // inner-EXEC-guarded forwarding move!
                    w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
                }
                Mode::BlocksInCbSkipBranch => unreachable!(),
            }
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (`end`)
        }

        // B_latch (not dominated by tri_merge_block because br_miss also targets B_latch!):
        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        match mode {
            Mode::LatchCndmaskT => {
                w.extend(vop3(0x0C5, 106, c_int(1), vgpr(0), c_int(0)));
                w.push(vop2(0x01, 3, vgpr(44), 3)); // v_cndmask_b32 v3, v3_old, v3_latch, cond2
            }
            Mode::LatchCndmaskState => {
                w.extend(vop3(0x0C5, 106, c_int(1), vgpr(0), c_int(0)));
                w.push(vop2(0x01, 32, c_int(3), 32)); // v_cndmask_b32 v32, 3, v32_latch, cond2
            }
            Mode::LatchNegMovT => {
                w.extend(vop3_mov_neg(3, vgpr(3))); // v_mov_b32_e64 v3, -v3_latch
            }
            Mode::LatchGuardedMovT => {
                w.extend(vop3(0x0C5, 106, c_int(1), vgpr(0), c_int(0)));
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(vop1(0x01, 3, vgpr(3))); // guarded v_mov_b32 v3, v3_latch
                w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
            }
            _ => {
                w.push(vop1(0x01, 3, vgpr(3)));
            }
        }
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    for (label, mode) in [
        ("B_latch v_cndmask_b32 on v_t", Mode::LatchCndmaskT),
        ("B_latch v_cndmask_b32 on v_state", Mode::LatchCndmaskState),
        ("B_latch negated v_mov_b32_e64 on v_t", Mode::LatchNegMovT),
        ("B_latch guarded v_mov_b32 on v_t", Mode::LatchGuardedMovT),
        ("in-callback second v_cndmask_b32", Mode::InCbSecondCndmaskT),
        ("in-callback inner-EXEC-guarded forwarding move", Mode::InCbGuardedForwardT),
        ("Blocks in-callback skip branch before tri_merge", Mode::BlocksInCbSkipBranch),
    ] {
        let prog = make_prog(mode);
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail cleanly, why={:?}",
            rq.why
        );
        assert!(rq.why.is_some(), "{label} must report bail reason");
        assert!(!dxil.is_empty());
    }
}

#[test]
fn pattern_b_no_old_val_fallback_and_non_mov_transform_bails() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        ScratchCndmaskOnly,
        LatchUnguardedOverwriteT,
        NonMovTransformAfterCndmask,
    }

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3)));
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 44, vgpr(3))); // v44 = v3_old
        if matches!(mode, Mode::ScratchCndmaskOnly) {
            w.push(vop1(0x01, 45, c_int(0))); // pre-init scratch v45 so it has no header PHI
        }
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        match mode {
            Mode::ScratchCndmaskOnly => {
                // Scratch v_cndmask_b32 into v45 (never updates v3 / tmax_phi).
                w.push(vop2(0x01, 45, vgpr(3), 28));
            }
            Mode::LatchUnguardedOverwriteT => {
                // Pattern B writes v3, then B_latch (after restoring s17) unconditionally
                // overwrites v3 with v44 (`v3_old`).
                w.push(vop2(0x01, 3, vgpr(3), 28));
            }
            Mode::NonMovTransformAfterCndmask => {
                // Pattern B computes v45 = sel(v3_old, v28, cond), then transforms via
                // v_min_f32 v3, v45, v44 before updating tmax_phi, while hit_tri commits via Pattern B.
                w.push(vop2(0x01, 45, vgpr(3), 28));
                w.push(vop2(0x0F, 3, vgpr(45), 44)); // v_min_f32 v3, v45, v44
                w.push(vop2(0x01, 33, vgpr(33), 36)); // Pattern B hit_tri commit
            }
        }
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        // B_latch:
        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17 (truly unguarded!)
        if matches!(mode, Mode::LatchUnguardedOverwriteT) {
            w.push(vop1(0x01, 3, vgpr(44))); // truly unguarded overwrite v3 = v3_old
        } else {
            w.push(vop1(0x01, 3, vgpr(3)));
        }
        w.push(vopc(0xC5, c_int(3), 32));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    // 1. Scratch v_cndmask_b32 must NOT lift as CommitDecision::Mask (lifts cleanly as Never).
    let n_scratch = make_prog(Mode::ScratchCndmaskOnly);
    let plan_scratch = analyze_native(&n_scratch);
    assert_eq!(plan_scratch.lifted, [1, 0], "scratch cndmask should lift as Never");
    assert!(
        matches!(
            plan_scratch.query_list[0].callback.as_ref().unwrap().commit_decision,
            CommitDecision::Never
        ),
        "scratch cndmask must not lift as Mask, got: {:?}",
        plan_scratch.query_list[0].callback.as_ref().unwrap().commit_decision
    );

    // 2. Truly unguarded B_latch overwrite killing Pattern B v_cndmask_b32 must NOT lift as Mask.
    let n_latch_kill = make_prog(Mode::LatchUnguardedOverwriteT);
    let plan_kill = analyze_native(&n_latch_kill);
    if plan_kill.lifted == [1, 0] {
        assert!(
            matches!(
                plan_kill.query_list[0].callback.as_ref().unwrap().commit_decision,
                CommitDecision::Never
            ),
            "killed Pattern B cndmask must not lift as Mask, got: {:?}",
            plan_kill.query_list[0].callback.as_ref().unwrap().commit_decision
        );
    }

    // 3. Pattern B cndmask transformed by non-mov op (`v_min_f32`) before header PHI must bail.
    let n_non_mov = make_prog(Mode::NonMovTransformAfterCndmask);
    let (dxil_nm, rq_nm) = lowered_native(&n_non_mov);
    assert_eq!(
        rq_nm.lifted, [0, 0],
        "non-mov transform after Pattern B cndmask must bail, why={:?}",
        rq_nm.why
    );
    assert!(rq_nm.why.is_some());
    assert!(!dxil_nm.is_empty());
}

#[test]
fn callback_non_zero_non_three_and_modified_state_writes_bail() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        CbMovStateOne,
        CbMovStatePreloopReg,
        CbNegMovStateHdr,
        PostMergeCndmaskStateOne,
        PostMergeMovStateOne,
        PostMergeMovStatePreloopReg,
        PostMergeAndState,
        PostMergeAndCbCndmaskState,
        BlocksTriMergePhiStateOne,
    }

    let make_prog = |mode: Mode| -> NativeProgram {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34

        if matches!(mode, Mode::BlocksTriMergePhiStateOne) {
            let br_merge = w.len();
            w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
            // B_cb: commits v_t and writes v_state = 1 (which != 3, so it aborts traversal!).
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(vop1(0x01, 32, c_int(1)));
            // tri_merge_block:
            let merge_word = w.len();
            patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        } else {
            // Inline callback: commits v_t so `(None, None, None)` `leaks_commit` is skipped!
            match mode {
                Mode::PostMergeAndCbCndmaskState => {
                    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
                    w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3, v28, vcc_lo
                    w.push(vop1(0x01, 40, c_int(0))); // v40 = 0
                    w.push(vop2(0x01, 32, c_int(3), 40)); // v_cndmask_b32 v32, 3, 0, vcc_lo
                }
                _ => {
                    w.push(vop1(0x01, 3, vgpr(28)));
                }
            }
            match mode {
                Mode::CbMovStateOne => {
                    w.push(vop1(0x01, 32, c_int(1))); // v_mov_b32 v32, 1 (!= 3 -> aborts!)
                }
                Mode::CbMovStatePreloopReg => {
                    w.push(vop1(0x01, 32, vgpr(0))); // v_mov_b32 v32, v0 (arbitrary state!)
                }
                Mode::CbNegMovStateHdr => {
                    w.extend(vop3_mov_neg(32, vgpr(32))); // v_mov_b32_e64 v32, -v32_hdr (0x80000003 != 3!)
                }
                Mode::PostMergeCndmaskStateOne
                | Mode::PostMergeMovStateOne
                | Mode::PostMergeMovStatePreloopReg
                | Mode::PostMergeAndState
                | Mode::PostMergeAndCbCndmaskState => {}
                Mode::BlocksTriMergePhiStateOne => unreachable!(),
            }
            w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (`end`)
            match mode {
                Mode::PostMergeCndmaskStateOne => {
                    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
                    w.push(vop1(0x01, 40, c_int(1))); // v40 = 1
                    w.push(vop2(0x01, 32, c_int(3), 40)); // post-merge v_cndmask_b32 v32, 3, 1, vcc_lo!
                }
                Mode::PostMergeMovStateOne => {
                    w.push(vop1(0x01, 32, c_int(1))); // post-merge v_mov_b32 v32, 1
                }
                Mode::PostMergeMovStatePreloopReg => {
                    w.push(vop1(0x01, 32, vgpr(0))); // post-merge v_mov_b32 v32, v0
                }
                Mode::PostMergeAndState | Mode::PostMergeAndCbCndmaskState => {
                    w.push(vop1(0x01, 40, vgpr(0))); // v40 = v0
                    w.push(vop2(0x1B, 32, vgpr(32), 40)); // post-merge v_and_b32 v32, v32, v40
                }
                _ => {}
            }
        }

        // B_latch:
        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        NativeProgram { vgprs: 48, ..native(&w) }
    };

    for (label, mode) in [
        ("callback v_mov_b32 v_state, 1", Mode::CbMovStateOne),
        ("callback v_mov_b32 v_state, v_preloop", Mode::CbMovStatePreloopReg),
        ("callback negated v_mov_b32_e64 v_state, -v_state_hdr", Mode::CbNegMovStateHdr),
        ("post-merge v_cndmask_b32 v_state, 3, 1, cond", Mode::PostMergeCndmaskStateOne),
        ("post-merge v_mov_b32 v_state, 1", Mode::PostMergeMovStateOne),
        ("post-merge v_mov_b32 v_state, v_preloop", Mode::PostMergeMovStatePreloopReg),
        ("post-merge v_and_b32 v_state, v_state, v40", Mode::PostMergeAndState),
        (
            "post-merge v_and_b32 v_state, v_state, v40 after callback v_cndmask_b32",
            Mode::PostMergeAndCbCndmaskState,
        ),
        ("Blocks tri_merge_block PHI carrying v_state = 1", Mode::BlocksTriMergePhiStateOne),
    ] {
        let prog = make_prog(mode);
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail cleanly, why={:?}",
            rq.why
        );
        assert!(rq.why.is_some(), "{label} must report bail reason");
        assert!(!dxil.is_empty());
    }
}

#[test]
fn inline_guarded_scratch_state_three_clobbers_opaque_bails() {
    let _g = HwRt::on(true);

    let mut w = Vec::new();
    push_bvh64_preheader(&mut w);
    w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
    w.push(s_mov_b32(20, 128));
    let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

    // Opaque lanes get v40 = 1 before `v_cmpx_ne_u32`; callback overwrites v40 = 3 only on
    // non-opaque lanes, then post-merge copies v32 = v40 (aborting traversal for opaque hits).
    w.push(vop1(0x01, 40, c_int(1))); // v40 = 1
    w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
    w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
    w.push(vop1(0x01, 3, vgpr(28))); // commit v_t
    w.push(vop1(0x01, 40, c_int(3))); // guarded v40 = 3 (opaque lanes keep 1)
    w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
    w.push(vop1(0x01, 32, vgpr(40))); // post-merge v32 = v40

    let miss_word = w.len();
    patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
    w.push(sop1(0x03, 126, 17));
    w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    w.push(vop1(0x01, 3, vgpr(3)));
    w.push(vop1(0x01, 32, vgpr(32)));
    w.push(vop1(0x01, 33, vgpr(33)));
    w.push(sop2(0x00, 20, 20, 128 + 1));
    w.push(sopc(0x0A, 20, 128 + 2));
    emit_branch_rel(&mut w, 0x05, loop_hdr_word);

    w.extend(buffer_store_dword(3, 12));
    w.push(0xBF81_0000);
    let prog = NativeProgram { vgprs: 48, ..native(&w) };
    let (dxil, rq) = lowered_native(&prog);
    assert_eq!(
        rq.lifted, [0, 0],
        "entry-guarded v40 = 3 forwarded to v_state must bail, why={:?}",
        rq.why
    );
    assert!(rq.why.is_some());
    assert!(!dxil.is_empty());
}

#[test]
fn inline_guarded_pattern_b_c_scratch_state_clobbers_opaque_bails() {
    let _g = HwRt::on(true);

    for (label, use_cndmask) in [
        ("Pattern B guarded v_cndmask_b32 v40, 3, 0, vcc_lo", true),
        ("Pattern C guarded Always v_mov_b32 v40, 0", false),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Opaque lanes get v40 = 1 before `v_cmpx_ne_u32`; callback writes v40 only on
        // non-opaque lanes, then post-merge forwards v32 = v40.
        w.push(vop1(0x01, 40, c_int(1))); // v40 = 1
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        if use_cndmask {
            w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
            w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3, v28, vcc_lo
            w.push(vop1(0x01, 41, c_int(0))); // v41 = 0
            w.push(vop2(0x01, 40, c_int(3), 41)); // v_cndmask_b32 v40, 3, 0, vcc_lo
        } else {
            w.push(vop1(0x01, 3, vgpr(28))); // commit v_t
            w.push(vop1(0x01, 40, c_int(0))); // v_mov_b32 v40, 0 (Always)
        }
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 32, vgpr(40))); // post-merge v32 = v40

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail when opaque old dst is 1, why={:?}",
            rq.why
        );
        assert!(rq.why.is_some());
        assert!(!dxil.is_empty());
    }
}

#[test]
fn blocks_tri_merge_state_phi_non_cb_opaque_abort_bails() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        SingleCbThree,
        SingleCbZero,
        PatternATwoCbPreds,
    }

    for (label, mode) in [
        ("Blocks single cb pred v40 = 3 with search_blk arm 1", Mode::SingleCbThree),
        ("Blocks single cb pred v40 = 0 with search_blk arm 1", Mode::SingleCbZero),
        ("Blocks Pattern A two cb preds with search_blk arm 1", Mode::PatternATwoCbPreds),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Non-callback arm sets v40 = 1 before skipping to `tri_merge_block`.
        w.push(vop1(0x01, 40, c_int(1))); // v40 = 1
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

        match mode {
            Mode::SingleCbThree => {
                w.push(vop1(0x01, 3, vgpr(28)));
                w.push(vop1(0x01, 40, c_int(3)));
            }
            Mode::SingleCbZero => {
                w.push(vop1(0x01, 3, vgpr(28)));
                w.push(vop1(0x01, 40, c_int(0)));
            }
            Mode::PatternATwoCbPreds => {
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
                let br_skip = w.len();
                w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B_skip
                // B_commit:
                w.push(vop1(0x01, 3, vgpr(28)));
                w.push(vop1(0x01, 40, c_int(0)));
                let br_done = w.len();
                w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
                // B_skip:
                let skip_word = w.len();
                patch_branch_rel(&mut w, br_skip, 0x06, skip_word);
                w.push(vop1(0x01, 40, c_int(3)));
                let merge_target = w.len();
                patch_branch_rel(&mut w, br_done, 0x02, merge_target);
            }
        }

        // tri_merge_block: v40_phi = phi(cb: 3_or_0, search_blk: 1); v32 = v40_phi
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 32, vgpr(40)));

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail cleanly, why={:?}",
            rq.why
        );
        assert!(rq.why.is_some());
        assert!(!dxil.is_empty());
    }
}

#[test]
fn inline_guarded_pattern_b_c_scratch_hit_attr_clobbers_opaque_bails() {
    let _g = HwRt::on(true);

    for (label, use_cndmask) in [
        ("Pattern C guarded Always v_mov_b32 v40, v28", false),
        ("Pattern B guarded v_cndmask_b32 v40, v3, v28, vcc_lo", true),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Opaque hit commits v3, while scratch v40 is zeroed before `v_cmpx_ne_u32`.
        // Callback writes v40 only for non-opaque lanes, then post-merge copies v3 = v40,
        // clobbering opaque hits with 0.0f.
        w.extend(vop3(0x0C2, 106, c_int(1), vgpr(34), c_int(0))); // opaque == 1
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque commit to v3
        w.push(vop1(0x01, 40, c_int(0))); // scratch v40 = 0.0f
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        if use_cndmask {
            w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
            w.push(vop2(0x01, 40, vgpr(3), 28)); // v_cndmask_b32 v40, v3, v28, vcc_lo
        } else {
            w.push(vop1(0x01, 40, vgpr(28))); // v_mov_b32 v40, v28
        }
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 3, vgpr(40))); // post-merge v3 = v40

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail cleanly when opaque old dst is 0.0f, why={:?}",
            rq.why
        );
        assert!(rq.why.is_some());
        assert!(!dxil.is_empty());
    }
}

#[test]
fn inline_guarded_multihop_forwarding_clobbers_opaque_bails() {
    let _g = HwRt::on(true);

    // Counterexample 1a: Pattern B state cndmask has valid opaque old_dst = 3, but forwards
    // through an entry-guarded `v_mov_b32 v41, v40` whose opaque old_dst is 1 (aborting opaque hits).
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 40, c_int(3))); // v40_pre = 3 (valid opaque state)
        w.push(vop1(0x01, 41, c_int(1))); // v41_pre = 1 (invalid opaque state)
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3, v28, vcc_lo
        w.push(vop1(0x01, 42, c_int(0))); // v42 = 0
        w.push(vop2(0x01, 40, c_int(3), 42)); // w1: v_cndmask_b32 v40, 3, 0, vcc_lo (old_dst = 3)
        w.push(vop1(0x01, 41, vgpr(40))); // w2: guarded v_mov_b32 v41, v40 (old_dst = 1!)
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 32, vgpr(41))); // post-merge v32 = v41

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "multi-hop guarded state forwarding with invalid opaque old_dst must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("guarded in-callback commit forwarding move does not preserve opaque value")),
            "expected guarded forwarding opaque bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }

    // Counterexample 1b: Pattern B hit-attr cndmask has valid opaque old_dst, but forwards
    // through an entry-guarded `v_mov_b32 v41, v40` whose opaque old_dst is 0.0f.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 42, vgpr(3))); // v42 = v3_hdr
        w.extend(vop3(0x0C2, 106, c_int(1), vgpr(34), c_int(0))); // opaque == 1
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque commit to v3
        w.push(vop1(0x01, 40, vgpr(3))); // v40_pre = v3_op (valid opaque hit old)
        w.push(vop1(0x01, 41, c_int(0))); // v41_pre = 0.0f (invalid opaque hit old)
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        w.push(vop2(0x01, 40, vgpr(42), 28)); // w1: v_cndmask_b32 v40, v42, v28, vcc_lo
        w.push(vop1(0x01, 41, vgpr(40))); // w2: guarded v_mov_b32 v41, v40 (old_dst = 0.0f!)
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 3, vgpr(41))); // post-merge v3 = v41

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "multi-hop guarded hit-attr forwarding with invalid opaque old_dst must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("guarded in-callback commit forwarding move does not preserve opaque value")),
            "expected guarded forwarding opaque bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }
}

#[test]
fn pattern_a_hit_attr_non_cb_arm_clobbers_opaque_bails() {
    let _g = HwRt::on(true);

    let mut w = Vec::new();
    push_bvh64_preheader(&mut w);
    w.push(s_mov_b32(20, 128));
    let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

    // Non-callback arm clobbers v3 = 0.0f before branching around the Pattern A callback.
    w.push(vop1(0x01, 41, vgpr(3))); // v41 = v3_hdr
    w.push(vop1(0x01, 3, c_int(0))); // clobber v3 = 0.0f on non-callback arm!
    w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
    w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
    let br_merge = w.len();
    w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

    // B_cb_entry:
    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
    let br_skip = w.len();
    w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B_skip
    // B_commit:
    w.push(vop1(0x01, 3, vgpr(28))); // v3 = cand_t
    let br_done = w.len();
    w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
    // B_skip:
    let skip_word = w.len();
    patch_branch_rel(&mut w, br_skip, 0x06, skip_word);
    w.push(vop1(0x01, 3, vgpr(41))); // v3 = v3_hdr

    // tri_merge_block: v3_phi = phi(search_blk: 0.0f, B_commit: v28, B_skip: v41)
    let merge_word = w.len();
    patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
    patch_branch_rel(&mut w, br_done, 0x02, merge_word);
    w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

    push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
    w.extend(buffer_store_dword(3, 12));
    w.push(0xBF81_0000);
    let prog = NativeProgram { vgprs: 48, ..native(&w) };
    let (dxil, rq) = lowered_native(&prog);
    assert_eq!(
        rq.lifted, [0, 0],
        "Pattern A hit-attr tri_merge_block PHI with clobbered non-cb arm must bail, why={:?}",
        rq.why
    );
    assert!(
        rq.why
            .as_deref()
            .is_some_and(|s| s.contains("unrecognized non-callback arm in tri_merge_block PHI")),
        "expected Pattern A non-callback arm bail, got {:?}",
        rq.why
    );
    assert!(!dxil.is_empty());
}

#[test]
fn case_1b_guarded_cb_mov_feeding_tri_merge_phi_clobbers_opaque_bails() {
    let _g = HwRt::on(true);

    let lower_case1b = |w: &[u32]| -> (Vec<u8>, super::RayQueries) {
        let n_prog = NativeProgram { vgprs: 48, ..native(w) };
        let mut p = ir::build(&n_prog.code, n_prog.wave64, n_prog.vgprs).expect("ir");
        let search_b = p
            .blocks
            .iter()
            .position(|b| {
                b.insts.len() >= 2
                    && b.insts[b.insts.len() - 2].name() == "v_cmpx_ne_u32"
                    && b.insts[b.insts.len() - 1].name() == "s_cbranch_execz"
            })
            .expect("search_blk with v_cmpx_ne_u32 + s_cbranch_execz");
        let crate::ir::Exit::Branch { taken: merge_b, not_taken: cb_entry_b } = p.blocks[search_b].exit
        else {
            panic!("expected Branch exit in search_blk");
        };
        p.blocks[search_b].insts.pop();
        p.blocks[search_b].exit = crate::ir::Exit::Jump(cb_entry_b);
        if let Some(pos) = p.blocks[merge_b].preds.iter().position(|&pr| pr == search_b) {
            p.blocks[merge_b].preds.remove(pos);
            for phi in &mut p.blocks[merge_b].phis {
                phi.args.remove(pos);
            }
        }
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n_prog.layout, n_prog.stage, Some(&st)).expect("resources");
        let io = io::raise(&p, &n_prog).expect("io");
        let l = lower::lower(&lower::Parts {
            native: &n_prog,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        (l.dxil, l.ray_queries)
    };

    // Counterexample 3a: Case 1b (`without_execz_skips`) guarded `v40 = 3` in two callback
    // blocks with `old_dst = 1` feeding `tri_merge_block` state PHI.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 40, c_int(1))); // v40_pre = 1 (invalid opaque state)
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_skip_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block (stripped for Case 1b)

        // cb_head:
        w.push(vop1(0x01, 3, vgpr(28))); // commit v_t (Always)
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        let br_b2 = w.len();
        w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B2
        // B1:
        w.push(vop1(0x01, 40, c_int(3))); // guarded v40 = 3 (old_dst = 1!)
        let br_merge = w.len();
        w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
        // B2:
        let b2_word = w.len();
        patch_branch_rel(&mut w, br_b2, 0x06, b2_word);
        w.push(vop1(0x01, 40, c_int(3))); // guarded v40 = 3 (old_dst = 1!)

        // tri_merge_block:
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_skip_merge, 0x08, merge_word);
        patch_branch_rel(&mut w, br_merge, 0x02, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 32, vgpr(40))); // post-merge v32 = v40_phi

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        let (dxil, rq) = lower_case1b(&w);
        assert_eq!(
            rq.lifted, [0, 0],
            "Case 1b guarded v40 = 3 feeding tri_merge_block state PHI with old_dst = 1 must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("unrecognized abort state flow through tri_merge_block PHI")),
            "expected Case 1b guarded state PHI bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }

    // Counterexample 3b: Case 1b (`without_execz_skips`) guarded `v40 = v28` in two non-dominating
    // callback blocks with `old_dst = 0.0f` feeding `tri_merge_block` hit-attr PHI.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.extend(vop3(0x0C2, 106, c_int(1), vgpr(34), c_int(0))); // opaque == 1
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque commit to v3
        w.push(vop1(0x01, 40, c_int(0))); // v40_pre = 0.0f (invalid opaque hit old)
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_skip_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block (stripped for Case 1b)

        // cb_head:
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        let br_b2 = w.len();
        w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B2
        // B1:
        w.push(vop1(0x01, 40, vgpr(28))); // guarded v40 = v28 (old_dst = 0.0f!)
        let br_merge = w.len();
        w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
        // B2:
        let b2_word = w.len();
        patch_branch_rel(&mut w, br_b2, 0x06, b2_word);
        w.push(vop1(0x01, 40, vgpr(28))); // guarded v40 = v28 (old_dst = 0.0f!)

        // tri_merge_block:
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_skip_merge, 0x08, merge_word);
        patch_branch_rel(&mut w, br_merge, 0x02, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
        w.push(vop1(0x01, 3, vgpr(40))); // post-merge v3 = v40_phi

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.push(0xBF81_0000);
        let (dxil, rq) = lower_case1b(&w);
        assert_eq!(
            rq.lifted, [0, 0],
            "Case 1b guarded v40 = v28 feeding tri_merge_block hit-attr PHI with old_dst = 0.0f must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("guarded callback arm in tri_merge_block PHI does not preserve opaque value")),
            "expected Case 1b guarded hit-attr PHI bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }
}

#[test]
fn guarded_cb_mov_chain_over_16_hops_bails() {
    let _g = HwRt::on(true);

    // Case 1b (`without_execz_skips`): a >16-hop guarded `v_mov_b32` chain in `cb_site_set`
    // where the outer 16 hops have valid `old_dst = 3` and the 17th hop (`v40 = 3`) has
    // invalid `old_dst = 1` must fail closed rather than failing open past the 16-hop cap.
    let mut w = Vec::new();
    push_bvh64_preheader(&mut w);
    w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
    w.push(s_mov_b32(20, 128));
    let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

    w.push(vop1(0x01, 40, c_int(1))); // v40_pre = 1 (invalid opaque state)
    w.push(vop1(0x01, 41, c_int(3))); // v41_pre = 3 (valid opaque state)
    w.push(vop1(0x01, 42, c_int(3))); // v42_pre = 3 (valid opaque state)
    w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
    w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
    let br_skip_merge = w.len();
    w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block (stripped for Case 1b)

    // cb_head:
    w.push(vop1(0x01, 3, vgpr(28))); // commit v_t (Always)
    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
    let br_b2 = w.len();
    w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B2
    // B1: 17-hop guarded v_mov_b32 chain ending in v41
    w.push(vop1(0x01, 40, c_int(3))); // hop 17: old_dst = 1 (invalid!)
    w.push(vop1(0x01, 41, vgpr(40))); // hop 16: old_dst = 3
    for _ in 0..8 {
        w.push(vop1(0x01, 42, vgpr(41)));
        w.push(vop1(0x01, 41, vgpr(42)));
    }
    let br_merge = w.len();
    w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
    // B2:
    let b2_word = w.len();
    patch_branch_rel(&mut w, br_b2, 0x06, b2_word);
    w.push(vop1(0x01, 41, c_int(3))); // old_dst = 3

    // tri_merge_block:
    let merge_word = w.len();
    patch_branch_rel(&mut w, br_skip_merge, 0x08, merge_word);
    patch_branch_rel(&mut w, br_merge, 0x02, merge_word);
    w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
    w.push(vop1(0x01, 32, vgpr(41))); // post-merge v32 = v41_phi

    let miss_word = w.len();
    patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
    w.push(sop1(0x03, 126, 17));
    w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    w.push(vop1(0x01, 3, vgpr(3)));
    w.push(vop1(0x01, 32, vgpr(32)));
    w.push(vop1(0x01, 33, vgpr(33)));
    w.push(sop2(0x00, 20, 20, 128 + 1));
    w.push(sopc(0x0A, 20, 128 + 2));
    emit_branch_rel(&mut w, 0x05, loop_hdr_word);

    w.extend(buffer_store_dword(3, 12));
    w.push(0xBF81_0000);

    let n_prog = NativeProgram { vgprs: 48, ..native(&w) };
    let mut p = ir::build(&n_prog.code, n_prog.wave64, n_prog.vgprs).expect("ir");
    let search_b = p
        .blocks
        .iter()
        .position(|b| {
            b.insts.len() >= 2
                && b.insts[b.insts.len() - 2].name() == "v_cmpx_ne_u32"
                && b.insts[b.insts.len() - 1].name() == "s_cbranch_execz"
        })
        .expect("search_blk with v_cmpx_ne_u32 + s_cbranch_execz");
    let crate::ir::Exit::Branch { taken: merge_b, not_taken: cb_entry_b } = p.blocks[search_b].exit
    else {
        panic!("expected Branch exit in search_blk");
    };
    p.blocks[search_b].insts.pop();
    p.blocks[search_b].exit = crate::ir::Exit::Jump(cb_entry_b);
    if let Some(pos) = p.blocks[merge_b].preds.iter().position(|&pr| pr == search_b) {
        p.blocks[merge_b].preds.remove(pos);
        for phi in &mut p.blocks[merge_b].phis {
            phi.args.remove(pos);
        }
    }
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &n_prog.layout, n_prog.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &n_prog).expect("io");
    let l = lower::lower(&lower::Parts {
        native: &n_prog,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    assert_eq!(
        l.ray_queries.lifted, [0, 0],
        "over-16-hop guarded callback mov chain must fail closed, why={:?}",
        l.ray_queries.why
    );
    assert!(
        l.ray_queries
            .why
            .as_deref()
            .is_some_and(|s| s.contains("unrecognized abort state flow through tri_merge_block PHI")),
        "expected fail-closed state PHI bail, got {:?}",
        l.ray_queries.why
    );
    assert!(!l.dxil.is_empty());
}

#[test]
fn guarded_cand_u_copied_via_unguarded_mov_bails() {
    let _g = HwRt::on(true);

    // `cand_u` (v38) is computed under an inline EXEC guard (`v0 != 0`) with `old_dst = 0.0f`,
    // then copied via an unguarded `v_mov_b32 v40, v38` into the non-callback arm of the
    // `tri_merge_block` PHI for `hit_u` (v35). `is_plain_cand_kind` must reject guarded `xs`.
    let mut w = Vec::new();
    push_bvh64_preheader(&mut w);
    w.push(vop1(0x01, 35, c_int(0))); // v35 = hit_u_hdr = 0.0f
    w.push(s_mov_b32(20, 128));
    let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

    w.push(vop1(0x01, 42, vgpr(3))); // v42 = v3_hdr
    w.push(vop1(0x01, 41, vgpr(35))); // v41 = v35_hdr
    w.push(vop1(0x01, 38, c_int(0))); // v38 = 0.0f
    w.push(sop1(0x03, 19, 126)); // s19 = exec_lo
    w.push(vopc(0xD5, c_int(0), 0)); // v_cmpx_ne_u32 exec_lo, 0, v0 (narrow guard!)
    w.push(vop2(0x08, 38, vgpr(29), 21)); // guarded cand_u: v_mul_f32 v38, v29 (inv_d), v21 (u_num)
    w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
    w.push(vop1(0x01, 40, vgpr(38))); // unguarded copy of guarded cand_u!
    w.push(vop1(0x01, 35, vgpr(40))); // non-callback arm of hit_u PHI = v40
    w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
    w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
    let br_merge = w.len();
    w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

    // B_cb_entry:
    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
    let br_skip = w.len();
    w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B_skip
    // B_commit:
    w.push(vop1(0x01, 3, vgpr(28))); // v3 = cand_t
    w.push(vop1(0x01, 35, vgpr(38))); // v35 = cand_u
    let br_done = w.len();
    w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
    // B_skip:
    let skip_word = w.len();
    patch_branch_rel(&mut w, br_skip, 0x06, skip_word);
    w.push(vop1(0x01, 3, vgpr(42))); // v3 = v3_hdr
    w.push(vop1(0x01, 35, vgpr(41))); // v35 = v35_hdr

    // tri_merge_block:
    let merge_word = w.len();
    patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
    patch_branch_rel(&mut w, br_done, 0x02, merge_word);
    w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

    let miss_word = w.len();
    patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
    w.push(sop1(0x03, 126, 17));
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    w.push(vop1(0x01, 3, vgpr(3)));
    w.push(vop1(0x01, 35, vgpr(35)));
    w.push(vop1(0x01, 33, vgpr(33)));
    w.push(sop2(0x00, 20, 20, 128 + 1));
    w.push(sopc(0x0A, 20, 128 + 2));
    emit_branch_rel(&mut w, 0x05, loop_hdr_word);

    w.push(vop2(0x1C, 3, vgpr(3), 35)); // keep v35 live
    w.extend(buffer_store_dword(3, 12));
    w.push(0xBF81_0000);
    let prog = NativeProgram { vgprs: 48, ..native(&w) };
    let (dxil, rq) = lowered_native(&prog);
    assert_eq!(
        rq.lifted, [0, 0],
        "guarded cand_u copied via unguarded mov into non-callback arm must bail, why={:?}",
        rq.why
    );
    assert!(
        rq.why
            .as_deref()
            .is_some_and(|s| s.contains("unrecognized non-callback arm in tri_merge_block PHI")),
        "expected guarded cand_u non-callback arm bail, got {:?}",
        rq.why
    );
    assert!(!dxil.is_empty());
}

#[test]
fn pattern_a_mixed_state_and_cur_tri_phi_bails() {
    let _g = HwRt::on(true);

    // Pattern A: `v32_phi` feeds the latch `!= 3` state check (`is_state_phi == true`),
    // receives `cur_tri` (`v36`) on `B_commit` and `3` on `B_skip`. Pattern A must NOT
    // fall through from `is_state_phi` into `cand_kind_of`, which would miscompile abort
    // behavior and corrupt `hit_tri_phi`.
    let mut w = Vec::new();
    push_bvh64_preheader(&mut w);
    w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
    w.push(s_mov_b32(20, 128));
    let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

    w.push(vop1(0x01, 41, vgpr(3))); // v41 = v3_hdr
    w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
    w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
    let br_merge = w.len();
    w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

    // B_cb_entry:
    w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
    let br_skip = w.len();
    w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B_skip
    // B_commit:
    w.push(vop1(0x01, 3, vgpr(28))); // v3 = cand_t
    w.push(vop1(0x01, 32, vgpr(36))); // v32 = cur_tri (NOT 0!)
    let br_done = w.len();
    w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
    // B_skip:
    let skip_word = w.len();
    patch_branch_rel(&mut w, br_skip, 0x06, skip_word);
    w.push(vop1(0x01, 3, vgpr(41))); // v3 = v3_hdr
    w.push(vop1(0x01, 32, c_int(3))); // v32 = 3

    // tri_merge_block:
    let merge_word = w.len();
    patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
    patch_branch_rel(&mut w, br_done, 0x02, merge_word);
    w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

    let miss_word = w.len();
    patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
    w.push(sop1(0x03, 126, 17));
    w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
    w.push(vop1(0x01, 14, vgpr(14)));
    w.push(vop1(0x01, 15, vgpr(15)));
    w.push(vop1(0x01, 13, vgpr(13)));
    w.push(vop1(0x01, 3, vgpr(3)));
    w.push(vop1(0x01, 32, vgpr(32)));
    w.push(vop1(0x01, 33, vgpr(33)));
    w.push(sop2(0x00, 20, 20, 128 + 1));
    w.push(sopc(0x0A, 20, 128 + 2));
    emit_branch_rel(&mut w, 0x05, loop_hdr_word);

    w.push(vop2(0x1C, 3, vgpr(3), 32)); // keep v32 live
    w.extend(buffer_store_dword(3, 12));
    w.push(0xBF81_0000);
    let prog = NativeProgram { vgprs: 48, ..native(&w) };
    let (dxil, rq) = lowered_native(&prog);
    assert_eq!(
        rq.lifted, [0, 0],
        "Pattern A state PHI mixing cur_tri and 3 must bail, why={:?}",
        rq.why
    );
    assert!(
        rq.why
            .as_deref()
            .is_some_and(|s| s.contains("unrecognized callback arm in tri_merge_block PHI")),
        "expected state PHI bail, got {:?}",
        rq.why
    );
    assert!(!dxil.is_empty());
}

#[test]
fn multi_phi_fanout_guarded_cb_mov_bad_old_dst_and_conflicting_guard_bail() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        BadOldDstHiddenByFanout,
        ConflictingGuardHiddenByFanout,
    }

    // `CallbackKind::Blocks` (`cb_preds.len() == 1`) with header PHIs `v3_hdr` (`tmax_phi`),
    // `v33_hdr` (`hit_tri_phi`), and a loop-carried dead VGPR `v45_hdr` (`v_mov_b32 v45, v45`
    // at latch). Inside `cb_head`, `v_mov_b32 v45, v3` fans `v3_cb` out to BOTH `v3_hdr` and
    // `v45_hdr`. Multi-PHI fanout must never hide an invalid `old_dst` or conflicting inner
    // `GuardBool` on `tmax_phi`.
    for (mode, label, expected_why) in [
        (
            Mode::BadOldDstHiddenByFanout,
            "invalid old_dst hidden behind v45 fanout",
            "guarded callback move does not preserve old committed value",
        ),
        (
            Mode::ConflictingGuardHiddenByFanout,
            "conflicting inner guard hidden behind v45 fanout",
            "conflicting commit guards across direct callback moves",
        ),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 45, c_int(0))); // dead loop-carried v45
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

        // cb_head:
        match mode {
            Mode::BadOldDstHiddenByFanout => {
                w.push(vop1(0x01, 3, c_int(0))); // clobbers old_dst of v3 to 0.0f!
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // gb: v0 != 0
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(vop1(0x01, 33, vgpr(36))); // valid hit_tri_phi under gb (old_dst = v33_hdr)
                w.push(vop1(0x01, 3, vgpr(28))); // invalid old_dst = 0.0f under gb!
                w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
                w.push(vop1(0x01, 45, vgpr(3))); // fanout v3_cb -> v45_hdr
            }
            Mode::ConflictingGuardHiddenByFanout => {
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // gb: v0 != 0
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(vop1(0x01, 33, vgpr(36))); // valid hit_tri_phi under gb
                w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
                w.extend(vop3(0x0C2, 106, c_int(0), vgpr(0), c_int(0))); // gb2: v0 == 0 (conflicts with gb!)
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(vop1(0x01, 3, vgpr(28))); // valid old_dst = v3_hdr, conflicting guard gb2!
                w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
                w.push(vop1(0x01, 45, vgpr(3))); // fanout v3_cb -> v45_hdr
            }
        }

        // tri_merge_block:
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 45, vgpr(45))); // carry dead v45 around latch
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why.as_deref().is_some_and(|s| s.contains(expected_why)),
            "{label}: expected skip reason containing {expected_why:?}, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }
}

#[test]
fn mismatched_cand_kind_and_invalid_old_val_cndmask_bail() {
    let _g = HwRt::on(true);

    // 1. Pattern C (`CallbackKind::Inline`): committing `cur_tri` into `tmax_phi` (`v3`) alongside
    //    a valid `hit_tri_phi` commit must bail instead of silently skipping the mismatched write.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        w.push(vop1(0x01, 33, vgpr(36))); // valid hit_tri_phi = cur_tri
        w.push(vop1(0x01, 3, vgpr(36))); // INVALID: tmax_phi = cur_tri!
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "Pattern C Inline writing cur_tri into tmax_phi must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("callback move routes mismatched candidate attribute")),
            "expected Pattern C mismatched-attr bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }

    // 2. Pattern A (`CallbackKind::Blocks` with B_commit/B_skip): routing `cur_tri` into `tmax_phi`
    //    must bail instead of falling into `_ => {}`.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 41, vgpr(3))); // v41 = v3_hdr
        w.push(vop1(0x01, 42, vgpr(33))); // v42 = v33_hdr
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

        // B_cb_entry:
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        let br_skip = w.len();
        w.push(sopp(0x06, 0)); // s_cbranch_vccz -> B_skip
        // B_commit:
        w.push(vop1(0x01, 3, vgpr(36))); // INVALID: tmax_phi = cur_tri!
        w.push(vop1(0x01, 33, vgpr(36))); // hit_tri_phi = cur_tri
        let br_done = w.len();
        w.push(sopp(0x02, 0)); // s_branch -> tri_merge_block
        // B_skip:
        let skip_word = w.len();
        patch_branch_rel(&mut w, br_skip, 0x06, skip_word);
        w.push(vop1(0x01, 3, vgpr(41))); // v3 = v3_hdr
        w.push(vop1(0x01, 33, vgpr(42))); // v33 = v33_hdr

        // tri_merge_block:
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        patch_branch_rel(&mut w, br_done, 0x02, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "Pattern A routing cur_tri into tmax_phi must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("callback merge PHI routes non-t candidate attribute to tmax PHI")),
            "expected Pattern A non-t-to-tmax bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }

    // 3. Pattern B (`CallbackKind::Inline`): `v_cndmask_b32` with non-PHI `old_v = v_zero` and
    //    `cur_tri` updating `tmax_phi` alongside a valid `hit_tri_phi` cndmask must bail.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 40, c_int(0))); // non-PHI zero VGPR
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        w.push(vop2(0x01, 33, vgpr(33), 36)); // valid Pattern B hit_tri_phi
        w.push(vop2(0x01, 3, vgpr(40), 36)); // INVALID: old_v = v_zero, cand = cur_tri -> tmax_phi!
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "Pattern B cndmask with non-PHI old_v feeding tmax_phi must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("callback commit cndmask has mismatched attribute kind or invalid old value")),
            "expected Pattern B invalid-old-val bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }

    // 4. `validate_tri_merge_phi`: a Pattern B `v_cndmask_b32` validated for `hit_tri_phi`
    //    reused to feed `tmax_phi` through `tri_merge_block` must bail.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

        // cb_head:
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        w.push(vop2(0x01, 33, vgpr(33), 36)); // Pattern B validated for hit_tri_phi
        w.push(vop1(0x01, 3, vgpr(33))); // INVALID: reuses hit_tri cndmask output to feed tmax_phi!

        // tri_merge_block:
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "cross-PHI reuse of Pattern B cndmask for tmax_phi must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why
                .as_deref()
                .is_some_and(|s| s.contains("callback commit cndmask has mismatched attribute kind or invalid old value")),
            "expected cross-PHI cndmask reuse bail, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }
}

#[test]
fn unaudited_callback_tmax_writes_bail() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        NeverInlineConstZero,
        NeverInlineAddF32,
        CommitInlineAddF32,
        CommitBlocksConstZero,
    }

    for (mode, label, expected_why) in [
        (
            Mode::NeverInlineConstZero,
            "Never Inline v_mov_b32 v3, 0",
            "unhandled committed attribute write in callback",
        ),
        (
            Mode::NeverInlineAddF32,
            "Never Inline v_add_f32 v3, v3, 1.0",
            "unhandled committed attribute write in callback",
        ),
        (
            Mode::CommitInlineAddF32,
            "Commit Inline v_add_f32 v3, v28, 1.0",
            "unhandled committed attribute write in callback",
        ),
        (
            Mode::CommitBlocksConstZero,
            "Commit Blocks v_mov_b32 v3, 0",
            "unhandled committed attribute flow through tri_merge_block PHI",
        ),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        match mode {
            Mode::NeverInlineConstZero => {
                w.push(vop1(0x01, 3, c_int(0))); // v_mov_b32 v3, 0
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::NeverInlineAddF32 => {
                w.push(vop2(0x03, 3, 242, 3)); // v_add_f32 v3, 1.0, v3
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::CommitInlineAddF32 => {
                w.push(vop1(0x01, 33, vgpr(36))); // valid hit_tri_phi commit
                w.push(vop2(0x03, 3, 242, 28)); // v_add_f32 v3, 1.0, v28
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::CommitBlocksConstZero => {
                let br_merge = w.len();
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
                w.push(vop1(0x01, 33, vgpr(36))); // valid hit_tri_phi commit
                w.push(vop1(0x01, 3, c_int(0))); // unaudited constant 0 write to tmax_phi
                let merge_word = w.len();
                patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
        }

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why.as_deref().is_some_and(|s| s.contains(expected_why)),
            "{label}: expected skip reason containing {expected_why:?}, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }
}

#[test]
fn post_merge_mov_clobbering_opaque_hit_tmax_or_state_bails() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        InlineAlwaysClobberOpaqueTmax,
        InlineNeverClobberOpaqueTmax,
        BlocksClobberOpaqueTmax,
        InlineGuardedClobberOpaqueState,
        InlineUnguardedClobberOpaqueState,
    }

    for (mode, label, expected_why) in [
        (
            Mode::InlineAlwaysClobberOpaqueTmax,
            "post-merge unguarded v_mov_b32 v3, v40 clobbering opaque tmax (Inline Always)",
            "unhandled committed attribute write in callback",
        ),
        (
            Mode::InlineNeverClobberOpaqueTmax,
            "post-merge unguarded v_mov_b32 v3, v40 clobbering opaque tmax (Inline Never)",
            "unhandled committed attribute write in callback",
        ),
        (
            Mode::BlocksClobberOpaqueTmax,
            "post-merge unguarded v_mov_b32 v3, v40 clobbering opaque tmax (Blocks)",
            "unhandled committed attribute write in callback",
        ),
        (
            Mode::InlineGuardedClobberOpaqueState,
            "post-merge guarded v_mov_b32 v32, 3 clobbering opaque accept_first_hit state",
            "unhandled abort state write in callback",
        ),
        (
            Mode::InlineUnguardedClobberOpaqueState,
            "post-merge unguarded v_mov_b32 v32, 3 clobbering opaque accept_first_hit state",
            "unhandled abort state write in callback",
        ),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        let is_state_mode = matches!(
            mode,
            Mode::InlineGuardedClobberOpaqueState | Mode::InlineUnguardedClobberOpaqueState
        );
        if is_state_mode {
            w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        }
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Pre-callback opaque-hit update before `ni: v_cmpx_ne_u32 exec_lo, 1, v34`.
        if is_state_mode {
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34 (opaque?)
            w.extend(vop3(0x101, 32, c_int(3), c_int(0), 106)); // v_cndmask_b32_e64 v32, 3, 0, vcc_lo
        } else {
            w.push(vop1(0x01, 40, vgpr(3))); // v40 = v3_hdr (pre-hit tmax)
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34 (opaque?)
            w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3, v28, vcc_lo
        }

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        match mode {
            Mode::InlineAlwaysClobberOpaqueTmax => {
                w.push(vop1(0x01, 33, vgpr(36))); // valid hit_tri_phi commit (Always)
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(40))); // post-merge clobber v3 = v3_hdr!
            }
            Mode::InlineNeverClobberOpaqueTmax => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18 (empty callback -> Never)
                w.push(vop1(0x01, 3, vgpr(40))); // post-merge clobber v3 = v3_hdr!
            }
            Mode::BlocksClobberOpaqueTmax => {
                let br_merge = w.len();
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
                w.push(vop1(0x01, 33, vgpr(36))); // valid hit_tri_phi commit in B_cb
                let merge_word = w.len();
                patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 3, vgpr(40))); // post-merge clobber v3 = v3_hdr!
            }
            Mode::InlineGuardedClobberOpaqueState => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(vop1(0x01, 32, c_int(3))); // post-merge guarded clobber v32 = 3!
                w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
            }
            Mode::InlineUnguardedClobberOpaqueState => {
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
                w.push(vop1(0x01, 32, c_int(3))); // post-merge unguarded clobber v32 = 3!
            }
        }

        if is_state_mode {
            let miss_word = w.len();
            patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
            w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
            w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
            w.push(vop1(0x01, 14, vgpr(14)));
            w.push(vop1(0x01, 15, vgpr(15)));
            w.push(vop1(0x01, 13, vgpr(13)));
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 32, vgpr(32)));
            w.push(vop1(0x01, 33, vgpr(33)));
            w.push(sop2(0x00, 20, 20, 128 + 1));
            w.push(sopc(0x0A, 20, 128 + 2));
            emit_branch_rel(&mut w, 0x05, loop_hdr_word);
        } else {
            push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        }

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why.as_deref().is_some_and(|s| s.contains(expected_why)),
            "{label}: expected skip reason containing {expected_why:?}, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }
}

#[test]
fn in_callback_exec_widening_clobbering_opaque_hit_bails() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy)]
    enum Mode {
        BlocksWidenClobberOpaqueTmax,
        BlocksWidenClobberOpaqueState,
        BlocksWidenOrSaveexecClobberOpaqueTmax,
        BlocksWidenWrexecOuterClobberOpaqueTmax,
        InlineAliasedSaveexecRestoreTmax,
        InlineAliasedSaveexecRestoreState,
    }

    for (mode, label, expected_why) in [
        (
            Mode::BlocksWidenClobberOpaqueTmax,
            "CallbackKind::Blocks s_mov_b32 exec_lo, s18 clobbering opaque tmax",
            "callback widens EXEC outside non-opaque entry mask",
        ),
        (
            Mode::BlocksWidenClobberOpaqueState,
            "CallbackKind::Blocks s_mov_b32 exec_lo, s18 clobbering opaque accept_first_hit state",
            "callback widens EXEC outside non-opaque entry mask",
        ),
        (
            Mode::BlocksWidenOrSaveexecClobberOpaqueTmax,
            "CallbackKind::Blocks s_or_saveexec_b32 s19, s18 clobbering opaque tmax",
            "callback widens EXEC outside non-opaque entry mask",
        ),
        (
            Mode::BlocksWidenWrexecOuterClobberOpaqueTmax,
            "CallbackKind::Blocks s_andn2_wrexec_b32 s22, s18 widening to opaque lanes",
            "callback widens EXEC outside non-opaque entry mask",
        ),
        (
            Mode::InlineAliasedSaveexecRestoreTmax,
            "CallbackKind::Inline aliased s21=s18 closing inner saveexec + Pattern B tmax",
            "inner EXEC restore in inline callback does not match saved inner EXEC",
        ),
        (
            Mode::InlineAliasedSaveexecRestoreState,
            "CallbackKind::Inline aliased s21=s18 closing inner saveexec + Pattern B state",
            "inner EXEC restore in inline callback does not match saved inner EXEC",
        ),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        let is_state_mode = matches!(
            mode,
            Mode::BlocksWidenClobberOpaqueState | Mode::InlineAliasedSaveexecRestoreState
        );
        if is_state_mode {
            w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        }
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Pre-callback opaque-hit update before `ni: v_cmpx_ne_u32 exec_lo, 1, v34`.
        if is_state_mode {
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34 (opaque?)
            w.extend(vop3(0x101, 32, c_int(3), c_int(0), 106)); // v_cndmask_b32_e64 v32, 3, 0, vcc_lo
        } else {
            w.push(vop1(0x01, 40, vgpr(3))); // v40 = v3_hdr (pre-hit tmax)
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34 (opaque?)
            w.push(vop2(0x01, 3, vgpr(3), 28)); // v_cndmask_b32 v3, v3, v28, vcc_lo
        }

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo (search_exec)
        if matches!(
            mode,
            Mode::InlineAliasedSaveexecRestoreTmax | Mode::InlineAliasedSaveexecRestoreState
        ) {
            w.push(sop1(0x03, 21, 18)); // s21 = s18 (aliased outer search_exec!)
        }
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34 (ni_exec_bool)

        match mode {
            Mode::BlocksWidenClobberOpaqueTmax => {
                let br_merge = w.len();
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
                w.push(sop1(0x03, 126, 18)); // widens EXEC back to search_exec!
                w.push(vop1(0x01, 3, vgpr(40))); // clobbers opaque-hit tmax!
                let merge_word = w.len();
                patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::BlocksWidenClobberOpaqueState => {
                let br_merge = w.len();
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
                w.push(sop1(0x03, 126, 18)); // widens EXEC back to search_exec!
                w.push(vop1(0x01, 32, c_int(3))); // clobbers opaque-hit accept_first_hit state!
                let merge_word = w.len();
                patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::BlocksWidenOrSaveexecClobberOpaqueTmax => {
                let br_merge = w.len();
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
                w.push(sop1(0x3D, 19, 18)); // s_or_saveexec_b32 s19, s18 (widens EXEC!)
                w.push(vop1(0x01, 3, vgpr(40))); // clobbers opaque-hit tmax!
                w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
                let merge_word = w.len();
                patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::BlocksWidenWrexecOuterClobberOpaqueTmax => {
                let br_merge = w.len();
                w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block
                w.push(sop1(0x47, 22, 18)); // s_andn2_wrexec_b32 s22, s18 (activates opaque lanes!)
                w.push(vop1(0x01, 3, vgpr(40))); // clobbers opaque-hit tmax!
                let merge_word = w.len();
                patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::InlineAliasedSaveexecRestoreTmax => {
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(sop1(0x03, 126, 21)); // s_mov_b32 exec_lo, s21 (widens to search_exec!)
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
                w.push(vop2(0x01, 3, vgpr(40), 28)); // v_cndmask_b32 v3, v40, v28, vcc_lo
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
            Mode::InlineAliasedSaveexecRestoreState => {
                w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
                w.push(sop1(0x03, 126, 21)); // s_mov_b32 exec_lo, s21 (widens to search_exec!)
                w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
                w.extend(vop3(0x101, 32, c_int(3), c_int(0), 106)); // v_cndmask_b32_e64 v32, 3, 0, vcc_lo
                w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18
            }
        }

        if is_state_mode {
            let miss_word = w.len();
            patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
            w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17
            w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
            w.push(vop1(0x01, 14, vgpr(14)));
            w.push(vop1(0x01, 15, vgpr(15)));
            w.push(vop1(0x01, 13, vgpr(13)));
            w.push(vop1(0x01, 3, vgpr(3)));
            w.push(vop1(0x01, 32, vgpr(32)));
            w.push(vop1(0x01, 33, vgpr(33)));
            w.push(sop2(0x00, 20, 20, 128 + 1));
            w.push(sopc(0x0A, 20, 128 + 2));
            emit_branch_rel(&mut w, 0x05, loop_hdr_word);
        } else {
            push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        }

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "{label} must bail, why={:?}",
            rq.why
        );
        assert!(
            rq.why.as_deref().is_some_and(|s| s.contains(expected_why)),
            "{label}: expected skip reason containing {expected_why:?}, got {:?}",
            rq.why
        );
        assert!(!dxil.is_empty());
    }
}


/// Phase 3 Pattern 1: post-merge BVH software iteration-overflow watchdog clamp
/// (`v_cndmask_b32 v_state, 0, v_state, iter < K` with `K >= 1024`) lifts cleanly
/// when `iter` is a pure `+1` BVH-internal counter initialized to a constant `< K`,
/// and fails closed on wrong polarity, small threshold, dynamic init, callback-mutated
/// counter, guarded increment, or non-zero fallback.
#[test]
fn post_merge_iter_overflow_watchdog_lifts_and_rejects_unsound_clamps() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        ValidGt,
        ValidInvertedLe,
        WrongPolarityLt,
        SmallThreshold,
        HighInitNearThreshold,
        DynamicInit,
        CallbackMutatedCounter,
        OpaqueOnlyStateZeroWithCbMutatedCounter,
        GuardedCounterInc,
        NonZeroFallback,
    }

    for (mode, label, expect_lift) in [
        (Mode::ValidGt, "valid watchdog (65535 > iter ? state : 0)", true),
        (Mode::ValidInvertedLe, "valid inverted watchdog (65535 <= iter ? 0 : state)", true),
        (Mode::WrongPolarityLt, "wrong polarity (65535 < iter ? state : 0)", false),
        (Mode::SmallThreshold, "small threshold (16 > iter ? state : 0)", false),
        (Mode::HighInitNearThreshold, "high init c0=65534 with K=65535 (1-iter cap)", false),
        (Mode::DynamicInit, "dynamic counter init from v0", false),
        (Mode::CallbackMutatedCounter, "counter mutated inside callback", false),
        (
            Mode::OpaqueOnlyStateZeroWithCbMutatedCounter,
            "opaque-only v_state=0 with callback-mutated watchdog counter",
            false,
        ),
        (Mode::GuardedCounterInc, "guarded counter increment", false),
        (Mode::NonZeroFallback, "non-zero fallback (65535 > iter ? state : 3)", false),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 32, c_int(3))); // v32 = v_state = 3
        if mode == Mode::DynamicInit {
            w.push(vop1(0x01, 42, vgpr(0))); // v42 = dynamic v0 (not const < K)
        } else if mode == Mode::HighInitNearThreshold {
            w.extend([vop1(0x01, 42, 255), 65534]); // c0 = 65534, K = 65535 -> 1 iter!
        } else {
            w.push(vop1(0x01, 42, c_int(0))); // v42 = iter = 0
        }
        w.push(s_mov_b32(20, 128));

        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Opaque hit sets `v32 = 0` before `v_cmpx_ne_u32` (accept-first-hit).
        w.push(vop1(0x01, 43, vgpr(33))); // v43 = old hit_tri before opaque overwrite
        w.push(vop1(0x01, 32, c_int(0)));
        w.push(vop1(0x01, 33, vgpr(36))); // opaque committed cur_tri
        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

        // Non-opaque callback commits on `v0 != 0` via Pattern B `v_cndmask_b32`.
        if matches!(
            mode,
            Mode::CallbackMutatedCounter | Mode::OpaqueOnlyStateZeroWithCbMutatedCounter
        ) {
            w.push(vop2(0x25, 42, c_int(1), 42)); // illegal callback counter mutation
        }
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
        if mode != Mode::OpaqueOnlyStateZeroWithCbMutatedCounter {
            w.extend(vop3(0x101, 32, c_int(3), c_int(0), 106)); // v_cndmask_b32 v32, 3, 0, vcc_lo
        }
        w.push(vop2(0x01, 33, vgpr(43), 36)); // v_cndmask_b32 v33, old_hit_tri, v36, vcc_lo
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17)); // s_mov_b32 exec_lo, s17

        // Increment `v42` unconditionally in latch (or guarded for negative test).
        if mode == Mode::GuardedCounterInc {
            w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // vcc_lo = (v0 != 0)
            w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo
            w.push(vop2(0x25, 42, c_int(1), 42)); // guarded v_add_nc_u32 v42, 1, v42
            w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
        } else {
            w.push(vop2(0x25, 42, c_int(1), 42)); // v_add_nc_u32 v42, 1, v42
        }

        // Post-merge iteration-overflow watchdog clamp before latch state check.
        match mode {
            Mode::ValidGt => {
                w.extend([vopc(0xC4, 255, 42), 65535]); // v_cmp_gt_u32 vcc_lo, 65535, v42
                w.push(vop2(0x01, 32, c_int(0), 32)); // v_cndmask_b32 v32, 0, v32, vcc_lo
            }
            Mode::ValidInvertedLe => {
                w.extend([vopc(0xC3, 255, 42), 65535]); // v_cmp_le_u32 vcc_lo, 65535, v42
                w.extend(vop3(0x101, 32, vgpr(32), c_int(0), 106)); // v_cndmask_b32 v32, v32, 0, vcc_lo
            }
            Mode::WrongPolarityLt => {
                w.extend([vopc(0xC1, 255, 42), 65535]); // v_cmp_lt_u32 vcc_lo, 65535, v42 (inverted!)
                w.push(vop2(0x01, 32, c_int(0), 32)); // zeroes on normal iterations!
            }
            Mode::SmallThreshold => {
                w.push(vopc(0xC4, c_int(16), 42)); // v_cmp_gt_u32 vcc_lo, 16, v42 (< 1024)
                w.push(vop2(0x01, 32, c_int(0), 32));
            }
            Mode::HighInitNearThreshold
            | Mode::DynamicInit
            | Mode::CallbackMutatedCounter
            | Mode::OpaqueOnlyStateZeroWithCbMutatedCounter
            | Mode::GuardedCounterInc => {
                w.extend([vopc(0xC4, 255, 42), 65535]);
                w.push(vop2(0x01, 32, c_int(0), 32));
            }
            Mode::NonZeroFallback => {
                w.extend([vopc(0xC4, 255, 42), 65535]);
                w.push(vop2(0x01, 32, c_int(3), 32)); // fallback 3 instead of 0!
            }
        }

        w.push(vopc(0xC5, c_int(3), 32)); // v_cmp_ne_u32 vcc_lo, 3, v32
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 32, vgpr(32)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 42, vgpr(42)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        if expect_lift {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            assert_dxil_valid(&dxil);
        } else if mode == Mode::OpaqueOnlyStateZeroWithCbMutatedCounter {
            // `opaque_sets_state_zero` must NOT accept the callback-mutated watchdog clamp;
            // even if the query lifts without `ACCEPT_FIRST_HIT`, `const_ray_flags` must not
            // set `ACCEPT_FIRST_HIT_AND_END_SEARCH` (or the query fails closed on `v42`).
            let plan = analyze_native(&prog);
            for q in &plan.query_list {
                assert_eq!(
                    q.const_ray_flags & ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH,
                    0,
                    "{label}: opaque_sets_state_zero must not accept callback-mutated watchdog"
                );
            }
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(!dxil.is_empty());
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(
                rq.why
                    .as_deref()
                    .is_some_and(|s| s.contains("post-merge commit flow uses conditional or modified move")),
                "{label}: unexpected skip reason {:?}",
                rq.why
            );
            assert!(!dxil.is_empty());
        }
    }
}

/// Phase 3 Patterns 2 & 3: callback-only user accumulators reading `cand_t`
/// (via `v_min_f32`, unguarded `v_cndmask_b32`, or inner-guarded `v_cndmask_b32`)
/// flow cleanly through `tri_merge_block` PHIs, while opaque-mutated accumulators,
/// raw `cur_tri` routing, and `tmax_phi` `v_min_f32` mutations fail closed.
#[test]
fn callback_only_user_accumulator_cand_t_flows_lift_and_reject_unsound() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        BlocksMinF32Acc,
        BlocksCndmaskCandTAcc,
        BlocksGuardedCndmaskCandTAcc,
        OpaqueArmMutatesAcc,
        RawCurTriThroughMergePhi,
        RawCurTriAddThroughMergePhi,
        RawInvDAddThroughMergePhi,
        TmaxMutatedViaMinF32,
    }

    for (mode, label, expect_lift) in [
        (Mode::BlocksMinF32Acc, "Blocks user accumulator v_min_f32(acc, cand_t)", true),
        (Mode::BlocksCndmaskCandTAcc, "Blocks user accumulator v_cndmask_b32(acc, cand_t, cond2)", true),
        (Mode::BlocksGuardedCndmaskCandTAcc, "Blocks inner-guarded user accumulator v_cndmask_b32(acc, cand_t)", true),
        (Mode::OpaqueArmMutatesAcc, "opaque arm also mutates accumulator", false),
        (Mode::RawCurTriThroughMergePhi, "raw cur_tri routed into user accumulator through tri_merge_block PHI", false),
        (Mode::RawCurTriAddThroughMergePhi, "v_add_nc_u32(cur_tri, 4) routed through tri_merge_block PHI", false),
        (Mode::RawInvDAddThroughMergePhi, "v_add_f32(acc, inv_d) routed through tri_merge_block PHI", false),
        (Mode::TmaxMutatedViaMinF32, "tmax_phi mutated via v_min_f32 inside callback", false),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.extend([vop1(0x01, 41, 255), 50.0f32.to_bits()]); // v41 = user accumulator
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Save pre-hit `tmax` & `cur_tri` for opaque-hit preservation.
        w.push(vop1(0x01, 40, vgpr(3))); // v40 = old tmax
        w.push(vop1(0x01, 43, vgpr(33))); // v43 = old hit_tri
        w.push(vopc(0xC2, c_int(1), 34)); // vcc_lo = (1 == v34) (opaque?)
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque commit tmax
        w.push(vop2(0x01, 33, vgpr(33), 36)); // opaque commit hit_tri
        if mode == Mode::OpaqueArmMutatesAcc {
            w.push(vop2(0x0F, 41, vgpr(41), 28)); // opaque path mutates v41!
        }

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

        // Separate user condition `s22 = (v0 == 7)` vs commit mask `vcc_lo = (v0 != 0)`.
        w.extend(vop3(0x0C2, 22, c_int(7), vgpr(0), c_int(0)));
        match mode {
            Mode::BlocksMinF32Acc | Mode::OpaqueArmMutatesAcc => {
                w.push(vop2(0x0F, 41, vgpr(41), 28)); // v_min_f32 v41, v41, v28 (cand_t)
            }
            Mode::BlocksCndmaskCandTAcc => {
                w.extend(vop3(0x101, 41, vgpr(41), vgpr(28), 22)); // v_cndmask_b32 v41, v41, v28, s22
            }
            Mode::BlocksGuardedCndmaskCandTAcc => {
                w.push(sop1(0x3C, 19, 22)); // s_and_saveexec_b32 s19, s22
                w.extend(vop3(0x101, 41, vgpr(41), vgpr(28), 22)); // guarded v_cndmask_b32
                w.push(sop1(0x03, 126, 19)); // s_mov_b32 exec_lo, s19
            }
            Mode::RawCurTriThroughMergePhi => {
                w.push(vop1(0x01, 41, vgpr(36))); // raw cur_tri into v41!
            }
            Mode::RawCurTriAddThroughMergePhi => {
                w.push(vop2(0x25, 41, c_int(4), 36)); // v_add_nc_u32 v41, 4, v36 (cur_tri)!
            }
            Mode::RawInvDAddThroughMergePhi => {
                w.push(vop2(0x03, 41, vgpr(41), 29)); // v_add_f32 v41, v41, v29 (inv_d)!
            }
            Mode::TmaxMutatedViaMinF32 => {
                w.push(vop2(0x0F, 3, vgpr(40), 28)); // v_min_f32 tmax, old_tmax, cand_t!
            }
        }
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // commit mask vcc_lo = (v0 != 0)
        if mode != Mode::TmaxMutatedViaMinF32 {
            w.push(vop2(0x01, 3, vgpr(40), 28)); // commit tmax
        }
        w.push(vop2(0x01, 33, vgpr(43), 36)); // commit hit_tri
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 41, vgpr(41)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.extend(buffer_store_dword(41, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        if expect_lift {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            assert_dxil_valid(&dxil);
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(rq.why.is_some(), "{label} must report a skip reason");
            assert!(!dxil.is_empty());
        }
    }
}

/// Phase 3 Pattern 3 (`val_has_explicit_read` & `read_old_dst_inactive`):
/// - A dead staging VGPR header PHI overwritten under guard `g` post-loop and read ONLY
///   under the exact same guard `g` before unconditional overwrite does not poison Pattern B,
///   whereas an explicit read outside guard `g` still fails closed.
/// - An inline same-guard scratch overwrite of a staged register before `v_cndmask_b32`
///   still preserves opaque lanes, whereas a wider/unguarded scratch overwrite fails closed.
#[test]
fn dead_staging_header_phi_same_guard_overwrite_and_inline_inactive_old_dst() {
    let _g = HwRt::on(true);

    // Part A: Dead staging VGPR `v45` overwritten & read under same guard `g` post-loop
    // vs unguarded read vs cross-lane read (`v_readfirstlane_b32`) under same guard `g`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PartAMode {
        SameGuardLaneLocal,
        ReadOutsideGuard,
        SameGuardCrossLaneRead,
    }
    for (mode, label) in [
        (PartAMode::SameGuardLaneLocal, "dead staging v45 read only under same guard g post-loop"),
        (PartAMode::ReadOutsideGuard, "live staging v45 explicitly read after EXEC restore post-loop"),
        (PartAMode::SameGuardCrossLaneRead, "cross-lane v_readfirstlane_b32 of v45 under same guard g post-loop"),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 45, c_int(0))); // pre-loop v45 init
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Unconditionally overwrite staging v45 inside loop body before callback.
        w.push(vop2(0x1B, 45, c_int(6), 13)); // v_and_b32 v45, 6, v13 (kills header PHI v45 in loop)
        w.push(vop1(0x01, 40, vgpr(3)));
        w.push(vop1(0x01, 43, vgpr(33)));
        w.push(vop1(0x01, 45, vgpr(36))); // opaque stages cur_tri into v45
        w.push(sop1(0x03, 18, 126));
        w.push(vopc(0xD5, c_int(1), 34));
        let br_merge = w.len();
        w.push(sopp(0x08, 0));

        // Callback commits via staging register `v45`.
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
        w.push(vop2(0x01, 45, vgpr(43), 36)); // v_cndmask_b32 v45, old_hit_tri, cur_tri, vcc_lo
        w.push(vop2(0x01, 3, vgpr(40), 28));
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18));
        w.push(vop1(0x01, 33, vgpr(45))); // tri_merge_block copies staging v45 -> hit_tri v33

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        // No explicit read of `v45` in the latch: `v45` is kept as a header PHI solely
        // via the post-loop guarded overwrite's implicit `old_dst` read (or explicit read).
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        // Post-loop: overwrite `v45` under guard `g`, read `v45` under same guard `g`.
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
        w.push(sop1(0x3C, 19, 106)); // s_and_saveexec_b32 s19, vcc_lo (guard g)
        w.push(vop1(0x01, 45, vgpr(0))); // full 32-bit guarded write to v45
        if mode == PartAMode::SameGuardCrossLaneRead {
            // Cross-lane read under guard `g` can observe inactive `!g` lanes' pre-overwrite v45!
            w.push(vop1(0x02, 23, vgpr(45))); // v_readfirstlane_b32 s23, v45
            w.push(vop1(0x01, 44, 23)); // v_mov_b32 v44, s23
        } else {
            w.push(vop2(0x25, 44, vgpr(45), 33)); // explicit lane-local read of v45 under exact same guard g
        }
        w.push(sop1(0x03, 126, 19)); // restore EXEC
        if mode == PartAMode::ReadOutsideGuard {
            // Explicit read of v45 on inactive-g lanes observes the loop's v45 value!
            w.extend(buffer_store_dword(45, 12));
        } else {
            w.push(vop1(0x01, 45, c_int(0))); // unconditional overwrite kills remaining inactive lanes
            w.extend(buffer_store_dword(44, 12));
        }
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);

        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        if mode == PartAMode::SameGuardLaneLocal {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            assert_dxil_valid(&dxil);
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(
                rq.why
                    .as_deref()
                    .is_some_and(|s| s.contains("callback commit cndmask has mismatched attribute kind or invalid old value")),
                "{label}: unexpected skip reason {:?}",
                rq.why
            );
            assert!(!dxil.is_empty());
        }
    }

    // Part B: Inline callback same-guard scratch overwrite before `v_cndmask_b32`
    // vs wider-guard clobber vs `v_writelane_b32` (ignores EXEC!).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PartBMode {
        SameGuardScratch,
        WiderPreCallbackClobber,
        InlineWritelaneClobber,
    }
    for (mode, label) in [
        (PartBMode::SameGuardScratch, "inline same-guard scratch write before commit cndmask preserves opaque"),
        (PartBMode::WiderPreCallbackClobber, "inline pre-callback wider scratch write clobbers opaque lanes"),
        (PartBMode::InlineWritelaneClobber, "inline v_writelane_b32 clobbers opaque lane ignoring EXEC"),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 40, vgpr(3))); // old tmax
        w.push(vop1(0x01, 43, vgpr(33))); // old hit_tri
        w.push(vopc(0xC2, c_int(1), 34));
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque tmax
        w.push(vop2(0x01, 33, vgpr(33), 36)); // opaque hit_tri
        if mode == PartBMode::WiderPreCallbackClobber {
            // Clobber v33 on opaque lanes BEFORE entering the non-opaque callback!
            w.push(vop1(0x01, 33, c_int(7)));
        }
        w.push(sop1(0x03, 18, 126));
        w.push(vopc(0xD5, c_int(1), 34)); // inline callback entry guard
        match mode {
            PartBMode::SameGuardScratch => {
                // Same-guard scratch write to v33 inside callback (inactive opaque lanes untouched!).
                w.push(vop1(0x01, 33, c_int(7)));
            }
            PartBMode::InlineWritelaneClobber => {
                // `v_writelane_b32` writes lane 0 ignoring EXEC, clobbering an opaque lane!
                w.extend(vop3(0x361, 33, 5, c_int(0), c_int(0)));
            }
            PartBMode::WiderPreCallbackClobber => {}
        }
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
        w.push(vop2(0x01, 33, vgpr(43), 36)); // v_cndmask_b32 v33, old_hit_tri, cur_tri, vcc_lo
        w.push(vop2(0x01, 3, vgpr(40), 28));
        w.push(sop1(0x03, 126, 18));

        push_bvh64_latch(&mut w, loop_hdr_word, br_miss);
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);

        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        if mode == PartBMode::SameGuardScratch {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            assert_dxil_valid(&dxil);
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(
                rq.why
                    .as_deref()
                    .is_some_and(|s| s.contains("guarded callback commit cndmask does not preserve opaque committed value")),
                "{label}: unexpected skip reason {:?}",
                rq.why
            );
            assert!(!dxil.is_empty());
        }
    }
}

/// Phase 3 Pattern 4 & `find_callback_accumulator_next` soundness:
/// - A `cur_tri` header PHI read inside the callback solely as a pre-bound candidate
///   attribute is NOT misclassified as an accumulator.
/// - A `merge_block` PHI modified on the non-callback (opaque) arm is never misclassified
///   as a callback-only accumulator.
#[test]
fn callback_prebound_cand_phi_and_non_dominating_accumulator_enforcement() {
    let _g = HwRt::on(true);

    // 1. Positive: `v36` (`cur_tri`) carried as a header PHI and read inside callback only
    //    as `cand_tris` lifts cleanly without hitting the non-dominating accumulator check.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 36, c_int(0))); // pre-loop init so v36 is a header PHI
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 40, vgpr(3)));
        w.push(vop1(0x01, 43, vgpr(33)));
        w.push(vopc(0xC2, c_int(1), 34));
        w.push(vop2(0x01, 3, vgpr(3), 28));
        w.push(vop2(0x01, 33, vgpr(33), 36));
        w.push(sop1(0x03, 18, 126));
        w.push(vopc(0xD5, c_int(1), 34));
        let br_merge = w.len();
        w.push(sopp(0x08, 0));

        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
        w.push(vop2(0x01, 33, vgpr(43), 36)); // reads pre-bound cand_tri v36
        w.push(vop2(0x01, 3, vgpr(40), 28));
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18));

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 36, vgpr(36))); // back-edge keeps v36 as a header PHI
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(rq.lifted, [1, 0], "pre-bound cur_tri PHI must lift, why={:?}", rq.why);
        assert_dxil_valid(&dxil);
    }

    // 2. Negative: genuine user accumulator read in callback and modified on BOTH opaque arm
    //    and callback arm of `tri_merge_block` PHI must NOT be misclassified as callback-only.
    {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 41, c_int(0))); // user counter v41
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 40, vgpr(3)));
        w.push(vop1(0x01, 43, vgpr(33)));
        w.push(vopc(0xC2, c_int(1), 34));
        w.push(vop2(0x01, 3, vgpr(3), 28));
        w.push(vop2(0x01, 33, vgpr(33), 36));
        w.push(vop2(0x25, 41, c_int(2), 41)); // opaque path modifies v41 (+2)!
        w.push(sop1(0x03, 18, 126));
        w.push(vopc(0xD5, c_int(1), 34));
        let br_merge = w.len();
        w.push(sopp(0x08, 0));

        w.push(vop2(0x25, 41, c_int(1), 41)); // callback path modifies v41 (+1)!
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
        w.push(vop2(0x01, 33, vgpr(43), 36));
        w.push(vop2(0x01, 3, vgpr(40), 28));
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18));

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 41, vgpr(41)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.extend(buffer_store_dword(41, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        assert_eq!(
            rq.lifted, [0, 0],
            "opaque-modified merge PHI must not lift as callback-only accumulator, why={:?}",
            rq.why
        );
        assert!(rq.why.is_some());
        assert!(!dxil.is_empty());
    }
}

/// Dynamic-opacity callback entry via `s_xor_b32(v_cmp_eq_u32(1, v_opaque), -1)` +
/// `s_and_saveexec_b32` lifts cleanly with the pre-callback opacity compare atom bound
/// to `PreboundLane::Const(false)` (never constant-folding the callback commit to `false`),
/// while inverting an unrelated compare or reading an unprovable pre-callback lane bit fails closed.
#[test]
fn s_and_saveexec_inverted_opacity_callback_entry_lifts_and_rejects_unrelated() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        RealOpacity,
        UnrelatedEntryCmp,
        UnprovablePreCallbackLaneBit,
    }

    for (mode, label) in [
        (
            Mode::RealOpacity,
            "s_and_saveexec_b32 on !(1 == v_and_or_b32(tri_dw12, 1, flags))",
        ),
        (
            Mode::UnrelatedEntryCmp,
            "s_and_saveexec_b32 on unrelated !(1 == v0)",
        ),
        (
            Mode::UnprovablePreCallbackLaneBit,
            "unprovable pre-callback v_cmp_eq_u32(7, v0) mask read inside callback",
        ),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 41, c_int(0))); // callback-only accumulator v41
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        // Compute `v34 = v_and_or_b32(v24, 1, 0)` (tri opacity from `tri_dw12_vals`).
        w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
        if mode == Mode::UnprovablePreCallbackLaneBit {
            // Unprovable pre-callback compare `s23 = (7 == v0)` read inside callback!
            w.extend(vop3(0x0C2, 23, c_int(7), vgpr(0), c_int(0)));
        }
        if mode == Mode::UnrelatedEntryCmp {
            w.push(vopc(0xC2, c_int(1), 0)); // unrelated v_cmp_eq_u32 vcc_lo, 1, v0
        } else {
            w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc_lo, 1, v34
        }
        w.push(vop1(0x01, 40, vgpr(3)));
        w.push(vop1(0x01, 43, vgpr(33)));
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque commit tmax
        w.push(vop2(0x01, 33, vgpr(33), 36)); // opaque commit hit_tri
        w.push(sop2(0x12, 22, 106, 193)); // s_xor_b32 s22, vcc_lo, -1 (!is_opaque)
        w.push(sop1(0x3C, 18, 22)); // s_and_saveexec_b32 s18, s22
        let br_merge = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> tri_merge_block

        // Non-opaque callback commits on `v0 != 0`.
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
        w.push(vop2(0x01, 3, vgpr(40), 28));
        w.push(vop2(0x01, 33, vgpr(43), 36));
        if mode == Mode::UnprovablePreCallbackLaneBit {
            w.extend(vop3(0x101, 41, vgpr(41), vgpr(28), 23)); // reads unprovable pre-cb mask s23!
        } else {
            w.push(vop2(0x25, 41, c_int(1), 41)); // callback-only accumulator so no-cb path would bail
        }
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 41, vgpr(41)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.extend(buffer_store_dword(41, 12));
        w.push(0xBF81_0000);
        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        if mode == Mode::RealOpacity {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            // Verify the pre-callback `v_cmp_eq_u32(1, v34)` atom is bound to `Const(false)`
            // so callback masks & commit decisions are NOT constant-folded to `false`.
            let p = ir::build(&prog.code, prog.wave64, prog.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let op_cmp_val = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|inst| {
                    inst.name() == "v_cmp_eq_u32"
                        && inst.read(crate::ir::Reg::V(34)).is_some()
                })
                .and_then(|inst| inst.write(crate::ir::Reg::S(crate::ir::VCC)))
                .expect("pre-callback v_cmp_eq_u32(1, v34) write");
            let plan = analyze_native(&prog);
            let cb = plan.query_list[0].callback.as_ref().expect("callback");
            assert!(
                cb.prebound_lanes
                    .contains(&(op_cmp_val, PreboundLane::Const(false))),
                "opacity compare atom {op_cmp_val:?} must be prebound to Const(false), got {:?}",
                cb.prebound_lanes
            );
            let CommitDecision::Mask { mask_val, invert } = cb.commit_decision else {
                panic!("expected Mask commit decision, got {:?}", cb.commit_decision);
            };
            assert!(!invert);
            // Evaluate `st.masks[&mask_val]` with `cb.prebound_lanes` and `cb.prebound_mask_phis`
            // substituted (exactly as `emit_rq` lowers `commit_cond`), proving the commit mask
            // is NOT constant-folded to `false` when the runtime commit compare is `true`!
            let mask_bool = st.masks[&mask_val];
            let eval_commit = |runtime_cmp: bool| -> bool {
                let mut cur = mask_bool;
                while let Some((atom, lo, hi)) = st.bools.node(cur) {
                    let bit = match atom {
                        crate::structure::Atom::Lane(lv) => cb
                            .prebound_lanes
                            .iter()
                            .find(|&&(v, _)| v == lv)
                            .map(|&(_, kind)| match kind {
                                PreboundLane::Const(b) => b,
                                PreboundLane::CandFrontFace => true,
                            })
                            .unwrap_or(runtime_cmp),
                        crate::structure::Atom::Phi(id) => {
                            assert!(cb.prebound_mask_phis.contains(&id));
                            true
                        }
                        _ => true,
                    };
                    cur = if bit { hi } else { lo };
                }
                cur == crate::structure::Bool::TRUE
            };
            assert!(
                eval_commit(true),
                "commit mask must evaluate to true when runtime commit compare is true (not constant-folded to false)"
            );
            assert!(
                !eval_commit(false),
                "commit mask must evaluate to false when runtime commit compare is false"
            );
            assert_dxil_valid(&dxil);
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(rq.why.is_some());
            if mode == Mode::UnprovablePreCallbackLaneBit {
                assert!(
                    rq.why
                        .as_deref()
                        .is_some_and(|s| s.contains("cannot prove pre-callback lane bit")),
                    "{label}: unexpected skip reason {:?}",
                    rq.why
                );
            }
            assert!(!dxil.is_empty());
        }
    }
}

/// Gate 2 Finding 2 & 3 soundness:
/// - `CallbackKind::Inline` and Case 1b `CallbackKind::Blocks` (`without_execz_skips`)
///   user accumulators must preserve `hp` on opaque/inactive lanes via `read_old_dst_inactive`,
///   must not drop updates on a post-merge branch discard, and must not compute on synthetic
///   `cur_tri` sentinels.
#[test]
fn callback_accumulator_inline_case1b_opaque_mutation_and_post_merge_discard() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        InlineValidAcc,
        InlineOpaqueMutatesAcc,
        InlinePostMergeDiscardAcc,
        InlineRawCurTriAddAcc,
        Case1bValidAcc,
        Case1bOpaqueMutatesAccNext,
        Case1bOpaqueMutatesCandTAcc,
    }

    let lower_case1b = |w: &[u32]| -> (Vec<u8>, super::RayQueries) {
        let n_prog = NativeProgram { vgprs: 48, ..native(w) };
        let mut p = ir::build(&n_prog.code, n_prog.wave64, n_prog.vgprs).expect("ir");
        let search_b = p
            .blocks
            .iter()
            .position(|b| {
                b.insts.len() >= 2
                    && b.insts[b.insts.len() - 2].name() == "v_cmpx_ne_u32"
                    && b.insts[b.insts.len() - 1].name() == "s_cbranch_execz"
            })
            .expect("search_blk with v_cmpx_ne_u32 + s_cbranch_execz");
        let crate::ir::Exit::Branch {
            taken: merge_b,
            not_taken: cb_entry_b,
        } = p.blocks[search_b].exit
        else {
            panic!("expected Branch exit in search_blk");
        };
        p.blocks[search_b].insts.pop();
        p.blocks[search_b].exit = crate::ir::Exit::Jump(cb_entry_b);
        if let Some(pos) = p.blocks[merge_b].preds.iter().position(|&pr| pr == search_b) {
            p.blocks[merge_b].preds.remove(pos);
            for phi in &mut p.blocks[merge_b].phis {
                phi.args.remove(pos);
            }
        }
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n_prog.layout, n_prog.stage, Some(&st)).expect("resources");
        let io = io::raise(&p, &n_prog).expect("io");
        let l = lower::lower(&lower::Parts {
            native: &n_prog,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        (l.dxil, l.ray_queries)
    };

    for (mode, label, expect_lift) in [
        (Mode::InlineValidAcc, "Inline valid callback-only accumulator", true),
        (Mode::InlineOpaqueMutatesAcc, "Inline opaque-mutated accumulator old_dst", false),
        (Mode::InlinePostMergeDiscardAcc, "Inline post-merge branch discards accumulator back to hp", false),
        (Mode::InlineRawCurTriAddAcc, "Inline accumulator adds cur_tri + 4 sentinel", false),
        (Mode::Case1bValidAcc, "Case 1b Blocks valid callback-only accumulator", true),
        (Mode::Case1bOpaqueMutatesAccNext, "Case 1b Blocks opaque-mutated accumulator (find_callback_accumulator_next)", false),
        (Mode::Case1bOpaqueMutatesCandTAcc, "Case 1b Blocks opaque-mutated cand_t accumulator (is_callback_only_user_accumulator)", false),
    ] {
        let is_case1b = matches!(
            mode,
            Mode::Case1bValidAcc
                | Mode::Case1bOpaqueMutatesAccNext
                | Mode::Case1bOpaqueMutatesCandTAcc
        );
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 41, c_int(0))); // user accumulator v41
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        w.push(vop1(0x01, 40, vgpr(3))); // old tmax
        w.push(vop1(0x01, 43, vgpr(33))); // old hit_tri
        w.push(vop1(0x01, 44, vgpr(41))); // saved v41_hdr before opaque mutation
        w.push(vopc(0xC2, c_int(1), 34)); // opaque?
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque commit tmax
        w.push(vop2(0x01, 33, vgpr(33), 36)); // opaque commit hit_tri
        match mode {
            Mode::InlineOpaqueMutatesAcc | Mode::Case1bOpaqueMutatesAccNext => {
                // Opaque hit mutates `v41` (+2) before callback entry!
                w.push(vop2(0x25, 41, c_int(2), 41));
            }
            Mode::Case1bOpaqueMutatesCandTAcc => {
                // Opaque hit mutates `v41 = v_min_f32(v41, v28)` before callback entry!
                w.push(vop2(0x0F, 41, vgpr(41), 28));
            }
            _ => {}
        }

        w.push(sop1(0x03, 18, 126)); // s18 = exec_lo
        w.push(vopc(0xD5, c_int(1), 34)); // v_cmpx_ne_u32 exec_lo, 1, v34
        let br_merge = if is_case1b {
            let idx = w.len();
            w.push(sopp(0x08, 0)); // stripped by `lower_case1b`
            Some(idx)
        } else {
            None
        };

        // Inside callback:
        match mode {
            Mode::InlineValidAcc | Mode::InlinePostMergeDiscardAcc | Mode::Case1bValidAcc => {
                w.push(vop2(0x25, 41, c_int(1), 41)); // v41 = v41 + 1
            }
            Mode::InlineOpaqueMutatesAcc | Mode::Case1bOpaqueMutatesAccNext => {
                // Reads saved `v44` (`hp`) instead of opaque-mutated `v41`, leaving opaque
                // `+2` in `old_dst`!
                w.push(vop2(0x25, 41, c_int(1), 44));
            }
            Mode::Case1bOpaqueMutatesCandTAcc => {
                w.push(vop2(0x0F, 41, vgpr(44), 28)); // v_min_f32 v41, v44, cand_t
            }
            Mode::InlineRawCurTriAddAcc => {
                w.push(vop2(0x25, 41, c_int(4), 36)); // v41 = cur_tri + 4 (sentinel!)
            }
        }
        if is_case1b {
            // Case 1b (`without_execz_skips`) commits via Pattern C moves under `ce`.
            w.push(vop1(0x01, 3, vgpr(28)));
            w.push(vop1(0x01, 33, vgpr(36)));
        } else {
            w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0))); // commit mask (v0 != 0)
            w.push(vop2(0x01, 3, vgpr(40), 28));
            w.push(vop2(0x01, 33, vgpr(43), 36));
        }

        if let Some(bm) = br_merge {
            let merge_word = w.len();
            patch_branch_rel(&mut w, bm, 0x08, merge_word);
        }
        w.push(sop1(0x03, 126, 18)); // s_mov_b32 exec_lo, s18

        if mode == Mode::InlinePostMergeDiscardAcc {
            // Post-merge branch discards callback's `v41` back to `v44` (`hp`) on one arm!
            w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
            let br_keep = w.len();
            w.push(sopp(0x06, 0)); // s_cbranch_vccz -> keep
            w.push(vop1(0x01, 41, vgpr(44))); // discard update back to hp!
            let join_word = w.len();
            patch_branch_rel(&mut w, br_keep, 0x06, join_word);
        }

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 41, vgpr(41)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.extend(buffer_store_dword(41, 12));
        w.push(0xBF81_0000);

        let (dxil, rq) = if is_case1b {
            lower_case1b(&w)
        } else {
            let prog = NativeProgram { vgprs: 48, ..native(&w) };
            lowered_native(&prog)
        };
        if expect_lift {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            assert_dxil_valid(&dxil);
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(
                rq.why.as_deref().is_some_and(|s| {
                    s.contains("unrecognized live-out value")
                        || s.contains("unrecognized candidate flow")
                        || s.contains("does not dominate callback exit")
                }),
                "{label}: unexpected skip reason {:?}",
                rq.why
            );
            assert!(!dxil.is_empty());
        }
    }
}

/// Gate 2 Finding 5 soundness:
/// A non-live-out header PHI read inside a non-opaque callback must NEVER be silently
/// frozen at its pre-loop entry value unless it is proven loop-invariant (`is_invariant_header_phi`)
/// or tracked as a valid callback-only `Accumulator`.
#[test]
fn non_invariant_header_phi_read_in_callback_fails_closed() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        InvariantHeaderPhiReadInCb,
        TwoPhiCallbackShiftRegister,
        OutsideMutatedHeaderPhiReadInCb,
    }

    for (mode, label, expect_lift) in [
        (
            Mode::InvariantHeaderPhiReadInCb,
            "loop-invariant non-live-out header PHI read inside callback",
            true,
        ),
        (
            Mode::TwoPhiCallbackShiftRegister,
            "2-PHI callback shift-register (v41_next=v42_hdr, v42_next=v41_hdr+1, neither live-out)",
            false,
        ),
        (
            Mode::OutsideMutatedHeaderPhiReadInCb,
            "header PHI mutated outside callback and read inside callback to gate commit",
            false,
        ),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 41, vgpr(0))); // pre-loop init v41 = v0
        w.push(vop1(0x01, 42, c_int(1))); // pre-loop init v42 = 1
        w.push(s_mov_b32(20, 128));
        let (loop_hdr_word, br_miss) = push_bvh64_loop_to_tri_hit(&mut w);

        if mode == Mode::TwoPhiCallbackShiftRegister {
            // Capture `v42_hdr` before callback so `v41_next = v42_hdr` (stops at `pb == header`
            // in `value_touches_cb_sites`) while callback computes `v42_next = v41_hdr + 1`!
            w.push(vop1(0x01, 44, vgpr(42)));
        }

        w.push(vop1(0x01, 40, vgpr(3)));
        w.push(vop1(0x01, 43, vgpr(33)));
        w.push(vopc(0xC2, c_int(1), 34));
        w.push(vop2(0x01, 3, vgpr(3), 28));
        w.push(vop2(0x01, 33, vgpr(33), 36));
        w.push(sop1(0x03, 18, 126));
        w.push(vopc(0xD5, c_int(1), 34));
        let br_merge = w.len();
        w.push(sopp(0x08, 0));

        // Inside callback: read `v41_hdr` directly to gate commit!
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(41), c_int(0))); // commit iff v41_hdr != 0
        w.push(vop2(0x01, 3, vgpr(40), 28));
        w.push(vop2(0x01, 33, vgpr(43), 36));
        if mode == Mode::TwoPhiCallbackShiftRegister {
            // 2-PHI shift register where ONLY `v41_hdr` is read inside the callback:
            // callback computes `v42_next = v41_hdr + 1`, while latch shifts `v41_next = v42_hdr`!
            w.push(vop2(0x25, 42, c_int(1), 41));
        }
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x03, 126, 18));

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x03, 126, 17));
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        if mode == Mode::TwoPhiCallbackShiftRegister {
            w.push(vop1(0x01, 41, vgpr(44))); // latch shifts v41_next = v42_hdr!
            w.push(vop1(0x01, 42, vgpr(42)));
        } else if mode == Mode::OutsideMutatedHeaderPhiReadInCb {
            // Traversal counter mutated outside callback (in latch) and read inside callback!
            w.push(vop2(0x25, 41, c_int(1), 41));
        } else {
            w.push(vop1(0x01, 41, vgpr(41)));
        }
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        // Neither `v41` nor `v42` is live-out (only `v3` and `v33` stored).
        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.push(0xBF81_0000);

        let prog = NativeProgram { vgprs: 48, ..native(&w) };
        let (dxil, rq) = lowered_native(&prog);
        if expect_lift {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            assert_dxil_valid(&dxil);
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(
                rq.why.as_deref().is_some_and(|s| {
                    s.contains("non-invariant header PHI")
                        || s.contains("does not dominate callback exit")
                }),
                "{label}: unexpected skip reason {:?}",
                rq.why
            );
            assert!(!dxil.is_empty());
        }
    }
}

/// Gate 2 Finding 7 soundness:
/// Wave64 `s_and_saveexec_b64` / `s_xor_b64` inverted-opacity callback entry requires
/// matching Wave64 `_b64` opcodes, inline `-1` (`Const(193)`, not 32-bit literal `0xFFFFFFFF`),
/// and matching high-dword mask producers (`s_mov_b32 s23, 0` high-dword clobber fails closed).
#[test]
fn wave64_inverted_opacity_callback_entry_mask_matching() {
    let _g = HwRt::on(true);

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Mode {
        ValidWave64,
        HighDwordClobbered,
        Literal32BitMaskInXor64,
    }

    for (mode, label, expect_lift) in [
        (Mode::ValidWave64, "Wave64 valid s_xor_b64(v_cmp_eq_u32(1, v_opaque), -1) + s_and_saveexec_b64", true),
        (Mode::HighDwordClobbered, "Wave64 high-dword s23 clobbered before s_and_saveexec_b64", false),
        (Mode::Literal32BitMaskInXor64, "Wave64 32-bit literal 0xFFFFFFFF in s_xor_b64 (only low 32 lanes inverted)", false),
    ] {
        let mut w = Vec::new();
        push_bvh64_preheader(&mut w);
        w.push(vop1(0x01, 41, c_int(0))); // callback-only accumulator v41
        w.push(s_mov_b32(20, 128));

        // Wave64 loop header / body using 64-bit `s_and_saveexec_b64` (`s[30:31]`) and `s_mov_b64`:
        let loop_hdr_word = w.len();
        w.extend(vop3(0x2FF, 16, c_int(5), vgpr(14), c_int(0)));
        w.extend(vop3b_vcc(0x30F, 1, vgpr(16), vgpr(13)));
        w.push(vop1(0x01, 2, vgpr(17)));
        w.extend([
            0xF19C_9F07,
            0x0000_1301 | (24 >> 2) << 16,
            0x0504_0302,
            0x0908_0706,
            0x000C_0B0A,
        ]);
        w.extend(global_load_dwordx4(24, 1, 48));
        w.push(vop2(0x16, 28, c_int(3), 13));
        w.extend(vop3(0x0C2, 106, c_int(6), vgpr(13), c_int(0)));
        w.push(vop2(0x01, 29, vgpr(28), 13));
        w.push(vop2(0x01, 30, vgpr(13), 28));
        w.push(vop1(0x01, 36, vgpr(30)));
        w.push(vop1(0x01, 37, vgpr(29)));
        w.push(vop2(0x16, 28, c_int(24), 24));
        w.extend([vop2(0x1B, 28, 255, 28), 0xFF]);
        w.push(vop2(0x09, 29, c_int(1), 25));
        w.push(vop2(0x1B, 30, c_int(3), 29));
        w.push(vop2(0x1C, 30, c_int(0), 30));
        w.push(vop2(0x1A, 30, c_int(2), 30));
        w.extend(vop3(0x14A, 31, c_int(60), vgpr(30), vgpr(31)));
        w.extend(vop3(0x149, 28, vgpr(31), c_int(2), c_int(2)));
        w.push(vop1(0x2A, 29, vgpr(20))); // inv_d
        w.push(vop2(0x08, 28, vgpr(29), 19)); // v_t
        w.extend(vop3(0x004, 106, c_int(0), vgpr(28), c_int(0))); // 0 > v_t
        w.extend(vop3(0x004, 106, vgpr(3), vgpr(28), c_int(0))); // tmax > v_t
        w.push(sop1(0x24, 30, 106)); // s_and_saveexec_b64 s[30:31], vcc
        let br_miss = w.len();
        w.push(sopp(0x08, 0)); // s_cbranch_execz -> B_tri_miss

        // Compute `v34 = v_and_or_b32(v24, 1, 0)` (tri opacity from `tri_dw12_vals`).
        w.extend(vop3(0x371, 34, vgpr(24), c_int(1), c_int(0)));
        w.push(vopc(0xC2, c_int(1), 34)); // v_cmp_eq_u32 vcc, 1, v34
        w.push(vop1(0x01, 40, vgpr(3)));
        w.push(vop1(0x01, 43, vgpr(33)));
        w.push(vop2(0x01, 3, vgpr(3), 28)); // opaque commit tmax
        w.push(vop2(0x01, 33, vgpr(33), 36)); // opaque commit hit_tri
        if mode == Mode::Literal32BitMaskInXor64 {
            w.extend([sop2(0x13, 22, 106, 255), u32::MAX]); // s_xor_b64 s[22:23], vcc, 0xFFFFFFFF (wrong!)
        } else {
            w.push(sop2(0x13, 22, 106, 193)); // s_xor_b64 s[22:23], vcc, -1
        }
        if mode == Mode::HighDwordClobbered {
            w.push(s_mov_b32(23, 128)); // clobbers high dword s23 = 0!
        }
        w.push(sop1(0x24, 18, 22)); // s_and_saveexec_b64 s[18:19], s[22:23]
        let br_merge = w.len();
        w.push(sopp(0x08, 0));

        // Non-opaque callback commits on `v0 != 0`.
        w.extend(vop3(0x0C5, 106, c_int(0), vgpr(0), c_int(0)));
        w.push(vop2(0x01, 3, vgpr(40), 28));
        w.push(vop2(0x01, 33, vgpr(43), 36));
        w.push(vop2(0x25, 41, c_int(1), 41));
        let merge_word = w.len();
        patch_branch_rel(&mut w, br_merge, 0x08, merge_word);
        w.push(sop1(0x04, 126, 18)); // s_mov_b64 exec, s[18:19]

        let miss_word = w.len();
        patch_branch_rel(&mut w, br_miss, 0x08, miss_word);
        w.push(sop1(0x04, 126, 30)); // s_mov_b64 exec, s[30:31]
        w.push(vop1(0x01, 14, vgpr(14)));
        w.push(vop1(0x01, 15, vgpr(15)));
        w.push(vop1(0x01, 13, vgpr(13)));
        w.push(vop1(0x01, 3, vgpr(3)));
        w.push(vop1(0x01, 33, vgpr(33)));
        w.push(vop1(0x01, 41, vgpr(41)));
        w.push(sop2(0x00, 20, 20, 128 + 1));
        w.push(sopc(0x0A, 20, 128 + 2));
        emit_branch_rel(&mut w, 0x05, loop_hdr_word);

        w.extend(buffer_store_dword(3, 12));
        w.extend(buffer_store_dword(33, 12));
        w.extend(buffer_store_dword(41, 12));
        w.push(0xBF81_0000);

        let prog = NativeProgram {
            wave64: true,
            vgprs: 48,
            ..native(&w)
        };
        let (dxil, rq) = lowered_native(&prog);
        if expect_lift {
            assert_eq!(rq.lifted, [1, 0], "{label} must lift, why={:?}", rq.why);
            let p = ir::build(&prog.code, prog.wave64, prog.vgprs).expect("ir::build");
            let op_cmp_val = p
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|inst| {
                    inst.name() == "v_cmp_eq_u32"
                        && inst.read(crate::ir::Reg::V(34)).is_some()
                })
                .and_then(|inst| inst.write(crate::ir::Reg::S(crate::ir::VCC)))
                .expect("pre-callback v_cmp_eq_u32(1, v34) write");
            let plan = analyze_native(&prog);
            let cb = plan.query_list[0].callback.as_ref().expect("callback");
            assert!(
                cb.prebound_lanes
                    .contains(&(op_cmp_val, PreboundLane::Const(false))),
                "Wave64 opacity compare atom {op_cmp_val:?} must be prebound to Const(false), got {:?}",
                cb.prebound_lanes
            );
            assert_dxil_valid(&dxil);
        } else {
            assert_eq!(rq.lifted, [0, 0], "{label} must bail, why={:?}", rq.why);
            assert!(rq.why.is_some());
            assert!(!dxil.is_empty());
        }
    }
}
