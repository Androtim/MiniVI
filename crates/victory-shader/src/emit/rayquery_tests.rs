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
use super::rayquery::rq_op;
use super::shader::{SLOT_TLAS_BASE, Shader};
use super::{HostShader, TEST_HW_RT, lower, validator};
use crate::native::HwStage;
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
    w.push(vop2(0x16, 29, c_int(24), 24)); // instance mask test on dw0 >> 24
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
