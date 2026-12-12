//! Tests of the AMD Radeon workarounds and shader translation switches:
//! - RDNA float fast paths (`LARP_RDNA_FLOAT`), ported from `wizard369op/wizardslop` (`6218545`, GPL-3.0-or-later).
//! - Loop-limit pixel exit (`LARP_LOOP_LIMIT_KEEP`) and early-depth switch (`LARP_EARLY_DEPTH`), from `6218545`.
//! - AMD vendor / RDNA generation gating (NVIDIA baseline untouched) for BVH fences (`LARP_BVH_FENCES`),
//!   pixel-only uniform heap-index wave reads (`LARP_HEAP_FIRST_LANE`, RDNA 2 default `pixel`),
//!   non-uniform hash allowlist (`LARP_HEAP_NONUNIFORM`, `wizard369op/wizardslop`), and
//!   quad-live default (`LARP_QUAD_LIVE`, `iceboerg00/larp-amd` `0f0ccbb`).
//! - Loop exit folding (`LARP_LOOP_EXIT`) and empty edge block elimination (`LARP_JOIN_EDGES`),
//!   ported from `gamingwithhomie/larp` PR #247 (GPL-3.0-or-later) and gated on AMD Windows hosts.
//!
//! CPU only: shaders are assembled from console machine words or bitcode builders, translated, and
//! their DXIL compared without creating a D3D12 device. Where `dxil.dll` and `dxc.exe` are found,
//! emitted DXIL is validated and disassembled as LLVM text.

use super::by_hash;
use super::container::{self, SigElement};
use super::{HostShader, lower, rdna};
use crate::dxbc::{Container, FourCC};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, PsInput, ResourceType, RootParam, RootType, StageIo, Usage,
    UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const PERSP_CENTER: u32 = 1 << 1;
const S_ENDPGM: u32 = 0xBF81_0000;
/// Operand codes of constants: 0.0, 1.0, -1.0.
const ZERO: u32 = 128;
const ONE: u32 = 242;
const MINUS_ONE: u32 = 243;

/// A container of `parts` (header digest left zero: nothing reads it).
fn dxbc(parts: &[(FourCC, &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0; 16]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in parts {
        out.extend_from_slice(&fourcc.0);
        out.extend_from_slice(&(d.len() as u32).to_le_bytes());
        out.extend_from_slice(d);
    }
    out
}

fn element(name: &str, kind: u8, row: Option<u32>, cols: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp: 0,
        row,
        col: 0,
        cols,
        usage: 0,
        half: false,
    }
}

/// Translates a pixel program with `input_addr`, one float4 `TEXCOORD0` attribute, `outputs`, and `db`.
fn pixel_with(words: &[u32], input_addr: u32, outputs: &[SigElement], db: u32) -> Result<HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0b1111,
                attr: 0,
                flat: false,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr,
            db_shader_control: db,
            cb_shader_mask: 0xf,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let isg1 = container::signature(&[element("TEXCOORD", 0, Some(0), 4)], true);
    let osg1 = container::signature(outputs, false);
    let bytes = dxbc(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let res = resource::track(&p, &native.layout, native.stage, None)?;
    let io = io::raise(&p, &native)?;
    let st = structure::structure(&p)?;
    super::emit(&c, &native, &p, &st, &io, &res)
}

fn target() -> SigElement {
    let mut target = element("SV_Target", 16, Some(0), 4);
    target.usage = 15;
    target
}

fn pixel(words: &[u32]) -> Result<HostShader, ShaderError> {
    pixel_with(words, PERSP_CENTER, &[target()], 0)
}

/// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
fn exp_mrt0(r: u32) -> [u32; 2] {
    [0xF800_180F, r * 0x0101_0101]
}

fn float_program(body: &[u32]) -> Vec<u32> {
    let mut words = vec![
        0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
        0xC810_0100, // v_interp_p1_f32 v4, v0, attr0.y
        0xC811_0101, // v_interp_p2_f32 v4, v1, attr0.y
    ];
    words.extend_from_slice(body);
    words.extend(exp_mrt0(2));
    words.push(S_ENDPGM);
    words
}

fn vop2(op: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | 2 << 17 | src1 << 9 | src0
}

fn vop1(op: u32) -> u32 {
    0x7E00_0000 | 2 << 17 | op << 9 | (256 + 2)
}

fn vop3(op: u32, a: u32, b: u32, c: u32) -> [u32; 2] {
    [0x35 << 26 | op << 16 | 2, a | b << 9 | c << 18]
}

const V2: u32 = 256 + 2;
const V4: u32 = 256 + 4;
const V_MUL_LEGACY: u32 = 0x07;
const V_MUL: u32 = 0x08;
const V_MIN: u32 = 0x0F;
const V_MAX: u32 = 0x10;
const V_FRACT: u32 = 0x20;
const V_MED3: u32 = 0x157;

fn with_rdna(bits: Option<u32>, body: &[u32]) -> Vec<u8> {
    lower::TEST_RDNA.set(bits);
    let shader = pixel(&float_program(body));
    lower::TEST_RDNA.set(None);
    shader.expect("the program translates").dxil
}

fn validate(dxil: &[u8]) {
    if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil.to_vec()).expect("the DXIL validates");
    }
}

fn find_dxc() -> Option<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("DXC") {
        let path = std::path::PathBuf::from(p);
        if path.exists() {
            return Some(path);
        }
    }
    let candidate = super::validator::Validator::default_path()?.with_file_name("dxc.exe");
    candidate.exists().then_some(candidate)
}

fn dump_dxil(container: &[u8]) -> Option<String> {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dxc = find_dxc()?;
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = std::env::temp_dir().join(format!("larp-amd-tests-{}-{n}.dxil", std::process::id()));
    std::fs::write(&file, container).ok()?;
    let out = std::process::Command::new(dxc).arg("-dumpbin").arg(&file).output().ok()?;
    let _ = std::fs::remove_file(&file);
    assert!(out.status.success(), "dxc -dumpbin failed: {}", String::from_utf8_lossy(&out.stderr));
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[track_caller]
fn same(a: &[u8], b: &[u8], what: &str) {
    assert!(a == b, "{what}: the translations differ ({} and {} bytes)", a.len(), b.len());
}

#[track_caller]
fn differ(a: &[u8], b: &[u8], what: &str) {
    assert!(a != b, "{what}: the translations are the same ({} bytes)", a.len());
}

fn count(text: &str, what: &str) -> usize {
    text.matches(what).count()
}

struct ResetGating;

impl Drop for ResetGating {
    fn drop(&mut self) {
        lower::TEST_AMD.set(None);
        lower::TEST_RDNA.set(None);
        lower::TEST_RDNA2.set(None);
        lower::TEST_WAVE_MAX.set(None);
        lower::TEST_BVH_FENCES.set(None);
        lower::TEST_COHERENT_VIEWS.set(None);
        lower::TEST_HEAP_FIRST_LANE.set(None);
        lower::TEST_HEAP_NONUNIFORM.set(None);
        lower::TEST_QUAD_LIVE.set(None);
        super::LOOP_KEEP_HERE.set(None);
        super::EARLY_DEPTH_HERE.set(None);
        super::LOOP_EXIT_HERE.set(None);
        super::JOIN_EDGES_HERE.set(None);
    }
}

#[test]
fn rdna_forms_are_written_for_an_rdna_host_alone() {
    let bodies: [(&str, Vec<u32>, u32); 7] = [
        ("max", vec![vop2(V_MAX, V2, 4)], rdna::MAX_MIN),
        ("min", vec![vop2(V_MIN, V2, 4)], rdna::MAX_MIN),
        ("med3 0 1", vop3(V_MED3, V2, ZERO, ONE).to_vec(), rdna::MED3),
        ("med3 1 0", vop3(V_MED3, ONE, V2, ZERO).to_vec(), rdna::MED3),
        ("med3 1 -1", vop3(V_MED3, ONE, MINUS_ONE, V2).to_vec(), rdna::MED3),
        ("fract", vec![vop1(V_FRACT)], rdna::FRACT),
        ("mul_legacy", vec![vop2(V_MUL_LEGACY, V2, 4)], rdna::LEGACY),
    ];
    for (name, body, bit) in bodies {
        let other = with_rdna(None, &body);
        let off = with_rdna(Some(0), &body);
        let on = with_rdna(Some(rdna::ALL), &body);
        if bit & (rdna::LEGACY | rdna::MED3) != 0 {
            same(&other, &on, &format!("{name}: portable IEEE-754/DXIL opt active on non-RDNA host"));
        } else {
            same(&other, &off, &format!("{name}: RDNA-only bit off on non-RDNA host"));
        }
        differ(&on, &off, &format!("{name}: on and off"));
        if bit != rdna::LEGACY {
            assert!(on.len() < off.len(), "{name}: RDNA form not shorter ({} vs {})", on.len(), off.len());
        }
        same(&with_rdna(Some(bit), &body), &on, &format!("{name}: own bit alone"));
        same(&with_rdna(Some(rdna::ALL & !bit), &body), &off, &format!("{name}: every other bit"));
        validate(&on);
        validate(&off);
    }
}

#[test]
fn rdna_forms_are_the_hosts_single_operations() {
    let text = |bits: u32, body: &[u32]| dump_dxil(&with_rdna(Some(bits), body));
    let Some(max_off) = text(0, &[vop2(V_MAX, V2, 4)]) else {
        eprintln!("no dxc.exe; skipping DXIL text inspection");
        return;
    };
    let all = rdna::ALL;
    let max_on = text(all, &[vop2(V_MAX, V2, 4)]).unwrap();
    assert_eq!(count(&max_off, " select "), 1, "spelled out: zeros select\n{max_off}");
    assert_eq!(count(&max_on, " select "), 0, "{max_on}");
    assert_eq!(count(&max_on, "@dx.op.binary.f32(i32 35"), 1, "{max_on}");
    let fract_on = text(all, &[vop1(V_FRACT)]).unwrap();
    assert_eq!(count(&fract_on, "@dx.op.unary.f32(i32 22"), 1, "{fract_on}");
    assert_eq!(count(&fract_on, " select ") + count(&fract_on, " fcmp "), 0, "{fract_on}");
    let med3_on = text(all, &vop3(V_MED3, V2, ZERO, ONE)).unwrap();
    assert_eq!(count(&med3_on, "@dx.op.binary.f32(i32 35"), 1, "{med3_on}");
    assert_eq!(count(&med3_on, "@dx.op.binary.f32(i32 36"), 1, "{med3_on}");
    assert_eq!(count(&med3_on, " select "), 0, "{med3_on}");
    // A median of three unknown registers stays spelled out on every host.
    let three = vop3(V_MED3, V2, V4, V2);
    same(&with_rdna(Some(rdna::MED3), &three), &with_rdna(Some(0), &three), "median of unknowns");
    let legacy_off = text(0, &[vop2(V_MUL_LEGACY, V2, 4)]).unwrap();
    let legacy_on = text(all, &[vop2(V_MUL_LEGACY, V2, 4)]).unwrap();
    assert_eq!(count(&legacy_off, " fcmp "), 2, "{legacy_off}");
    assert_eq!(count(&legacy_on, " fcmp "), 1, "{legacy_on}");
    assert_eq!(count(&legacy_on, " fmul "), 1, "{legacy_on}");
}

#[test]
fn rdna_legacy_products_that_are_plain_are_written_plain() {
    let by = |op: u32| with_rdna(Some(rdna::LEGACY), &[vop2(op, MINUS_ONE, 2)]);
    same(&by(V_MUL_LEGACY), &by(V_MUL), "by -1.0");
    // `v_max_f32` with clamp bit: finite in 0..=1.
    let saturated = |r: u32| {
        let [w0, w1] = vop3(0x100 + V_MAX, 256 + r, 256 + r, 0);
        [w0 & !0xFF | r | 1 << 15, w1]
    };
    let of = |op: u32| {
        let mut body = saturated(2).to_vec();
        body.extend(saturated(4));
        body.push(vop2(op, V2, 4));
        with_rdna(Some(rdna::LEGACY), &body)
    };
    same(&of(V_MUL_LEGACY), &of(V_MUL), "of two saturated values");
    let by_zero = |op: u32| with_rdna(Some(rdna::LEGACY), &[vop2(op, ZERO, 2)]);
    differ(&by_zero(V_MUL_LEGACY), &by_zero(V_MUL), "by 0.0");
}

#[test]
fn rdna_float_switch_values() {
    let parse = |v: Option<&str>| super::parse_set(v, rdna::ALL, rdna::ALL);
    assert_eq!(parse(None), rdna::ALL);
    assert_eq!(parse(Some("0")), 0);
    assert_eq!(parse(Some(" 5 ")), rdna::MAX_MIN | rdna::MED3);
    assert_eq!(parse(Some("0xA")), rdna::LEGACY | rdna::FRACT);
    assert_eq!(parse(Some("255")), rdna::ALL);
    assert_eq!(parse(Some("on")), rdna::ALL);
    assert_eq!(rdna::ALL, rdna::MAX_MIN | rdna::LEGACY | rdna::MED3 | rdna::FRACT);
}

fn looped_pixel() -> Vec<u32> {
    let [e0, e1] = exp_mrt0(2);
    vec![
        0x7E04_0300, // v_mov_b32 v2, v0
        e0,
        e1,          // exp mrt0, v2, v2, v2, v2 done vm
        0xBF82_0000, // s_branch +0: to loop header
        0x7E04_0300, // v_mov_b32 v2, v0 (header)
        0xBF82_0000, // s_branch +0: to latch
        0xBF82_FFFD, // s_branch -3: back to header
        S_ENDPGM,
    ]
}

fn with_keep(keep: Option<bool>, words: &[u32]) -> Vec<u8> {
    super::LOOP_KEEP_HERE.set(keep);
    let shader = pixel(words);
    super::LOOP_KEEP_HERE.set(None);
    shader.expect("the program translates").dxil
}

#[test]
fn a_pixel_loop_leaves_without_a_discard_when_the_switch_keeps_it() {
    let unset = with_keep(None, &looped_pixel());
    let off = with_keep(Some(false), &looped_pixel());
    let on = with_keep(Some(true), &looped_pixel());
    same(&unset, &off, "unset and off");
    differ(&on, &off, "on and off");
    validate(&on);
    validate(&off);
    let plain = float_program(&[vop2(V_MUL, V2, 4)]);
    same(&with_keep(Some(true), &plain), &with_keep(Some(false), &plain), "program without loop");
    let (Some(off_text), Some(on_text)) = (dump_dxil(&off), dump_dxil(&on)) else {
        return;
    };
    assert!(off_text.contains("dx.op.discard"), "off: expected discard\n{off_text}");
    assert!(!on_text.contains("dx.op.discard"), "on: unexpected discard\n{on_text}");
    assert!(on_text.contains("icmp ult i32"), "on: missing counter compare\n{on_text}");
    assert!(on_text.contains(", 128"), "on: missing 128 iteration limit\n{on_text}");
    assert!(on_text.contains("ret void"), "on: missing return\n{on_text}");
}

#[test]
fn a_pixel_program_tested_before_it_runs_declares_early_depth_unless_switched_off() {
    let color = [0x7E00_02F2u32, 0xF800_180F, 0x0000_0000, S_ENDPGM];
    let depth = [0x7E00_02F2u32, 0xF800_1881, 0x0000_0000, S_ENDPGM];
    let out = |name: &str, kind: u8, cols: u8| {
        let mut e = element(name, kind, (kind == 16).then_some(0), cols);
        e.usage = (1 << cols) - 1;
        e
    };
    let emitted = |on: Option<bool>, words: &[u32], out: SigElement, db: u32| {
        super::EARLY_DEPTH_HERE.set(on);
        let shader = pixel_with(words, 0, &[out], db);
        super::EARLY_DEPTH_HERE.set(None);
        shader.expect("the program translates").dxil
    };
    let late = emitted(Some(true), &color, out("SV_Target", 16, 4), 0x50);
    let early = emitted(Some(true), &color, out("SV_Target", 16, 4), 0x1050);
    differ(&late, &early, "with and without console early-depth bit");
    validate(&early);
    same(&emitted(None, &color, out("SV_Target", 16, 4), 0x1050), &early, "unset and on");
    same(&emitted(Some(false), &color, out("SV_Target", 16, 4), 0x1050), &late, "off with bit");
    same(&emitted(Some(false), &color, out("SV_Target", 16, 4), 0x50), &late, "off without bit");
    same(
        &emitted(Some(true), &depth, out("SV_Depth", 17, 1), 0x1051),
        &emitted(Some(true), &depth, out("SV_Depth", 17, 1), 0x51),
        "depth export skips early-depth flag",
    );
}

#[test]
fn amd_vendor_gating_leaves_nvidia_untouched() {
    let _reset = ResetGating;
    lower::TEST_AMD.set(Some(false));
    lower::TEST_RDNA.set(Some(0));
    lower::TEST_RDNA2.set(Some(false));
    lower::TEST_WAVE_MAX.set(Some(32));

    assert!(!lower::bvh_fences_enabled(), "BVH fences must be off on non-AMD");
    assert!(!lower::coherent_views_enabled(), "coherent_views must be off on non-AMD");
    assert_eq!(lower::heap_first_lane(), lower::HeapFirstLane::Off, "heap_first_lane must be off on non-AMD");
    assert_eq!(lower::heap_nonuniform(), lower::HeapNonuniform::None);
    assert!(lower::quad_live_on(), "quad_live must stay enabled on non-AMD");
    if cfg!(windows) {
        assert_eq!(super::loop_exit(), !super::on_wine());
        assert_eq!(super::join_edges(), !super::on_wine());
    }
    assert_eq!(super::host_rdna_float(), 0);
    assert!(lower::host_uses_wave32());
    assert!(!lower::host_wave64());
}

#[test]
fn amd_defaults_match_rdna_generations() {
    let _reset = ResetGating;
    lower::TEST_AMD.set(Some(true));
    lower::TEST_RDNA.set(Some(rdna::ALL));
    lower::TEST_WAVE_MAX.set(Some(64));

    // RDNA 3 / RDNA 4 (not RDNA 2)
    lower::TEST_RDNA2.set(Some(false));
    assert!(lower::bvh_fences_enabled(), "AMD default enables BVH fences");
    assert!(lower::coherent_views_enabled(), "AMD default enables coherent_views");
    assert_eq!(
        lower::heap_first_lane(),
        lower::HeapFirstLane::Pixel,
        "RDNA 3/4 AMD defaults to pixel-only heap_first_lane (larp-amd 96aa3444)"
    );
    assert_eq!(lower::heap_nonuniform(), lower::HeapNonuniform::None);
    assert!(lower::quad_live_on(), "quad_live stays enabled (larp-amd 0f0ccbb)");
    assert_eq!(super::host_rdna_float(), rdna::ALL);
    assert!(!lower::host_uses_wave32());
    assert!(lower::host_wave64());
    if cfg!(windows) {
        // Under Windows on AMD (outside Wine) PR #247 defaults apply automatically.
        assert_eq!(super::loop_exit(), !super::on_wine());
        assert_eq!(super::join_edges(), !super::on_wine());
    }

    // RDNA 2 (RX 6000)
    lower::TEST_RDNA2.set(Some(true));
    assert_eq!(
        lower::heap_first_lane(),
        lower::HeapFirstLane::Pixel,
        "RDNA 2 defaults to pixel-only heap_first_lane"
    );
    assert_eq!(
        lower::heap_nonuniform(),
        lower::HeapNonuniform::Programs(lower::RDNA2_NONUNIFORM),
        "RDNA 2 defaults to compute hashes non-uniform"
    );
    assert!(lower::RDNA2_NONUNIFORM.contains(&0x3e28_ebd6_128b_d351));
    assert!(lower::RDNA2_NONUNIFORM.contains(&0x3e7c_51f5_a390_d0f0));
    assert!(lower::quad_live_on());
}

#[test]
fn heap_nonuniform_parser_and_describe_roundtrip() {
    use lower::{HeapNonuniform, parse_heap_nonuniform};

    assert_eq!(parse_heap_nonuniform("0"), Some(HeapNonuniform::None));
    assert_eq!(parse_heap_nonuniform(" none "), Some(HeapNonuniform::None));
    assert_eq!(parse_heap_nonuniform("compute"), Some(HeapNonuniform::Compute));
    assert_eq!(parse_heap_nonuniform("all"), Some(HeapNonuniform::All));

    let parsed = parse_heap_nonuniform("3e28ebd6128bd351, 0123456789abcdef").unwrap();
    let HeapNonuniform::Programs(list) = parsed else {
        panic!("expected Programs variant");
    };
    assert_eq!(list, &[0x3e28_ebd6_128b_d351, 0x0123_4567_89ab_cdef]);
    assert_eq!(parsed.describe(), "3e28ebd6128bd351,0123456789abcdef");

    assert_eq!(parse_heap_nonuniform(""), None);
    assert_eq!(parse_heap_nonuniform("short"), None);
    assert_eq!(parse_heap_nonuniform("zzzzzzzzzzzzzzzz"), None);
}

#[test]
fn heap_handle_gates_wave_read_lane_first_and_nonuniform_by_host() {
    let _reset = ResetGating;
    let make_live_handle_shader = |pixel: bool,
                                   nonuniform_override: Option<lower::HeapNonuniform>,
                                   first_lane: lower::HeapFirstLane,
                                   hash: u64| {
        lower::TEST_HEAP_NONUNIFORM.set(nonuniform_override);
        lower::TEST_HEAP_FIRST_LANE.set(Some(first_lane));
        let _hash = by_hash::enter_hash(hash);

        let mut s = super::shader::Shader::new(pixel);
        if !pixel {
            s.threads = Some([64, 1, 1]);
        }
        let b = s.entry;
        let zero = s.m.i32(0);
        let i32t = s.t.i32;
        let idx = if pixel {
            zero
        } else {
            s.op(b, "threadId.i32", super::bitcode::Attr::ReadNone, i32t, 93, &[zero])
        };
        let idx = if pixel {
            s.op(b, "binary.i32", super::bitcode::Attr::ReadNone, i32t, 37, &[idx, zero])
        } else {
            idx
        };
        let h = s.heap_handle(b, idx, false, false, (11 | 0x1000, 0));
        let undef = s.m.undef(i32t);
        let mask = s.m.i8(15);
        let align = s.m.i32(4);
        let void = s.t.void;
        s.op(
            b,
            "rawBufferStore.i32",
            super::bitcode::Attr::NoUnwind,
            void,
            140,
            &[h, zero, undef, idx, idx, idx, idx, mask, align],
        );
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    };

    // NVIDIA compute baseline: neither first-lane read nor non-uniform mark
    let nv = make_live_handle_shader(
        false,
        Some(lower::HeapNonuniform::None),
        lower::HeapFirstLane::Off,
        0x3e28_ebd6_128b_d351,
    );
    // RDNA 2 default (`Pixel`) skips WaveReadLaneFirst in compute shaders.
    let rdna2_compute_pixel = make_live_handle_shader(
        false,
        Some(lower::HeapNonuniform::None),
        lower::HeapFirstLane::Pixel,
        0x1111_2222_3333_4444,
    );
    // Explicit `All`: WaveReadLaneFirst applied in compute shaders.
    let amd_compute_all = make_live_handle_shader(
        false,
        Some(lower::HeapNonuniform::None),
        lower::HeapFirstLane::All,
        0x1111_2222_3333_4444,
    );
    // RDNA 2 allowlisted compute hashes: NonUniformResourceIndex applied.
    let rdna2_listed_a = make_live_handle_shader(
        false,
        Some(lower::HeapNonuniform::Programs(lower::RDNA2_NONUNIFORM)),
        lower::HeapFirstLane::Pixel,
        0x3e28_ebd6_128b_d351,
    );
    let rdna2_listed_b = make_live_handle_shader(
        false,
        Some(lower::HeapNonuniform::Programs(lower::RDNA2_NONUNIFORM)),
        lower::HeapFirstLane::Pixel,
        0x3e7c_51f5_a390_d0f0,
    );

    differ(&nv, &amd_compute_all, "NVIDIA vs All heap_first_lane in compute");
    differ(&rdna2_compute_pixel, &amd_compute_all, "Pixel vs All heap_first_lane in compute");
    differ(&amd_compute_all, &rdna2_listed_a, "All heap_first_lane vs allowlisted non-uniform");
    validate(&nv);
    validate(&rdna2_compute_pixel);
    validate(&amd_compute_all);
    validate(&rdna2_listed_a);
    validate(&rdna2_listed_b);

    // Pixel shader with `Pixel` mode applies WaveReadLaneFirst, differing from `Off`.
    let px_off = make_live_handle_shader(
        true,
        Some(lower::HeapNonuniform::None),
        lower::HeapFirstLane::Off,
        0x1111_2222_3333_4444,
    );
    let px_pixel = make_live_handle_shader(
        true,
        Some(lower::HeapNonuniform::None),
        lower::HeapFirstLane::Pixel,
        0x1111_2222_3333_4444,
    );
    differ(&px_off, &px_pixel, "Off vs Pixel heap_first_lane in pixel shader");
    validate(&px_off);
    validate(&px_pixel);

    if let (Some(nv_txt), Some(px_mode_cs_txt), Some(all_txt), Some(nu_txt), Some(nu_b_txt)) = (
        dump_dxil(&nv),
        dump_dxil(&rdna2_compute_pixel),
        dump_dxil(&amd_compute_all),
        dump_dxil(&rdna2_listed_a),
        dump_dxil(&rdna2_listed_b),
    ) {
        assert!(!nv_txt.contains("waveReadLaneFirst"), "NVIDIA unexpectedly emitted waveReadLaneFirst\n{nv_txt}");
        assert!(nv_txt.contains("createHandleFromHeap(i32 218, i32 %1, i1 false, i1 false)"), "{nv_txt}");
        assert!(
            !px_mode_cs_txt.contains("waveReadLaneFirst"),
            "Pixel mode must not emit waveReadLaneFirst in compute\n{px_mode_cs_txt}"
        );
        assert!(all_txt.contains("waveReadLaneFirst.i32"), "All mode missing waveReadLaneFirst\n{all_txt}");
        assert!(!nu_txt.contains("waveReadLaneFirst.i32"), "non-uniform hash must skip waveReadLaneFirst\n{nu_txt}");
        assert!(nu_txt.contains(", i1 false, i1 true)"), "first non-uniform hash must set nonUniform=true\n{nu_txt}");
        assert!(nu_b_txt.contains(", i1 false, i1 true)"), "second non-uniform hash must set nonUniform=true\n{nu_b_txt}");
    }
}

#[test]
fn loop_exit_and_join_edges_fold_latch_exits_and_prune_empty_blocks() {
    let _reset = ResetGating;
    // Construct a pixel shader reading TEXCOORD0.x -> v2 and TEXCOORD0.y -> v4, with a dynamic
    // branch inside a loop leading either to the exit or a dedicated latch jumping back to header.
    let [e0, e1] = exp_mrt0(2);
    let words = vec![
        0xC808_0000, // [0] v_interp_p1_f32 v2, v0, attr0.x
        0xC809_0001, // [1] v_interp_p2_f32 v2, v1, attr0.x
        0xC810_0100, // [2] v_interp_p1_f32 v4, v0, attr0.y
        0xC811_0101, // [3] v_interp_p2_f32 v4, v1, attr0.y
        0xBF82_0000, // [4] s_branch +0 -> [5] loop header
        vop2(V_MUL, V2, 4), // [5] v_mul_f32 v2, v2, v4 (loop-variant)
        0x7C08_0902, // [6] v_cmp_gt_f32 vcc, v2, v4
        0xBF87_0001, // [7] s_cbranch_vccnz +1 -> [9] exit
        0xBF82_FFFC, // [8] s_branch -4 -> [5] latch back to header
        e0,
        e1,          // [9..10] exp mrt0, v2, v2, v2, v2 done vm
        S_ENDPGM,
    ];

    let translate_cfg = |loop_exit: bool, join_edges: bool| {
        super::LOOP_EXIT_HERE.set(Some(loop_exit));
        super::JOIN_EDGES_HERE.set(Some(join_edges));
        pixel(&words).expect("loop pixel translates").dxil
    };

    let off = translate_cfg(false, false);
    let on = translate_cfg(true, true);
    differ(&off, &on, "PR #247 switches off vs on");
    validate(&off);
    validate(&on);

    if let (Some(off_txt), Some(on_txt)) = (dump_dxil(&off), dump_dxil(&on)) {
        assert!(off_txt.contains("dx.op.discard"), "unfolded latch uses abort_block discard\n{off_txt}");
        assert!(!on_txt.contains("dx.op.discard"), "folded latch leaves through loop exit without discard\n{on_txt}");
    }
}

#[test]
fn f16_interp_emits_omod_clamp_and_write_half() {
    let translate_f16 = |omod: u32, clamp: bool, opsel: u32| -> Vec<u8> {
        // v_mov_b32 v3, v1 (pre-populates v3 so write_half preserves the untouched half)
        let mov_v3_v1 = 0x7E00_0000 | (3 << 17) | (1 << 9) | (256 + 1);
        // v_interp_p1ll_f16 v2, attr0.x, v0 (opcode 0x342)
        let p1ll = [0x35 << 26 | 0x342 << 16 | 2, 256 << 9];
        // v_interp_p2_f16 v3, attr0.x, v1, v2 (opcode 0x35a)
        let p2 = [
            0x35 << 26 | 0x35a << 16 | (u32::from(clamp) << 15) | ((opsel & 0xF) << 11) | 3,
            ((omod & 3) << 27) | ((256 + 1) << 9) | ((256 + 2) << 18),
        ];
        let mut words = vec![mov_v3_v1];
        words.extend(p1ll);
        words.extend(p2);
        words.extend(exp_mrt0(3));
        words.push(S_ENDPGM);

        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16: true,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: PERSP_CENTER,
                db_shader_control: 0,
                cb_shader_mask: 0xf,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut texcoord = element("TEXCOORD", 0, Some(0), 4);
        texcoord.half = true;
        let isg1 = container::signature(&[texcoord], true);
        let osg1 = container::signature(&[target()], false);
        let bytes = dxbc(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).expect("builds IR");
        let res = resource::track(&p, &native.layout, native.stage, None).expect("tracks resources");
        let io = io::raise(&p, &native).expect("raises io");
        let st = structure::structure(&p).expect("structures CFG");
        super::emit(&c, &native, &p, &st, &io, &res).expect("translates 16-bit interp").dxil
    };

    let plain = translate_f16(0, false, 0);
    let mod_clamp_lo = translate_f16(1, true, 0);
    let mod_clamp_hi = translate_f16(1, true, 8);
    differ(&plain, &mod_clamp_lo, "plain f16 interp vs omod=2x clamp");
    differ(&mod_clamp_lo, &mod_clamp_hi, "low-half write vs high-half opsel write");
    validate(&plain);
    validate(&mod_clamp_lo);
    validate(&mod_clamp_hi);

    if let (Some(lo_txt), Some(hi_txt)) = (dump_dxil(&mod_clamp_lo), dump_dxil(&mod_clamp_hi)) {
        assert!(lo_txt.contains("fmul float") && lo_txt.contains("2.0"), "missing omod mul by 2.0\n{lo_txt}");
        assert!(lo_txt.contains("dx.op.unary.f32(i32 7"), "missing clamp/saturate\n{lo_txt}");
        assert!(lo_txt.contains("-65536"), "write_half low must mask high bits (0xFFFF0000)\n{lo_txt}");
        assert!(hi_txt.contains("shl i32"), "write_half high must shift by 16\n{hi_txt}");
    }
}

#[test]
fn coherent_views_gates_uav_coherency_and_readonly_uav_stores() {
    let _reset = ResetGating;
    lower::TEST_COHERENT_VIEWS.set(Some(true));
    assert!(lower::coherent_views_enabled());
    lower::TEST_COHERENT_VIEWS.set(Some(false));
    assert!(!lower::coherent_views_enabled());

    // Compute program reading a typed UAV via `buffer_load_format_x`, crossing an
    // `s_barrier`, and writing a typed UAV via `buffer_store_format_xyzw`.
    let s_mov_b32 = |sdst: u8, src0: u8| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32;
    let s_load_dwordx4 = |dst: u8, base: u8| -> [u32; 2] {
        [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25]
    };
    let vop1 = |op: u16, vdst: u8, src0: u16| -> u32 {
        0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
    };
    let mubuf = |op: u8, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool| -> [u32; 2] {
        [
            0x38 << 26 | (op as u32 & 0x7F) << 18 | (idxen as u32) << 13,
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
        ]
    };
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, i as u16));
    }
    words.push(vop1(0x001, 5, 128)); // v5 = 0
    words.extend_from_slice(&mubuf(0x07, 1, 5, 8, true)); // buffer_store_format_xyzw
    words.push(0xBF8A_0000); // s_barrier
    words.extend_from_slice(&mubuf(0x00, 1, 5, 8, true)); // buffer_load_format_x v1
    words.extend_from_slice(&mubuf(0x07, 1, 5, 8, true)); // store loaded v1 so DCE keeps load
    words.push(S_ENDPGM);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        size: 0,
        parts: Vec::new(),
        raw: &[],
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).expect("builds IR");
    let st = structure::structure(&p).expect("structures CFG");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracks resources");
    let io = io::raise(&p, &native).expect("raises io");

    let emit_with = |on: bool| {
        lower::TEST_COHERENT_VIEWS.set(Some(on));
        let shader = super::emit(&c, &native, &p, &st, &io, &res).expect("translates CS");
        lower::TEST_COHERENT_VIEWS.set(None);
        shader.dxil
    };

    let off = emit_with(false);
    let on = emit_with(true);
    differ(&off, &on, "coherent_views off vs on");
    validate(&off);
    validate(&on);

    if let (Some(off_txt), Some(on_txt)) = (dump_dxil(&off), dump_dxil(&on)) {
        // Off has 2 stores (the program's own); On adds a no-op store at index -1
        // (folded by `UMin(-1, 0x07ffffff)` to `134217727`) alongside the load and marks
        // the UAV globally coherent (0x4000 -> 20490 vs 4106).
        assert_eq!(count(&off_txt, "call void @dx.op.bufferStore.f32"), 2, "{off_txt}");
        assert_eq!(count(&on_txt, "call void @dx.op.bufferStore.f32"), 3, "{on_txt}");
        assert!(on_txt.contains("i32 134217727,"), "{on_txt}");
        assert!(on_txt.contains("i32 undef, float 0.000000e+00"), "{on_txt}");
        assert!(on_txt.contains("globallycoherent"), "expected globallycoherent UAV\n{on_txt}");
        assert!(on_txt.contains("i32 20490,"), "expected bit 14 globally coherent (0x500a)\n{on_txt}");
        assert!(!off_txt.contains("globallycoherent"), "unexpected globallycoherent when disabled\n{off_txt}");
        assert!(!off_txt.contains("i32 20490,"), "unexpected bit 14 when disabled\n{off_txt}");
    }
}
