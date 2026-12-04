//! Unit tests for IR lowering, extracted from `lower.rs` to stay under the
//! per-file size limit.

use super::{Lowered, Numeric, Parts, buffer_format, half_shift, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

thread_local! {
    pub(super) static INSPECT_OFFSETS: std::cell::Cell<Option<fn(&super::super::bitcode::Module)>> =
        const { std::cell::Cell::new(None) };
}

#[test]
fn packed_pixel_inputs_find_their_second_row() {
    use super::super::container::SigElement;
    use super::half_input_partners;
    use crate::native::{PsInput, Usage};
    let entry = |row, row2, pack2| PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: row,
        flat: false,
        fp16: true,
        pack2,
        row2,
    };
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    // Rows 0 and 3 pack and leave their second row out; 5 names its
    // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
    let io = StageIo::Ps {
        inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
    let p = half_input_partners(&io, &sig);
    assert_eq!(p.get(&0), Some(&1));
    assert_eq!(p.get(&3), Some(&4));
    assert_eq!(p.get(&5), None);
}

/// The packed pedestrian layouts of the title: an element
/// behind another one in its register follows in the first parameter
/// with a dword left, and is not a half of its register's row.
#[test]
fn packed_elements_behind_another_take_the_first_free_dword() {
    use super::super::container::SigElement;
    use super::packed_half;
    let element = |index, row, col, cols| SigElement {
        name: "TEXCOORD".into(),
        index,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: true,
    };
    // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
    // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
    // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
    let sig = vec![
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
        element(6, 4, 3, 1),
        element(3, 5, 0, 4),
        element(5, 6, 0, 4),
        element(7, 7, 0, 2),
        element(9, 9, 0, 3),
        element(11, 10, 0, 3),
        element(15, 12, 0, 4),
    ];
    let packs = [
        (2, Some(3)),
        (4, Some(5)),
        (6, Some(7)),
        (9, Some(10)),
        (12, None),
    ];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
    assert_eq!(at(4, 2), Some((4, 2)));
    assert_eq!(at(4, 3), None);
    assert_eq!(at(4, 4), Some((5, 0)));
    assert_eq!(at(4, 7), Some((5, 3)));
    // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
    assert_eq!(at(6, 3), Some((6, 3)));
    assert_eq!(at(6, 5), Some((7, 1)));
    assert_eq!(at(6, 6), Some((4, 3)));
    assert_eq!(at(6, 7), None);
    // Parameters without such an element are as before.
    assert_eq!(at(9, 3), None);
    assert_eq!(at(9, 4), Some((10, 0)));
    assert_eq!(at(12, 3), Some((12, 3)));
    assert_eq!(at(12, 4), None);
    // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
    // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
    // TEXCOORD7.
    let sig = vec![
        element(0, 1, 0, 2),
        element(7, 1, 2, 2),
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
    ];
    let packs = [(3, Some(4)), (1, Some(2))];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    assert_eq!(at(1, 1), Some((1, 1)));
    assert_eq!(at(1, 2), Some((2, 0)));
    assert_eq!(at(1, 5), Some((2, 3)));
    assert_eq!(at(1, 6), Some((1, 2)));
    assert_eq!(at(1, 7), Some((1, 3)));
    assert_eq!(at(3, 6), Some((4, 2)));
    assert_eq!(at(3, 7), None);
    // A row no element holds gives nothing, as before.
    assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
}

/// Whether a synthetic compute program translates with these input registers.
fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

/// Lowers a one-thread compute program that copies four root constants
/// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
/// descriptor table, so the vector instructions in `body` have an effect.
fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    // v_mov_b32 v1..v4, s0..s3
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ]);
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    lower_with(
        &words,
        vec![constants, root(RootType::Table, 4, 1)],
        vec![buffer],
    )
    .map(|_| ())
}

#[test]
fn the_24_bit_multiplies_lower_both_halves() {
    // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
    // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
    for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
        let word = op << 25 | 2 << 9 | 0x101;
        lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
    }
}

#[test]
fn buffer_cache_invalidations_lower_as_no_ops() {
    // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
    // host to invalidate its cached view of a buffer.
    assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
    assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
}

#[test]
fn sums_of_absolute_differences_lower() {
    // VOP3 `op v0, v1, v2, v3`: v_sad_u8, v_sad_hi_u8, v_sad_u16,
    // v_sad_u32 and v_msad_u8.
    for op in [0x15Au32, 0x15B, 0x15C, 0x15D, 0x171] {
        let words = [0xD400_0000 | op << 16, 0x101 | 0x102 << 9 | 0x103 << 18];
        lowers_valu(&words).unwrap_or_else(|e| panic!("VOP3 {op:#x}: {e}"));
    }
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers(&words, 0).unwrap();
    }
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(p.blocks.iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.name() == "v_perm_b32"));

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    }).unwrap();

    let container =
        crate::Container::parse(&emitted.dxil).unwrap();

    let features =
        container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words, 0).unwrap();
    }
}

#[test]
#[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

struct HostWaveGuard(Option<u32>);

impl Drop for HostWaveGuard {
    fn drop(&mut self) {
        super::TEST_HOST_WAVE.set(self.0);
    }
}

fn wave32_test_program(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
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
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[cfg(windows)]
fn dispatch_wave32(shader: &crate::emit::HostShader, constants: &[u32]) -> Option<u32> {
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = crate::emit::host::Host::new(false) else {
        return None;
    };
    let (root, pso) = host.compute_pipeline(shader).ok()?;
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Constants {
            ud[u.index as usize] = constants.get(u.dword as usize).copied().unwrap_or(0);
        }
    }
    let out = host
        .dispatch(
            &root,
            &pso,
            &crate::emit::host::Dispatch {
                roots: vec![(0, crate::emit::host::Root::Constants(ud))],
                views: &[crate::emit::host::View::RawUav(1)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out[0][0])
}

#[test]
fn native_wave32_mask_elsewhere_in_all_lanes_block_translates_and_runs() {
    let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(32)));
    let native = wave32_test_program(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0  (v0 < s0)
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBE86_076A, // s_not_b32 s6, vcc_lo        (!EXEC lanes set -> !st.active)
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
        0x7E00_0206, // v_mov_b32 v0, s6
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let s6 = p.blocks[0]
        .insts
        .iter()
        .find_map(|i| i.write(crate::ir::Reg::S(6)))
        .expect("s6 value");
    let st = structure::structure(&p).expect("structure");
    assert!(st.masks.contains_key(&s6), "s6 must be tracked as a lane mask");
    assert!(
        !st.active.contains(&s6),
        "s6 holds !EXEC lanes so it must NOT be in st.active: {:?}",
        st.active
    );
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let c = crate::dxbc::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    };
    let shader = crate::emit::emit(&c, &native, &p, &st, &io, &res).expect("emit");
    #[cfg(not(windows))]
    let _ = &shader;
    #[cfg(windows)]
    {
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        for (cutoff, expected) in [
            (0u32, u32::MAX),
            (1, u32::MAX ^ 1),
            (13, u32::MAX ^ ((1 << 13) - 1)),
            (32, 0),
        ] {
            let Some(got) = dispatch_wave32(&shader, &[cutoff]) else {
                return;
            };
            assert_eq!(got, expected, "cutoff {cutoff}");
        }
    }
}

#[test]
fn native_wave32_mask_elsewhere_in_divergent_branch_widens_and_runs() {
    let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(32)));
    let native = wave32_test_program(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0  (v0 < s0)
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBF88_0004, // s_cbranch_execz +4 (to restore)
        0xBE86_076A, // s_not_b32 s6, vcc_lo        (defined in branch, outside EXEC)
        0x7E00_0206, // v_mov_b32 v0, s6
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("branch");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    super::take_needs();
    let per_lane = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    assert!(
        matches!(&per_lane, Err(crate::ShaderError::Unsupported { what, .. }) if *what == super::MASK_ELSEWHERE),
        "expected MASK_ELSEWHERE per lane, got {:?}",
        per_lane.err()
    );
    assert_eq!(
        super::branches_around_native(&st, &super::take_needs()),
        Some(vec![branch])
    );
    let c = crate::dxbc::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    };
    let shader = crate::emit::emit(&c, &native, &p, &st, &io, &res).expect("emit with widen");
    #[cfg(not(windows))]
    let _ = &shader;
    #[cfg(windows)]
    {
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        for (cutoff, expected) in [
            (0u32, 0u32),
            (1, u32::MAX ^ 1),
            (13, u32::MAX ^ ((1 << 13) - 1)),
            (32, 0),
        ] {
            let Some(got) = dispatch_wave32(&shader, &[cutoff]) else {
                return;
            };
            assert_eq!(got, expected, "cutoff {cutoff}");
        }
    }
}

#[test]
fn native_wave32_all_lane_blocks_excludes_per_lane_loop_latch() {
    let native = wave32_test_program(&[
        0x7D88_0000, // v_cmp_gt_u32 vcc_lo, s0, v0
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBE86_076A, // loop (B1): s_not_b32 s6, vcc_lo
        0xBF89_FFFE, // s_cbranch_execnz loop
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
    ]);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let loop_block = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("loop latch");
    assert!(matches!(
        p.blocks[loop_block].exit,
        ir::Exit::Branch { taken, .. } if taken == loop_block
    ));
    let st = structure::structure(&p).expect("structure");
    let all_native = super::all_lane_blocks_native(&st).expect("native regions");
    assert!(
        !all_native[loop_block],
        "per-lane loop latch must not appear all-lanes on native wave"
    );
    assert_eq!(
        super::branches_around_native(&st, &[loop_block]),
        Some(vec![loop_block])
    );
}

#[test]
fn scalar_table_load_uses_the_base_index_and_computed_soffset() {
    // User data: table byte base 160, base index 2, soffset index 3.
    INSPECT_OFFSETS.set(Some(|m| {
        let slots: Vec<_> = m
            .call_args("dx.op.createHandleFromHeap")
            .map(|args| m.address_value(args[1], &[160, 2, 3]))
            .collect();
        // The loads' handle and the buffer size query's dedicated non-uniform handle at the same index.
        assert_eq!(slots.len(), 2, "{slots:?}");
        assert!(
            slots
                .iter()
                .all(|&s| s == Some((160 + (2 << 5) + (3 << 5) + 32) >> 5)),
            "{slots:?}"
        );
    }));
    lower_with(
        &resource::tests::TWO_TERM_TABLE_LOAD,
        vec![
            root(RootType::Table, 0, 0),
            RootParam {
                sgprs: 2,
                ..root(RootType::Constants, 1, 1)
            },
        ],
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
    )
    .unwrap();
    assert!(INSPECT_OFFSETS.get().is_none());
}

#[test]
fn global_load_adds_the_root_view_index_and_computed_vgpr_offset() {
    let words = [
        0x8F06_8202, // s_lshl_b32 s6, s2, 2
        0x8004_0600, // s_add_u32 s4, s0, s6
        0x8205_8001, // s_addc_u32 s5, s1, 0
        0x7E02_0203, // v_mov_b32 v1, s3
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0xDC30_800C,
        0x0204_0001, // global_load_dword v2, v1, s[4:5] offset:12
        0xD834_0000,
        0x0000_0200, // ds_write_b32 v0, v2
        S_ENDPGM,
    ];
    INSPECT_OFFSETS.set(Some(|m| {
        let bytes: Vec<_> = m
            .call_args("dx.op.rawBufferLoad.f32")
            .map(|args| m.address_value(args[2], &[0, 0, 7, 11]))
            .collect();
        assert_eq!(bytes, [Some((7 << 2) + (11 << 2) + 12)]);
    }));
    let lowered = lower_with(
        &words,
        vec![
            root(RootType::Descriptor, 0, 0),
            RootParam {
                sgprs: 2,
                ..root(RootType::Constants, 2, 1)
            },
        ],
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
    )
    .unwrap();
    assert_eq!(lowered.root_srvs, [0]);
    assert!(INSPECT_OFFSETS.get().is_none());
}

#[test]
fn pixel_hdr_clamp_scrubs_nan_to_zero() {
    use super::super::container::SigElement;
    // Pixel shader exporting v0 to MRT0.
    let words = [
        0xF800_180Fu32,
        0x0000_0000, // exp mrt0, v0, v0, v0, v0 done vm
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 1,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    INSPECT_OFFSETS.set(Some(|m| {
        let nan_branches: Vec<_> = m
            .call_args("dx.op.storeOutput.f32")
            .map(|args| m.select_true_float(args[4]))
            .collect();
        assert_eq!(nan_branches, [Some(0.0); 4]);
    }));
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        }],
        prims: vec![],
        mesh_stride: 0,
    };
    lower(&parts).unwrap();
    assert!(INSPECT_OFFSETS.get().is_none());
}

#[test]
fn pair_meetings_use_group_sync_in_uniform_blocks_and_spin_in_divergent_loops() {
    use std::collections::HashSet;

    let build_cs = |body: &[u32]| {
        let mut words = vec![
            0xBE85_0380, // s_mov_b32 s5, 0
            0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
            125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
        ];
        words.extend_from_slice(body);
        words.push(S_ENDPGM);
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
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
                rsrc2: (5 << 1) | (1 << 15), // 5 user SGPRs (s0..s4) + 512 bytes LDS
                threads: [128, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    };

    let lower_cs = |native: &NativeProgram, p: &ir::Program, wide: &HashSet<usize>| -> Lowered {
        let st = structure::structure_wide(p, wide).expect("structure_wide");
        let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(p, native).expect("io::raise");
        let parts = Parts {
            native,
            p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let was = super::TEST_HOST_WAVE.replace(Some(32));
        let out = super::with_pair_meetings(|| lower(&parts));
        super::TEST_HOST_WAVE.set(was);
        out.expect("pair-meeting lowering")
    };

    // 1. Mixed shader: divergent widened loop (spin-poll) + reconverged uniform post-loop block (`group_sync`).
    let mixed_words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0
        0x2C0E_0084, // v_lshrrev_b32 v7, 4, v0
        0x4A0E_0E81, // v_add_nc_u32 v7, 1, v7
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xBE8E_047E, // s_mov_b64 s[14:15], exec
        0xD834_0000,
        0x0000_0201, // loop: ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0x4A0A_0A81, // v_add_nc_u32 v5, 1, v5
        0x7DA8_0B07, // v_cmpx_gt_u32 exec, v7, v5
        0xBF89_FFF7, // s_cbranch_execnz loop
        0xBEFE_040E, // s_mov_b64 exec, s[14:15]
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let mixed_native = build_cs(&mixed_words);
    let mixed_p = ir::build(&mixed_native.code, mixed_native.wave64, mixed_native.vgprs).expect("ir::build");
    let back = (0..mixed_p.blocks.len())
        .find(|&b| mixed_p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("the back edge");
    let mixed_lowered = lower_cs(&mixed_native, &mixed_p, &HashSet::from([back]));
    assert_eq!(mixed_lowered.wave_size, Some(32));
    let mixed_modes =
        super::super::bitcode::census::barrier_modes(&mixed_lowered.dxil).expect("barrier modes");
    assert!(
        mixed_modes.contains(&8),
        "divergent loop must keep LDS spin-poll barrier(8), got {mixed_modes:?}"
    );
    assert!(
        mixed_modes.iter().filter(|&&m| m == 9).count() >= 3,
        "entry + uniform post-loop v_readlane_b32 must emit >= 3 group_sync barrier(9), got {mixed_modes:?}"
    );

    // 2. Purely uniform shader: zero spin-poll barrier(8), only hardware group_sync barrier(9).
    let uniform_words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x3A06_00BF, // v_xor_b32 v3, 63, v0
        0x3406_0682, // v_lshlrev_b32 v3, 2, v3
        0x4A04_0000, // v_add_nc_u32 v2, s0, v0
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xD8D8_0000,
        0x0400_0003, // ds_read_b32 v4, v3
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A04_0902, // v_add_nc_u32 v2, v2, v4
        0xD760_0007,
        0x0001_7F02, // v_readlane_b32 s7, v2, 63
        0x4A04_0407, // v_add_nc_u32 v2, s7, v2
        0xE070_1000,
        0x8002_0201, // buffer_store_dword v2, v1, s[8:11], 0 offen
    ];
    let uniform_native = build_cs(&uniform_words);
    let uniform_p =
        ir::build(&uniform_native.code, uniform_native.wave64, uniform_native.vgprs).expect("ir::build");
    let uniform_lowered = lower_cs(&uniform_native, &uniform_p, &HashSet::new());
    assert_eq!(uniform_lowered.wave_size, Some(32));
    let uniform_modes =
        super::super::bitcode::census::barrier_modes(&uniform_lowered.dxil).expect("barrier modes");
    assert_eq!(
        uniform_modes.iter().filter(|&&m| m == 8).count(),
        0,
        "purely uniform shader must emit zero barrier(8) spin-polls, got {uniform_modes:?}"
    );
    assert!(
        uniform_modes.iter().filter(|&&m| m == 9).count() >= 3,
        "purely uniform shader must emit hardware group_sync barrier(9), got {uniform_modes:?}"
    );
}

#[test]
fn legacy_form_for_defaults_to_data_and_honors_kill_switches() {
    use super::{LegacyForm, legacy_form_for};
    assert_eq!(legacy_form_for(None), LegacyForm::Data);
    assert_eq!(legacy_form_for(Some("data")), LegacyForm::Data);
    assert_eq!(legacy_form_for(Some("0")), LegacyForm::Exact);
    assert_eq!(legacy_form_for(Some(" 0 ")), LegacyForm::Exact);
    assert_eq!(legacy_form_for(Some("exact")), LegacyForm::Exact);
    assert_eq!(legacy_form_for(Some("bounded")), LegacyForm::Bounded);
    assert_eq!(legacy_form_for(Some("ieee")), LegacyForm::Ieee);
}

#[test]
fn legacy_mul_data_mode_elides_zero_guards_for_finite_data_and_guards_rcp() {
    let lower_cs = |words: &[u32], form: super::LegacyForm| -> super::super::bitcode::census::Census {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![root(RootType::Descriptor, 0, 0), root(RootType::Table, 4, 1)],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 16).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let parts = Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        let was_rdna = super::TEST_RDNA.replace(Some(0));
        let was_form = super::TEST_LEGACY.replace(Some(form));
        let lowered = super::super::bitcode::census::counting(|| lower(&parts)).unwrap();
        super::TEST_LEGACY.set(was_form);
        super::TEST_RDNA.set(was_rdna);
        super::super::bitcode::census::take(&lowered.dxil).expect("census recorded")
    };

    let select_idx = super::super::bitcode::census::KINDS
        .iter()
        .position(|&k| k == "select")
        .unwrap();

    // Raw buffer loads can carry +Inf/NaN (HDR bloom/starburst passes), so Data
    // mode must preserve the zero-guard select on un-clamped buffer reads.
    let loaded_words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0xDC30_8000,
        0x0100_0000, // global_load_dword v1, v0, s[0:1]
        0xDC30_8004,
        0x0200_0000, // global_load_dword v2, v0, s[0:1] offset:4
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0xD507_0000,
        0x0002_0501, // v_mul_legacy_f32 v0, v1, v2
        0xE070_0000,
        0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        S_ENDPGM,
    ];
    let loaded_data_census = lower_cs(&loaded_words, super::LegacyForm::Data);
    assert_eq!(
        loaded_data_census.counts[select_idx], 1,
        "un-clamped buffer loads must keep zero-guard select in Data mode"
    );

    // Two provably finite values (v_cvt_f32_u32) multiplied with v_mul_legacy_f32 v0, v1, v2:
    let finite_words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0xDC30_8000,
        0x0100_0000, // global_load_dword v1, v0, s[0:1]
        0xDC30_8004,
        0x0200_0000, // global_load_dword v2, v0, s[0:1] offset:4
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0x7E02_0D01, // v_cvt_f32_u32 v1, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0xD507_0000,
        0x0002_0501, // v_mul_legacy_f32 v0, v1, v2
        0xE070_0000,
        0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        S_ENDPGM,
    ];
    let exact_census = lower_cs(&finite_words, super::LegacyForm::Exact);
    let data_census = lower_cs(&finite_words, super::LegacyForm::Data);
    assert!(exact_census.counts[select_idx] > data_census.counts[select_idx]);
    assert_eq!(data_census.counts[select_idx], 0, "finite-data legacy mul must omit zero select guards");

    // One factor from v_rcp_f32 (potentially non-finite) and one provably finite factor:
    // Data mode keeps a single zero-guard select on the finite operand.
    let rcp_words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
        0x7E00_0280, // v_mov_b32 v0, 0
        0xDC30_8000,
        0x0100_0000, // global_load_dword v1, v0, s[0:1]
        0xDC30_8004,
        0x0200_0000, // global_load_dword v2, v0, s[0:1] offset:4
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0x7E02_5501, // v_rcp_f32 v1, v1
        0x7E04_0D02, // v_cvt_f32_u32 v2, v2
        0xD507_0000,
        0x0002_0501, // v_mul_legacy_f32 v0, v1, v2
        0xE070_0000,
        0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        S_ENDPGM,
    ];
    let rcp_data_census = lower_cs(&rcp_words, super::LegacyForm::Data);
    assert_eq!(rcp_data_census.counts[select_idx], 1, "rcp * finite_data keeps 1 select guard");
}

fn pr2_cs_program(wave64: bool, body: &[u32], threads: [u32; 3], lds_granules: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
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
            rsrc2: (5 << 1) | (lds_granules << 15),
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn full_32kib_tgsm_skips_ticket_when_linear_and_guards_lds_overflow() {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD760_0006,
        0x0001_0100, // v_readlane_b32 s6, v0, 0 (forces console_lanes on group > wave)
        0x4A04_0006, // v_add_nc_u32 v2, s6, v0
        0xD834_0000,
        0x0000_0201, // ds_write_b32 v1, v2
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xD8D8_0000,
        0x0300_0001, // ds_read_b32 v3, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_0000,
        0x8002_0300, // buffer_store_dword v3, off, s[8:11], 0
    ];
    let try_lower = |wave64, threads, lds_granules, host_wave| {
        let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(host_wave)));
        let native = pr2_cs_program(wave64, &body, threads, lds_granules);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let io = io::raise(&p, &native).expect("io::raise");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    };

    // 1D multiple-of-wave group using all 32 KiB (64 * 512B = 8192 dwords) must omit ticket and succeed.
    INSPECT_OFFSETS.set(Some(|m| {
        assert_eq!(m.tgsm_array_len(), Some(super::HOST_LDS_DWORDS));
    }));
    let ok = try_lower(true, [128, 1, 1], 64, 64).expect("32 KiB 1D linear TGSM lowers");
    assert!(INSPECT_OFFSETS.get().is_none());
    assert_eq!(ok.wave_size, Some(64));
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        let mut copy = ok.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }

    // Program TGSM already above 32 KiB (even without pair meetings) must be rejected.
    assert!(matches!(
        try_lower(true, [128, 1, 1], 65, 64),
        Err(crate::ShaderError::Unsupported { .. })
    ));

    // 2D multi-wave 32 KiB TGSM needs a ticket (+1 dword > 8192) and must be rejected.
    assert!(matches!(
        try_lower(true, [64, 2, 1], 64, 64),
        Err(crate::ShaderError::Unsupported { .. })
    ));

    // Wave64-on-Wave32 32 KiB TGSM (group = 64 => pairs = None) needing halves/exchange (> 8192) must be rejected too.
    assert!(matches!(
        try_lower(true, [64, 1, 1], 64, 32),
        Err(crate::ShaderError::Unsupported { .. })
    ));
}

#[test]
fn float_inclusive_wave_prefix_sum_passes_signed_flag_and_fadd() {
    let sop1 = |sdst: u8, op: u8, ssrc0: u8| 0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | ssrc0 as u32;
    let vop1 = |vdst: u8, op: u8, src0: u16| (0x3F << 25) | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF);
    let vop2 = |vdst: u8, op: u8, src0: u16, vsrc1: u8| {
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
    };
    let dpp16 = |vsrc0: u8, ctrl: u16| (0xF << 28) | (0xF << 24) | ((ctrl as u32) << 8) | vsrc0 as u32;
    let vop3 = |vdst: u8, op: u16, src0: u16, src1: u16, src2: u16| {
        [
            0xD400_0000 | (op as u32) << 16 | vdst as u32,
            (src0 as u32 & 0x1FF) | ((src1 as u32 & 0x1FF) << 9) | ((src2 as u32 & 0x1FF) << 18),
        ]
    };

    let mut body = Vec::new();
    body.push(vop1(0, 0x06, 256)); // v_cvt_f32_u32 v0, v0
    body.push(sop1(12, 0x3D, 193)); // s_or_saveexec_b32 s12, -1
    body.extend(vop3(1, 0x101, 128, 256, 12)); // v_cndmask_b32 v1, 0, v0, s12
    for shift in [1u16, 2, 4, 8] {
        body.push(vop2(1, 0x03, 0xFA, 1)); // v_add_f32 v1, v1, v1 row_shr:shift
        body.push(dpp16(1, 0x110 + shift));
    }
    body.extend(vop3(13, 0x360, 257, 128 + 15, 0)); // v_readlane_b32 s13, v1, 15
    body.push(sop1(126, 0x03, 255)); // s_mov_b32 exec_lo, 0xFFFF_0000
    body.push(0xFFFF_0000);
    body.push(vop2(1, 0x03, 13, 1)); // v_add_f32 v1, s13, v1
    body.push(sop1(126, 0x03, 12)); // s_mov_b32 exec_lo, s12
    body.extend([
        0xE070_0000,
        0x8002_0100, // buffer_store_dword v1, off, s[8:11], 0
    ]);

    let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(32)));
    let native = pr2_cs_program(false, &body, [32, 1, 1], 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    INSPECT_OFFSETS.set(Some(|m| {
        let prefixes: Vec<_> = m.call_args("dx.op.wavePrefixOp.f32").collect();
        assert_eq!(prefixes.len(), 1);
        assert_eq!(m.int_value(prefixes[0][2]), Some(0), "prefix op must be Sum (0)");
        assert_eq!(
            m.int_value(prefixes[0][3]),
            Some(0),
            "float prefix must pass unsigned = 0"
        );
        assert!(
            m.has_float_add_of_call("dx.op.wavePrefixOp.f32"),
            "inclusive float prefix must emit fadd"
        );
    }));
    let lowered = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .expect("lower float inclusive prefix");
    assert!(INSPECT_OFFSETS.get().is_none());
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        let mut copy = lowered.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

#[test]
fn dpp_row_shifts_clamp_lane_index_before_wave_read_lane_at() {
    let vop2_dpp = |vdst: u8, vsrc1: u8, vsrc0: u8, ctrl: u16| {
        [
            (0x25u32 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | 0xFA,
            (0xFu32 << 28) | (0xFu32 << 24) | ((ctrl as u32) << 8) | vsrc0 as u32,
        ]
    };
    let mut body = Vec::new();
    body.extend(vop2_dpp(1, 0, 0, 0x101)); // v_add_nc_u32 v1, v0, v0 row_shl:1
    body.extend(vop2_dpp(2, 1, 1, 0x111)); // v_add_nc_u32 v2, v1, v1 row_shr:1
    body.extend([
        0xE070_0000,
        0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
    ]);

    let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(32)));
    let native = pr2_cs_program(false, &body, [32, 1, 1], 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    INSPECT_OFFSETS.set(Some(|m| {
        let reads: Vec<_> = m.call_args("dx.op.waveReadLaneAt.i32").collect();
        assert_eq!(reads.len(), 2);
        for args in reads {
            assert!(
                m.is_select_lane_clamp(args[2]),
                "row_shl/row_shr lane index must be clamped with select(_, _, lane)"
            );
        }
    }));
    let lowered = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .expect("lower dpp row shifts");
    assert!(INSPECT_OFFSETS.get().is_none());
    #[cfg(windows)]
    if let Ok(mut v) = super::super::validator::Validator::load(
        super::super::validator::Validator::default_path().as_deref(),
    ) {
        let mut copy = lowered.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

fn wave64_cs_program(body: &[u32], threads: u32, lds_granules: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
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
            rsrc2: (5 << 1) | (lds_granules << 15),
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn non_waterfall_readfirstlane_and_multi_wave_lds_set_wave64_on_native_host() {
    // 1. Non-waterfall v_readfirstlane_b32 on a Wave64 host must emit [WaveSize(64)].
    let native = wave64_cs_program(
        &[
            0x4A02_0000, // v_add_nc_u32 v1, s0, v0
            0x7E0C_0501, // v_readfirstlane_b32 s6, v1
            0x7E04_0206, // v_mov_b32 v2, s6
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
        ],
        64,
        0,
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    assert!(res.waterfall.reads.is_empty());
    let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(64)));
    let lowered = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .expect("lower readfirstlane");
    assert_eq!(lowered.wave_size, Some(64));

    // 2. Multi-wave Wave64 LDS compute shader (group = 128 > 64) with no barrier
    //    or other cross-lane instruction: emits WaveSize(64) on Wave64 hosts, while
    //    Wave32-only hosts skip split_lds and do not emit WaveSize(64).
    let lds_native = wave64_cs_program(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3A06_00BF, // v_xor_b32 v3, 63, v0
            0x3406_0682, // v_lshlrev_b32 v3, 2, v3
            0x4A04_0000, // v_add_nc_u32 v2, s0, v0
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
            0xD8D8_0000,
            0x0400_0003, // ds_read_b32 v4, v3
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_1000,
            0x8002_0401, // buffer_store_dword v4, v1, s[8:11], 0 offen
        ],
        128,
        1,
    );
    let lp = ir::build(&lds_native.code, lds_native.wave64, lds_native.vgprs).expect("ir::build");
    let lst = structure::structure(&lp).expect("structure");
    let lio = io::raise(&lp, &lds_native).expect("io::raise");
    let lres = resource::track(&lp, &lds_native.layout, lds_native.stage, Some(&lst)).expect("track");
    let parts = Parts {
        native: &lds_native,
        p: &lp,
        st: &lst,
        io: &lio,
        res: &lres,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let w64 = lower(&parts).expect("lower multi-wave lds on wave64 host");
    assert_eq!(w64.wave_size, Some(64));
    assert!(!w64.split_lds);

    let _guard32 = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(32)));
    let w32 = lower(&parts).expect("lower multi-wave lds without split_lds on wave32 host");
    assert_eq!(w32.wave_size, None);
    assert!(!w32.split_lds);
    let modes = super::super::bitcode::census::barrier_modes(&w32.dxil).expect("barrier modes");
    assert!(
        !modes.contains(&9),
        "multi-wave LDS without console_lanes must not insert split_lds barriers on Wave32 host, got {modes:?}"
    );

    // 3. Waterfall-only v_readfirstlane_b32 must NOT force WaveSize(64) on a Wave64 host.
    let _guard64_wf = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(64)));
    let table = |user_data: u8| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: user_data,
    };
    let range = |kind, table_offset_dwords, dwords, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot: user_data,
    };
    let mut wf_words = crate::resource::tests::cmpx_waterfall(true, false);
    assert_eq!(wf_words[wf_words.len() - 3..], [0xD834_0000, 0x0000_0C00, S_ENDPGM]);
    wf_words.splice(
        wf_words.len() - 3..,
        [
            0xF408_0202,
            0xFA00_0040, // s_load_dwordx4 s[8:11], s[4:5], 0x40
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_0000,
            0x8002_0C00, // buffer_store_dword v12, off, s[8:11], 0
            S_ENDPGM,
        ],
    );
    let wf_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![table(0), table(1)],
        used: vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Uav, 16, 4, 0),
            range(ResourceType::Sampler, 0, 4, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [64, 1, 1],
        }),
        code: wf_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let wp = ir::build(&wf_native.code, true, wf_native.vgprs).expect("ir::build waterfall");
    let wst = structure::structure(&wp).expect("structure waterfall");
    let wio = io::raise(&wp, &wf_native).expect("io::raise waterfall");
    let wres = resource::track(&wp, &wf_native.layout, wf_native.stage, Some(&wst)).expect("track waterfall");
    assert!(!wres.waterfall.reads.is_empty());
    let wf_lowered = lower(&Parts {
        native: &wf_native,
        p: &wp,
        st: &wst,
        io: &wio,
        res: &wres,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .expect("lower waterfall");
    assert_eq!(wf_lowered.wave_size, None);
}

#[test]
fn native_wave64_scc_some_with_inactive_bits_in_branch_or_loop_widens() {
    let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(64)));
    // Per-lane branch: s_not_b64 sets SCC with !EXEC bits set inside branch.
    let branch_native = wave64_cs_program(
        &[
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0006, // s_cbranch_execz +6 -> restore
            0xBE86_086A, // s_not_b64 s[6:7], vcc
            0x850E_8281, // s_cselect_b32 s14, 1, 2
            0x7E04_020E, // v_mov_b32 v2, s14
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        ],
        64,
        0,
    );
    let p = ir::build(&branch_native.code, true, 16).expect("ir::build");
    let branch = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("branch");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &branch_native).expect("io::raise");
    let res = resource::track(&p, &branch_native.layout, branch_native.stage, Some(&st)).expect("track");
    super::take_needs();
    let per_lane = lower(&Parts {
        native: &branch_native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    assert!(
        matches!(&per_lane, Err(crate::ShaderError::Unsupported { what, .. }) if *what == super::MASK_ELSEWHERE),
        "expected MASK_ELSEWHERE, got {:?}",
        per_lane.err()
    );
    assert_eq!(
        super::branches_around_native(&st, &super::take_needs()),
        Some(vec![branch])
    );
    let c = crate::dxbc::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    };
    let shader = crate::emit::emit(&c, &branch_native, &p, &st, &io, &res).expect("emit widened");
    #[cfg(windows)]
    if let Ok(mut v) = crate::emit::validator::Validator::load(
        crate::emit::validator::Validator::default_path().as_deref(),
    ) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }

    // Per-lane loop latch: s_not_b64 + s_cselect inside a divergent loop latch.
    let loop_native = wave64_cs_program(
        &[
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBE86_086A, // loop: s_not_b64 s[6:7], vcc
            0x850E_8281, // s_cselect_b32 s14, 1, 2
            0x7E04_020E, // v_mov_b32 v2, s14
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBF89_FFF9, // s_cbranch_execnz loop
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        ],
        64,
        0,
    );
    let lp = ir::build(&loop_native.code, true, 16).expect("ir::build");
    let latch = (0..lp.blocks.len())
        .find(|&b| lp.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz"))
        .expect("latch");
    let lst = structure::structure(&lp).expect("structure");
    let lio = io::raise(&lp, &loop_native).expect("io::raise");
    let lres = resource::track(&lp, &loop_native.layout, loop_native.stage, Some(&lst)).expect("track");
    super::take_needs();
    let per_lane = lower(&Parts {
        native: &loop_native,
        p: &lp,
        st: &lst,
        io: &lio,
        res: &lres,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    assert!(
        matches!(&per_lane, Err(crate::ShaderError::Unsupported { what, .. }) if *what == super::MASK_ELSEWHERE),
        "expected MASK_ELSEWHERE in loop latch, got {:?}",
        per_lane.err()
    );
    assert_eq!(
        super::branches_around_native(&lst, &super::take_needs()),
        Some(vec![latch])
    );
    let loop_shader = crate::emit::emit(&c, &loop_native, &lp, &lst, &lio, &lres).expect("emit widened loop");
    #[cfg(windows)]
    if let Ok(mut v) = crate::emit::validator::Validator::load(
        crate::emit::validator::Validator::default_path().as_deref(),
    ) {
        let mut copy = loop_shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

#[test]
fn native_wave64_vcc_branch_with_inactive_bits_widens_and_emits_wave_check() {
    let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(64)));
    let native = wave64_cs_program(
        &[
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0005, // s_cbranch_execz +5 -> restore
            0xBEEA_087E, // s_not_b64 vcc, exec (sets bits in !EXEC lanes)
            0xBF86_0003, // s_cbranch_vccz +3 -> restore
            0x7E04_0281, // v_mov_b32 v2, 1
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        ],
        64,
        0,
    );
    let p = ir::build(&native.code, true, 16).expect("ir::build");
    let outer = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_execz"))
        .expect("outer branch");
    let vcc_blk = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_vccz"))
        .expect("vccz branch");
    let st = structure::structure(&p).expect("structure");
    assert!(st.vcc_outside_exec.contains(&vcc_blk));
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    super::take_needs();
    let per_lane = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    assert!(
        matches!(&per_lane, Err(crate::ShaderError::Unsupported { what, .. }) if *what == super::MASK_ELSEWHERE),
        "expected MASK_ELSEWHERE, got {:?}",
        per_lane.err()
    );
    assert_eq!(
        super::branches_around_native(&st, &super::take_needs()),
        Some(vec![outer])
    );

    let c = crate::dxbc::Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    };
    let wave_idx = super::super::bitcode::census::KINDS
        .iter()
        .position(|&k| k == "wave_op")
        .unwrap();
    let shader = super::super::bitcode::census::counting(|| {
        crate::emit::emit(&c, &native, &p, &st, &io, &res).expect("emit widened vcc branch")
    });
    let census = super::super::bitcode::census::take(&shader.dxil).expect("census");
    assert!(
        census.counts[wave_idx] >= 1,
        "widened vcc branch must emit waveAllTrue/waveAnyTrue, got {census:?}"
    );
    #[cfg(windows)]
    if let Ok(mut v) = crate::emit::validator::Validator::load(
        crate::emit::validator::Validator::default_path().as_deref(),
    ) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

#[test]
fn multi_wave_wave64_lds_skips_split_lds_and_wave64_on_wave32_host() {
    let lower_with_wave = |native: &NativeProgram, host_wave: u32, pair_meetings: bool| {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let io = io::raise(&p, native).expect("io::raise");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(host_wave)));
        let parts = Parts {
            native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        };
        if pair_meetings {
            super::with_pair_meetings(|| lower(&parts))
        } else {
            lower(&parts)
        }
    };

    // 1. Full 32 KiB (8192 dwords = HOST_LDS_DWORDS) multi-wave Wave64 compute shader
    //    with console_lanes == false (explicit s_barrier around LDS access).
    let full_lds_native = wave64_cs_program(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3A06_00BF, // v_xor_b32 v3, 63, v0
            0x3406_0682, // v_lshlrev_b32 v3, 2, v3
            0x4A04_0000, // v_add_nc_u32 v2, s0, v0
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0xD8D8_0000,
            0x0400_0003, // ds_read_b32 v4, v3
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_1000,
            0x8002_0401, // buffer_store_dword v4, v1, s[8:11], 0 offen
        ],
        128,
        64, // 64 * 512 = 32768 bytes = 8192 dwords = HOST_LDS_DWORDS
    );

    // On Wave32-only host (even with pair meetings active), multi-wave LDS without
    // console_lanes must not force split_lds + halves/pairs (which would exceed 32 KiB)
    // and must not emit WaveSize(64).
    for pair_meetings in [false, true] {
        let w32 = lower_with_wave(&full_lds_native, 32, pair_meetings)
            .expect("32 KiB multi-wave LDS shader must lower on Wave32 host");
        assert!(!w32.split_lds, "pair_meetings={pair_meetings}: split_lds must stay false");
        assert_ne!(w32.wave_size, Some(64), "pair_meetings={pair_meetings}: never emit WaveSize(64) on Wave32 host");
        assert_eq!(w32.wave_size, None);
        assert_eq!(
            w32.lds_dwords,
            super::HOST_LDS_DWORDS,
            "pair_meetings={pair_meetings}: halves/pairs must not inflate 32 KiB LDS"
        );
    }

    // On RDNA 4 / Wave64 host, multi-wave Wave64 LDS compute shader emits WaveSize(64).
    let w64 = lower_with_wave(&full_lds_native, 64, false)
        .expect("32 KiB multi-wave LDS shader must lower on Wave64 host");
    assert_eq!(w64.wave_size, Some(64));
    assert!(!w64.split_lds);

    // 2. Multi-wave Wave64 LDS shader with divergent LDS access (console_lanes == false):
    //    must still avoid split_lds and WaveSize(64) on Wave32-only host, while emitting
    //    WaveSize(64) on Wave64 host.
    let divergent_lds_native = wave64_cs_program(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3A06_00BF, // v_xor_b32 v3, 63, v0
            0x3406_0682, // v_lshlrev_b32 v3, 2, v3
            0x4A04_0000, // v_add_nc_u32 v2, s0, v0
            0x7E08_0280, // v_mov_b32 v4, 0
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0005, // s_cbranch_execz +5 -> restore
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
            0xD8D8_0000,
            0x0400_0003, // ds_read_b32 v4, v3
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xE070_1000,
            0x8002_0401, // buffer_store_dword v4, v1, s[8:11], 0 offen
        ],
        128,
        1,
    );
    let div_w32 = lower_with_wave(&divergent_lds_native, 32, false)
        .expect("multi-wave divergent LDS without console_lanes lowers on Wave32 host");
    assert!(!div_w32.split_lds);
    assert_eq!(div_w32.wave_size, None);
    let div_w64 = lower_with_wave(&divergent_lds_native, 64, false)
        .expect("multi-wave divergent LDS lowers on Wave64 host");
    assert_eq!(div_w64.wave_size, Some(64));

    // 3. Single-wave (one_wave && s.lds_dwords > 0) behavior stays unchanged on Wave32 hosts.
    let one_wave_lds = wave64_cs_program(
        &[
            0x3402_0082, // v_lshlrev_b32 v1, 2, v0
            0x3A06_00BF, // v_xor_b32 v3, 63, v0
            0x3406_0682, // v_lshlrev_b32 v3, 2, v3
            0x4A04_0000, // v_add_nc_u32 v2, s0, v0
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2
            0xD8D8_0000,
            0x0400_0003, // ds_read_b32 v4, v3
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE070_1000,
            0x8002_0401, // buffer_store_dword v4, v1, s[8:11], 0 offen
        ],
        64,
        1,
    );
    let single_w32 = lower_with_wave(&one_wave_lds, 32, false)
        .expect("single-wave LDS keeps split_lds on Wave32 host");
    assert!(single_w32.split_lds);
    assert_eq!(single_w32.wave_size, Some(32));
    let single_modes = super::super::bitcode::census::barrier_modes(&single_w32.dxil).expect("barrier modes");
    assert!(single_modes.contains(&9), "single-wave split_lds must insert group barriers, got {single_modes:?}");
}

#[test]
fn global_load_cluster_coalesces_contiguous_loads_and_handles_page_cross() {
    use super::super::bitcode::Module;
    use super::super::validator;
    use super::super::{HostShader, USER_MEMORY_BASE};

    // s[0:1] = 0x10_FFF0 (last 16 bytes of page 0x10, then page 0x11),
    // s[2:3] = 0x12_0000 (output page 0x12).
    // Stage 1 (threads 0..16): initialize 16 dwords at s[0:1] + 4 * t.
    // Stage 2 (threads 0..2): compute ptr = s[0:1] + 32 * t, then issue 3
    // consecutive global_load_* (+0 dwordx4, +16 dwordx2, +24 dword), which
    // cluster into a single-page fast path (coalesced dwordx4 + dwordx3) and
    // cross-page slow fallback (thread 0 crosses 0x10->0x11; thread 1 fits in 0x11).
    let words = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0          (v1 = 4 * t)
        0x4A04_0200, // v_add_nc_u32 v2, s0, v1          (v2 = s0 + 4 * t)
        0x7E06_0201, // v_mov_b32 v3, s1                 (v3 = s1)
        0x7E08_02FF,
        0xCAFE_0000, // v_mov_b32 v4, 0xCAFE_0000
        0x4A08_0900, // v_add_nc_u32 v4, v0, v4          (v4 = 0xCAFE_0000 + t)
        0xDC70_8000,
        0x007D_0402, // global_store_dword v[2:3], v4, off
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0xBF8A_0000, // s_barrier
        0x7DA8_0082, // v_cmpx_gt_u32 exec, 2, v0        (keep lanes 0 and 1)
        0x3402_0085, // v_lshlrev_b32 v1, 5, v0          (v1 = 32 * t)
        0x4A04_0200, // v_add_nc_u32 v2, s0, v1          (v2 = s0 + 32 * t)
        0xDC38_8000,
        0x047D_0002, // global_load_dwordx4 v[4:7], v[2:3], off offset:0
        0xDC34_8010,
        0x087D_0002, // global_load_dwordx2 v[8:9], v[2:3], off offset:16
        0xDC30_8018,
        0x0A7D_0002, // global_load_dword v10, v[2:3], off offset:24
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0x4A04_0202, // v_add_nc_u32 v2, s2, v1          (v2 = s2 + 32 * t)
        0x7E06_0203, // v_mov_b32 v3, s3                 (v3 = s3)
        0xDC78_8000,
        0x007D_0402, // global_store_dwordx4 v[2:3], v[4:7], off offset:0
        0xDC74_8010,
        0x007D_0802, // global_store_dwordx2 v[2:3], v[8:9], off offset:16
        0xDC70_8018,
        0x007D_0A02, // global_store_dword v[2:3], v10, off offset:24
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 4,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 4 << 1,
            threads: [16, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    fn inspect_cluster(m: &Module) {
        let has_mask_7 = m
            .call_args("dx.op.rawBufferLoad.f32")
            .any(|args| m.int_value(args[4]) == Some(7));
        assert!(
            has_mask_7,
            "coalesced dwordx4+dwordx2+dword cluster must emit a 3-dword (mask=7) rawBufferLoad"
        );
    }

    INSPECT_OFFSETS.set(Some(inspect_cluster));
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("tracked");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower(&Parts {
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
    .expect("lower");
    assert!(INSPECT_OFFSETS.get().is_none());

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = lowered.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }

    #[cfg(windows)]
    {
        use super::super::host::{Dispatch, Host, Root, View};
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: res.root_indexed_views,
            code_table: lowered.code_table,
            ray_queries: lowered.ray_queries,
        };

        let src_base = 0x0010_FFF0u64;
        let out_base = 0x0012_0000u64;
        let mut directory = vec![0u32; 2 * 0x14];
        directory[2 * 0x10] = 1; // page 0x10 -> view 1
        directory[2 * 0x11] = 2; // page 0x11 -> view 2
        directory[2 * 0x12] = 3; // page 0x12 -> view 3

        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            match (u.root, u.slot, u.dword) {
                (RootType::Constants, 0, 0) => ud[u.index as usize] = src_base as u32,
                (RootType::Constants, 0, 1) => ud[u.index as usize] = (src_base >> 32) as u32,
                (RootType::Constants, 0, 2) => ud[u.index as usize] = out_base as u32,
                (RootType::Constants, 0, 3) => ud[u.index as usize] = (out_base >> 32) as u32,
                (RootType::Other(USER_MEMORY_BASE), _, _) => ud[u.index as usize] = 0,
                _ => {}
            }
        }

        let _one = crate::emit::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut ran = 0;
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![
                            (0, Root::Constants(ud.clone())),
                            (2, Root::View { srv: true, data: directory.clone() }),
                        ],
                        views: &[
                            View::RawUav(1),
                            View::RawUav(16384),
                            View::RawUav(16384),
                            View::RawUav(64),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            let got = &out[3];
            for k in 0..7usize {
                assert_eq!(
                    got[k],
                    0xCAFE_0000 + k as u32,
                    "{label}: cross-page lane 0 dword {k}"
                );
                assert_eq!(
                    got[8 + k],
                    0xCAFE_0008 + k as u32,
                    "{label}: single-page lane 1 dword {k}"
                );
            }
            assert_eq!(got[16], 0, "{label}: inactive lane 2 must stay zero");
            ran += 1;
        }
        assert!(ran >= 1, "expected at least one SM 6.6 device (hardware or WARP)");
    }
}

#[test]
fn smem_memory_load_uses_uniform_handle_and_validates() {
    use super::super::validator;
    use super::super::{SLOT_FAULTS, SLOT_MEMORY};

    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0200, // s_load_dwordx4 s[8:11], s[0:1], 0  (title memory via SGPRs)
        0xFA00_0000,
        0xF408_0102, // s_load_dwordx4 s[4:7], s[4:5], 0   (table UAV descriptor)
        0xFA00_0000,
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x7E00_0208, // v_mov_b32 v0, s8
        0xE070_0000, // buffer_store_dword v0, off, s[4:7], 0
        0x8001_0000,
        S_ENDPGM,
    ];
    let lowered = lower_with(
        &words,
        vec![
            RootParam {
                sgprs: 4,
                ..root(RootType::Constants, 0, 0)
            },
            root(RootType::Table, 4, 1),
        ],
        vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
    )
    .expect("smem load from memory lowers");

    assert_eq!(
        lowered.nonuniform_handles, 0,
        "scalar s_load_dword* from MEMORY must use uniform heap handles"
    );
    assert!(lowered.root_srvs.contains(&SLOT_MEMORY));
    assert!(lowered.root_uavs.contains(&SLOT_FAULTS));
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = lowered.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

#[test]
fn smem_memory_load_divergent_sgpr_keeps_nonuniform_handle() {
    use super::super::validator;
    use super::super::SLOT_MEMORY;

    let layout = || {
        vec![
            RootParam {
                sgprs: 4,
                ..root(RootType::Constants, 0, 0)
            },
            root(RootType::Table, 4, 1),
        ]
    };
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }]
    };

    // Case 1: address produced via v_readfirstlane_b32 from per-lane VGPR arithmetic.
    let readfirstlane_words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0x4A02_0000, // v_add_nc_u32 v1, s0, v0
        0x7E0C_0501, // v_readfirstlane_b32 s6, v1
        0xBE87_0301, // s_mov_b32 s7, s1
        0xF408_0203, // s_load_dwordx4 s[8:11], s[6:7], 0
        0xFA00_0000,
        0xF408_0102, // s_load_dwordx4 s[4:7], s[4:5], 0
        0xFA00_0000,
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x7E00_0208, // v_mov_b32 v0, s8
        0xE070_0000, // buffer_store_dword v0, off, s[4:7], 0
        0x8001_0000,
        S_ENDPGM,
    ];
    let lowered_rfl = lower_with(&readfirstlane_words, layout(), used())
        .expect("v_readfirstlane smem load lowers");
    assert!(lowered_rfl.root_srvs.contains(&SLOT_MEMORY));
    assert!(
        lowered_rfl.nonuniform_handles >= 1,
        "v_readfirstlane-derived s_load_dword* must keep NonUniformIndex = true"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = lowered_rfl.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed (readfirstlane)");
    }

    // Case 2: address joined via a divergent SGPR PHI from a per-lane EXEC branch.
    let divergent_phi_words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_0300, // s_mov_b32 s6, s0
        0x7D88_0081, // v_cmp_gt_u32 vcc_lo, 1, v0
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
        0xBF88_0001, // s_cbranch_execz +1
        0x8006_8406, // s_add_u32 s6, s6, 4
        0xBEFE_030C, // s_mov_b32 exec_lo, s12
        0xBE87_0301, // s_mov_b32 s7, s1
        0xF408_0203, // s_load_dwordx4 s[8:11], s[6:7], 0
        0xFA00_0000,
        0xF408_0102, // s_load_dwordx4 s[4:7], s[4:5], 0
        0xFA00_0000,
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x7E00_0208, // v_mov_b32 v0, s8
        0xE070_0000, // buffer_store_dword v0, off, s[4:7], 0
        0x8001_0000,
        S_ENDPGM,
    ];
    let lowered_phi = lower_with(&divergent_phi_words, layout(), used())
        .expect("divergent phi smem load lowers");
    assert!(lowered_phi.root_srvs.contains(&SLOT_MEMORY));
    assert!(
        lowered_phi.nonuniform_handles >= 1,
        "divergent-PHI s_load_dword* must keep NonUniformIndex = true"
    );
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = lowered_phi.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed (divergent phi)");
    }
}

#[test]
fn multi_wave_readfirstlane_lds_skips_split_lds_and_fits_32kib_on_wave32_host() {
    // Multi-wave (group = 128) Wave64 compute shader using full 32 KiB LDS and a
    // non-waterfall v_readfirstlane_b32: must lower cleanly on Wave32 hosts without
    // forcing split_lds or extra halves/pairs LDS dwords, while Wave64 hosts emit WaveSize(64).
    let native = wave64_cs_program(
        &[
            0x4A02_0000, // v_add_nc_u32 v1, s0, v0
            0x7E0C_0501, // v_readfirstlane_b32 s6, v1
            0x3404_0082, // v_lshlrev_b32 v2, 2, v0
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0004, // s_cbranch_execz +4
            0xD834_0000,
            0x0000_0202, // ds_write_b32 v2, v2
            0xD8D8_0000,
            0x0400_0002, // ds_read_b32 v4, v2
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xBF8A_0000, // s_barrier
            0x7E08_0206, // v_mov_b32 v4, s6
            0xE070_0000,
            0x8002_0400, // buffer_store_dword v4, off, s[8:11], 0
        ],
        128,
        64, // 32 KiB = HOST_LDS_DWORDS
    );
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    assert!(res.waterfall.reads.is_empty());
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };

    {
        let _guard32 = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(32)));
        let w32 = lower(&parts).expect("multi-wave readfirstlane + 32 KiB LDS lowers on Wave32");
        assert!(!w32.split_lds);
        assert_eq!(w32.wave_size, None);
        assert_eq!(w32.lds_dwords, super::HOST_LDS_DWORDS);
    }

    let _guard64 = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(64)));
    let w64 = lower(&parts).expect("multi-wave readfirstlane lowers on Wave64 host");
    assert_eq!(w64.wave_size, Some(64));
}

#[test]
fn vcc_branch_fed_by_s_and_exec_across_scalar_branch_does_not_widen() {
    // Regression test for PR #356 false-positive MASK_ELSEWHERE when VCC is masked
    // with EXEC in a predecessor block (`s_and_b64 vcc, exec, s[0:1]`), followed by a
    // scalar branch (`s_cbranch_scc1`) before `s_cbranch_vccnz` inside an EXEC branch.
    let native = wave64_cs_program(
        &[
            0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
            0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
            0xBF88_0008, // s_cbranch_execz -> restore
            0x87EA_007E, // s_and_b64 vcc, exec, s[0:1]
            0xBF08_9000, // s_cmp_gt_u32 s0, 16
            0xBF85_0001, // s_cbranch_scc1 -> vcc_blk_taken
            0x7E04_0281, // v_mov_b32 v2, 1 (falls through to join with same EXEC)
            // vcc_blk:
            0xBF87_0003, // s_cbranch_vccnz -> skip_store
            0x7E04_0282, // v_mov_b32 v2, 2
            0xE070_0000,
            0x8002_0200, // buffer_store_dword v2, off, s[8:11], 0
            // restore:
            0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        ],
        64,
        0,
    );
    let p = ir::build(&native.code, true, 16).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let vcc_blk = (0..p.blocks.len())
        .find(|&b| p.blocks[b].insts.last().is_some_and(|i| i.name() == "s_cbranch_vccnz"))
        .expect("vccnz branch");
    assert!(
        !st.vcc_outside_exec.contains(&vcc_blk),
        "VCC masked with EXEC in forward predecessor must not be flagged vcc_outside_exec"
    );
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");

    for host_wave in [32, 64] {
        let _guard = HostWaveGuard(super::TEST_HOST_WAVE.replace(Some(host_wave)));
        let _ = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
        .expect("VCC & EXEC across scalar branch must lower without MASK_ELSEWHERE");
    }
}

#[test]
fn lds_bounds_exempts_face_programs_from_clamping() {
    let body = [
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0xD8D8_0000,
        0x0300_0001, // ds_read_b32 v3, v1
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE070_0000,
        0x8002_0300, // buffer_store_dword v3, off, s[8:11], 0
    ];
    let native = pr2_cs_program(false, &body, [64, 1, 1], 1);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let io = io::raise(&p, &native).expect("io::raise");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let select_idx = super::super::bitcode::census::KINDS
        .iter()
        .position(|&k| k == "select")
        .expect("select opcode tracked");

    let count_selects = |program: &str, exempt_override: Option<&str>| {
        let was = super::super::TEST_LDS_BOUNDS_EXEMPT
            .with(|c| c.replace(Some(exempt_override.map(str::to_owned))));
        let lowered = super::super::with_program(program, || {
            super::super::bitcode::census::counting(|| lower(&parts))
        })
        .expect("lower");
        super::super::TEST_LDS_BOUNDS_EXEMPT.with(|c| *c.borrow_mut() = was);
        super::super::bitcode::census::take(&lowered.dxil)
            .expect("census recorded")
            .counts[select_idx]
    };

    assert_eq!(count_selects("38a65783327c30b6", None), 0);
    assert_eq!(count_selects("0123456789abcdef", None), 2);
    assert_eq!(count_selects("38a65783327c30b6", Some("0")), 2);
}

#[test]
fn post_dom_matches_reference_bitset_across_cfgs() {
    fn reference_pdom(succ: &[Vec<usize>]) -> Vec<Vec<bool>> {
        let n = succ.len();
        let mut pdom = vec![vec![true; n]; n];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n).rev() {
                let mut next = vec![false; n];
                next[b] = true;
                if !succ[b].is_empty() {
                    let mut common = vec![true; n];
                    for &s in &succ[b] {
                        for i in 0..n {
                            common[i] &= pdom[s][i];
                        }
                    }
                    for i in 0..n {
                        next[i] |= common[i];
                    }
                }
                if pdom[b] != next {
                    pdom[b] = next;
                    changed = true;
                }
            }
        }
        pdom
    }

    let cfgs: Vec<Vec<Vec<usize>>> = vec![
        // Single exit block
        vec![vec![]],
        // Diamond with early exit
        vec![vec![1, 2], vec![3], vec![], vec![]],
        // Loop with break + back-edge + dead-end loop (nodes 4, 5 have no path to exit)
        vec![vec![1, 4], vec![2, 3], vec![1, 3], vec![], vec![5], vec![4]],
        // Multi-exit with non-trivial post-dominator merge
        vec![vec![1, 2], vec![3, 4], vec![4, 5], vec![6], vec![6], vec![], vec![]],
    ];
    for succ in cfgs {
        let pdom = super::PostDom::new(&succ);
        let expected = reference_pdom(&succ);
        for (node, row) in expected.iter().enumerate() {
            for (cand, &want) in row.iter().enumerate() {
                assert_eq!(
                    pdom.post_dominates(cand, node),
                    want,
                    "cand={cand}, node={node}, succ={succ:?}"
                );
            }
        }
    }
}

#[test]
fn slot_memory_pure_load_reuses_directory_across_fault_branch_and_validates() {
    use super::super::bitcode::census;
    use super::super::validator;
    use super::super::{SLOT_FAULTS, SLOT_MEMORY};

    // Two consecutive scalar MEMORY loads at the same (s0, s1) 40-bit address:
    // each emits a SLOT_MEMORY rawBufferLoad followed by a conditional SLOT_FAULTS
    // rawBufferStore. Marking the SLOT_MEMORY load pure lets CSE reuse the first
    // directory lookup across the intervening fault store branch.
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF400_0200, // s_load_dword s8, s[0:1], 0  (MEMORY lookup #1)
        0xFA00_0000,
        0xF400_0240, // s_load_dword s9, s[0:1], 0  (MEMORY lookup #2, same page)
        0xFA00_0000,
        0xF408_0102, // s_load_dwordx4 s[4:7], s[4:5], 0 (table UAV descriptor)
        0xFA00_0000,
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0x8008_0908, // s_add_u32 s8, s8, s9
        0x7E00_0208, // v_mov_b32 v0, s8
        0xE070_0000, // buffer_store_dword v0, off, s[4:7], 0
        0x8001_0000,
        S_ENDPGM,
    ];
    let lowered = census::counting(|| {
        lower_with(
            &words,
            vec![
                RootParam {
                    sgprs: 4,
                    ..root(RootType::Constants, 0, 0)
                },
                root(RootType::Table, 4, 1),
            ],
            vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
        )
    })
    .expect("consecutive smem MEMORY loads lower");

    assert!(lowered.root_srvs.contains(&SLOT_MEMORY));
    assert!(lowered.root_uavs.contains(&SLOT_FAULTS));
    let c = census::take(&lowered.dxil).expect("census recorded");
    let load_idx = census::KINDS
        .iter()
        .position(|&k| k == "buffer_load")
        .unwrap();
    // 1 reused SLOT_MEMORY directory load + 2 UAV-annotated memory_words data loads = 3
    // (without pure_loads, SLOT_FAULTS breaks CSE and produces 4 buffer_loads).
    assert_eq!(
        c.counts[load_idx], 3,
        "expected SLOT_MEMORY directory load to be reused across SLOT_FAULTS branch, got {:?}",
        c.counts
    );
    #[cfg(windows)]
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = lowered.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
}

#[test]
fn raw_srv_cse_in_lowered_shader_preserves_lds_write_and_invalidates_on_uav_store() {
    use super::super::bitcode::census;
    use super::super::validator;

    let layout = || {
        vec![
            RootParam {
                sgprs: 2,
                ..root(RootType::Constants, 0, 0)
            },
            root(RootType::Table, 2, 1),
        ]
    };
    let used = || {
        vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 4,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 1,
            },
        ]
    };
    let load_idx = census::KINDS
        .iter()
        .position(|&k| k == "buffer_load")
        .unwrap();

    // Case 1: LDS write/read between two identical RawBuffer SRV loads -> CSE reuses the SRV load.
    let lds_between = [
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0101, // s_load_dwordx4 s[4:7], s[2:3], 0   (SRV descriptor)
        0xFA00_0000,
        0xF408_0201, // s_load_dwordx4 s[8:11], s[2:3], 16 (UAV descriptor)
        0xFA00_0000,
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0xE030_0000, // buffer_load_dword v1, off, s[4:7], 0
        0x8001_0100,
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0xD834_0000, // ds_write_b32 v0, v1
        0x0000_0100,
        0xD8D8_0000, // ds_read_b32 v2, v0
        0x0200_0000,
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0xE030_0000, // buffer_load_dword v3, off, s[4:7], 0
        0x8001_0300,
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0x4A02_0602, // v_add_nc_u32 v1, v2, v3
        0xE070_0000, // buffer_store_dword v1, off, s[8:11], 0
        0x8002_0100,
        S_ENDPGM,
    ];
    let lowered_lds =
        census::counting(|| lower_with(&lds_between, layout(), used())).expect("LDS case lowers");
    let c_lds = census::take(&lowered_lds.dxil).expect("census recorded");
    assert_eq!(
        c_lds.counts[load_idx], 1,
        "RawBuffer SRV load must be reused across LDS store/load, got {:?}",
        c_lds.counts
    );

    // Case 2: UAV buffer_store_dword between two identical RawBuffer SRV loads -> must NOT reuse.
    let uav_between = [
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0101, // s_load_dwordx4 s[4:7], s[2:3], 0   (SRV descriptor)
        0xFA00_0000,
        0xF408_0201, // s_load_dwordx4 s[8:11], s[2:3], 16 (UAV descriptor)
        0xFA00_0000,
        0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        0xE030_0000, // buffer_load_dword v1, off, s[4:7], 0
        0x8001_0100,
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0xE070_0000, // buffer_store_dword v1, off, s[8:11], 0
        0x8002_0100,
        0xE030_0000, // buffer_load_dword v3, off, s[4:7], 0
        0x8001_0300,
        0xBF8C_0F70, // s_waitcnt vmcnt(0)
        0xE070_0004, // buffer_store_dword v3, off, s[8:11], 0 offset:4
        0x8002_0300,
        S_ENDPGM,
    ];
    let lowered_uav =
        census::counting(|| lower_with(&uav_between, layout(), used())).expect("UAV case lowers");
    let c_uav = census::take(&lowered_uav.dxil).expect("census recorded");
    assert_eq!(
        c_uav.counts[load_idx], 2,
        "UAV buffer_store_dword must strictly invalidate RawBuffer SRV CSE, got {:?}",
        c_uav.counts
    );

    #[cfg(windows)]
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy1 = lowered_lds.dxil.clone();
        v.validate(&mut copy1).expect("DXIL validation failed (LDS case)");
        let mut copy2 = lowered_uav.dxil.clone();
        v.validate(&mut copy2).expect("DXIL validation failed (UAV case)");
    }
}
