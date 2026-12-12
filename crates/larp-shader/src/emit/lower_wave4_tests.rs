use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

fn s_load_dwordx4_off(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
    [
        (0x3D << 26) | (0x02 << 18) | (u32::from(dst) << 6) | (u32::from(base) >> 1),
        (125 << 25) | (byte_off & 0x001F_FFFF),
    ]
}

fn s_load_dwordx4_reg(dst: u8, base: u8, soff: u8) -> [u32; 2] {
    [
        (0x3D << 26) | (0x02 << 18) | (u32::from(dst) << 6) | (u32::from(base) >> 1),
        u32::from(soff) << 25,
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

#[test]
fn static_table_slot_uses_preshifted_entry_base() {
    #[derive(Clone, Copy)]
    enum Extra {
        None,
        Unaligned16,
        Dynamic,
    }
    let run = |extra: Extra| -> super::Lowered {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4_off(8, 4, 32));
        words.extend_from_slice(&s_load_dwordx4_off(12, 4, 64));
        words.push(vop1(0x001, 1, 0));
        words.push(vop1(0x001, 2, 1));
        words.extend_from_slice(&buffer_store_dword(1, 8, 0));
        words.extend_from_slice(&buffer_store_dword(2, 12, 4));
        match extra {
            Extra::None => {}
            Extra::Unaligned16 => {
                words.extend_from_slice(&s_load_dwordx4_off(16, 4, 16));
                words.extend_from_slice(&buffer_store_dword(1, 16, 8));
            }
            Extra::Dynamic => {
                words.extend_from_slice(&s_load_dwordx4_reg(16, 4, 3));
                words.extend_from_slice(&buffer_store_dword(1, 16, 8));
            }
        }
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
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
        let st = structure::structure(&p).expect("st");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("res");
        let io = io::raise(&p, &native).expect("io");
        let parts = super::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        };
        super::lower(&parts).expect("lower")
    };

    let static_only = run(Extra::None);
    let with_unaligned = run(Extra::Unaligned16);
    let with_dyn = run(Extra::Dynamic);
    assert!(!static_only.dxil.is_empty());
    assert!(!with_unaligned.dxil.is_empty());
    assert!(!with_dyn.dxil.is_empty());
    assert_eq!(static_only.entry_base_lshr5, 1);
    assert_eq!(static_only.shared_base_offsets, vec![4, 8]);
    assert_eq!(static_only.table_lshr5, 1);
    assert_eq!(with_unaligned.entry_base_lshr5, 1);
    assert_eq!(with_unaligned.shared_base_offsets, vec![4, 8]);
    assert!(with_unaligned.table_lshr5 > 1);
    assert_eq!(with_dyn.entry_base_lshr5, 1);
    assert_eq!(with_dyn.shared_base_offsets, vec![4, 8]);
    assert!(with_dyn.table_lshr5 > 1);
}

#[test]
fn host_native_f16_env_and_resolution_matrix() {
    use super::{parse_host_native_f16_env, resolve_host_native_f16};
    for off in ["0", "false", "FALSE", "off", "Off", "no", " 0 "] {
        assert_eq!(parse_host_native_f16_env(Some(off)), Some(false), "{off:?}");
    }
    for on in ["1", "true", "TRUE", "on", "On", "yes", " 1 "] {
        assert_eq!(parse_host_native_f16_env(Some(on)), Some(true), "{on:?}");
    }
    for auto in [None, Some(""), Some("auto"), Some("2")] {
        assert_eq!(parse_host_native_f16_env(auto), None, "{auto:?}");
    }
    assert!(resolve_host_native_f16(true, true, false, None));
    assert!(!resolve_host_native_f16(true, false, false, None));
    assert!(!resolve_host_native_f16(true, true, true, None));
    assert!(!resolve_host_native_f16(false, true, false, None));
    assert!(!resolve_host_native_f16(true, true, false, Some(false)));
    assert!(resolve_host_native_f16(true, false, false, Some(true)));
    assert!(!resolve_host_native_f16(true, true, true, Some(true)));
    assert!(!resolve_host_native_f16(false, true, false, Some(true)));
}
