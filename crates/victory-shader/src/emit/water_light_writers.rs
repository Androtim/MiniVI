//! Every active lane in the water's tiled volumetric light compute kernels
//! stores the wave-uniform froxel column instead of gating on a single selected
//! lane mask (`VICTORY_WATER_ALL_WRITE=0`: leave untouched).
//!
//! On 32-lane hosts, selecting a single lane mask by the tile's max depth can
//! evaluate empty in a subgroup and leave lit water tiles dark. Replacing each
//! `s_and_saveexec_b64 sD, sM` with `s_mov_b64 sD, exec` inside the three write
//! guards ensures every lane in the active slab loop writes the same wave-sum
//! column to its texel coordinate.

use crate::native::{HwStage, NativeProgram};

pub(super) const TILED: [u8; 16] = [0x24, 0x12, 0x6c, 0x14, 0xdc, 0x76, 0x19, 0xb0, 0x82, 0xef, 0x57, 0x12, 0x96, 0x03, 0x88, 0x90];
pub(super) const LOCAL_LIGHTS: [u8; 16] =
    [0x70, 0x99, 0xa5, 0x7f, 0xde, 0xd1, 0x42, 0x61, 0x3b, 0x44, 0xf4, 0x10, 0x46, 0x3d, 0x6b, 0xe6];

/// `(byte_offset, expected_word, replacement_word)`: `s_and_saveexec_b64 sD, sM`
/// becomes `s_mov_b64 sD, exec`.
const TILED_SITES: [(usize, u32, u32); 3] =
    [(0x2da4, 0xBE86_2406, 0xBE86_047E), (0x31c0, 0xBE98_2400, 0xBE98_047E), (0x3644, 0xBE98_2400, 0xBE98_047E)];
const LOCAL_SITES: [(usize, u32, u32); 3] =
    [(0x4d20, 0xBE86_244A, 0xBE86_047E), (0x5128, 0xBE98_244A, 0xBE98_047E), (0x55a8, 0xBE98_244A, 0xBE98_047E)];

pub(super) fn on() -> bool {
    std::env::var_os("VICTORY_WATER_ALL_WRITE").is_none_or(|v| v != "0")
}

/// Patches `native` if its digest, stage, length, and instruction words match
/// either tiled water-lighting kernel; leaves all other programs untouched.
pub(super) fn rewrite(digest: &[u8; 16], native: &mut NativeProgram) -> bool {
    let (sites, len) = match *digest {
        TILED => (&TILED_SITES, 14528),
        LOCAL_LIGHTS => (&LOCAL_SITES, 22592),
        _ => return false,
    };
    if native.stage != HwStage::Cs || !native.wave64 || native.code.len() != len {
        return false;
    }
    let word = |code: &[u8], at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    if sites.iter().any(|&(at, was, _)| word(&native.code, at) != was) {
        return false;
    }
    for &(at, _, now) in sites {
        native.code[at..at + 4].copy_from_slice(&now.to_le_bytes());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(len: usize, sites: &[(usize, u32, u32)]) -> NativeProgram {
        let mut code = vec![0xaa; len];
        for &(at, was, _) in sites {
            code[at..at + 4].copy_from_slice(&was.to_le_bytes());
        }
        NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 32,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 0, threads: [8, 8, 1] }),
            code,
        }
    }

    #[test]
    fn rewrites_known_tiled_water_light_programs_and_skips_mismatches() {
        for (digest, len, sites) in [(TILED, 14528, &TILED_SITES), (LOCAL_LIGHTS, 22592, &LOCAL_SITES)] {
            let mut p = program(len, sites);
            assert!(rewrite(&digest, &mut p));
            for &(at, _, now) in sites {
                assert_eq!(&p.code[at..at + 4], &now.to_le_bytes());
            }
            // Mismatched words after patching or wrong length must return false.
            assert!(!rewrite(&digest, &mut p));
            let mut short = program(len - 4, &[]);
            assert!(!rewrite(&digest, &mut short));
        }
        let mut other = program(14528, &TILED_SITES);
        assert!(!rewrite(&[0u8; 16], &mut other));
    }
}
