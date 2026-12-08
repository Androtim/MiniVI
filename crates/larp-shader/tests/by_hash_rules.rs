//! The rules by hash of single programs, read from their data files as
//! `emit::by_hash` reads them (`include!`).
//!
//! Here, not in `src/emit/by_hash.rs`: that file is among the translator's
//! sources (`larp_shader::sources`), and a test added to it would change the
//! key of every kept translation. The data files are not.

/// The names the entries of `WHOLE` give their rule by (`by_hash::Rule`,
/// which is the crate's own).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    WaveWide,
    LanePairs,
    ConsoleBranches,
    WaveWideMade,
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("../src/emit/by_hash/whole.rs");
const STRIPPED_GONE: &[u64] = include!("../src/emit/by_hash/stripped_gone.rs");

/// The tiled shadow programs of see-through casters: on a host of 32-lane
/// waves, in lane pairs before any other form (their stripped form, the two
/// host waves exchanging, stands as 16 x 16-pixel stair steps on NVIDIA), and
/// never in their stripped form. `by_hash::rule_of` is `WHOLE`'s first entry
/// for the hash.
#[test]
fn see_through_tiled_shadows_are_lane_pairs() {
    let programs: [(u64, &str); 3] = [
        (0xab54_55fc_6abb_804f, "CS_ShadowRenderTiledCascadesAlpha"),
        (0x31d7_0320_7b51_549a, "CS_ShadowRenderTiledMiscAlpha"),
        (0x1d44_a723_bdeb_bf27, "CS_ShadowRenderTiledMiscHairAlpha"),
    ];
    for (hash, name) in programs {
        let rule = WHOLE.iter().find(|e| e.0 == hash).map(|e| e.1);
        assert_eq!(rule, Some(Rule::LanePairs), "{name} ({hash:016x})");
        assert!(
            STRIPPED_GONE.contains(&hash),
            "{name} ({hash:016x}): its stripped form is not gone"
        );
    }
}
