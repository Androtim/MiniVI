//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures).

pub mod hooks;
pub mod mips;
pub mod prompts;
pub mod settings;
pub mod sgd5;
pub mod subrender;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Checked offsets for the button prompt hook.
    pub key_prompts: prompts::HookOffsets,
}

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    key_prompts: prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
    },
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

const EARLY_PIPELINES_B99F: &str = include_str!("early_pipelines/b99f876b74d4a77f.txt");

/// Returns built-in early / frequently used pipeline keys for the matching
/// executable build (`blake3_hex`), or `""` for unknown builds.
pub fn early_pipelines(blake3_hex: &str) -> &'static str {
    if blake3_hex
        .get(..16)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("b99f876b74d4a77f"))
    {
        EARLY_PIPELINES_B99F
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn early_pipelines_list_is_clean_sorted_and_deduplicated() {
        let raw = early_pipelines(KNOWN_BUILDS[0].blake3);
        assert!(!raw.is_empty());
        let mut seen = HashSet::new();
        let mut prev: Option<&str> = None;
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            assert_eq!(trimmed.len(), 32, "expected 32 hex chars: {trimmed}");
            assert!(
                trimmed.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "non-lowercase-hex pipeline key: {trimmed}"
            );
            assert!(seen.insert(trimmed), "duplicate pipeline key: {trimmed}");
            if let Some(p) = prev {
                assert!(p < trimmed, "pipeline keys not strictly sorted: {p} >= {trimmed}");
            }
            prev = Some(trimmed);
        }
        assert!(seen.len() >= 3500, "unexpectedly few early pipeline keys: {}", seen.len());
        assert_eq!(early_pipelines("0000000000000000"), "");
    }
}
