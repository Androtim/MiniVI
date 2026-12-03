//! Ensures card-compare passes run in their own `ExecuteCommandLists` call
//! (`ReTerryDavis/ReVIctory` PR #19, GPL-3.0).
//!
//! Card compares bind card copies as root SRVs (`COMMON` -> SRV implicit
//! promotion); keeping `check` in the same call as earlier `CopyBufferRegion`
//! uploads leaves those buffers promoted to `COPY_DEST`, which only decays at a
//! call boundary (D3D12 debug layer ID 538 / RDNA2 TDR).

/// Index of `check` inside `lists` when it must begin its own
/// `ExecuteCommandLists` call.
pub(super) fn card_check_cut<T: PartialEq>(lists: &[Option<T>], check: Option<&T>) -> Option<usize> {
    let check = check?;
    lists.iter().position(|l| l.as_ref() == Some(check)).filter(|&at| at > 0)
}

/// Appends the `check` boundary to `cuts` if needed and keeps `cuts` sorted
/// without duplicates.
pub(super) fn push_card_check_cut<T: PartialEq>(cuts: &mut Vec<usize>, lists: &[Option<T>], check: Option<&T>) {
    if let Some(at) = card_check_cut(lists, check)
        && !cuts.contains(&at)
    {
        cuts.push(at);
        cuts.sort_unstable();
    }
}

/// Splits `lists` so `check`, when preceded by other lists, runs in its own
/// `ExecuteCommandLists` call.
pub(super) fn split_groups_before_check<'a, T: PartialEq>(
    lists: &'a [Option<T>],
    check: Option<&T>,
) -> Vec<&'a [Option<T>]> {
    match card_check_cut(lists, check) {
        Some(at) => vec![&lists[..at], &lists[at..]],
        None => vec![lists],
    }
}

#[cfg(test)]
mod tests {
    use super::{push_card_check_cut, split_groups_before_check};

    #[test]
    fn cuts_before_card_check_when_preceded_by_other_lists() {
        let lists = vec![Some(1u32), Some(2), Some(99)];
        let mut cuts = vec![1];
        push_card_check_cut(&mut cuts, &lists, Some(&99));
        assert_eq!(cuts, vec![1, 2]);

        // Dedup if already cut there.
        push_card_check_cut(&mut cuts, &lists, Some(&99));
        assert_eq!(cuts, vec![1, 2]);

        // Uncut synchronous groups split cleanly before `check`.
        assert_eq!(
            split_groups_before_check(&lists, Some(&99)),
            vec![&lists[..2], &lists[2..]]
        );
    }

    #[test]
    fn skips_cut_when_check_is_absent_or_first() {
        let solo = vec![Some(99u32)];
        let mut cuts = Vec::new();
        push_card_check_cut(&mut cuts, &solo, Some(&99));
        assert!(cuts.is_empty());
        assert_eq!(split_groups_before_check(&solo, Some(&99)), vec![&solo[..]]);

        let lists = vec![Some(1u32), Some(2)];
        push_card_check_cut(&mut cuts, &lists, None);
        assert!(cuts.is_empty());
        assert_eq!(split_groups_before_check(&lists, None), vec![&lists[..]]);
    }
}
