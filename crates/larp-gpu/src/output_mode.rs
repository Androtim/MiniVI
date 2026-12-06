//! The output mode and the sizes of the display planes composited into it
//! are independent. In particular a 1080p scene can carry a 4K UI plane.
use std::sync::OnceLock;

type Size = (u32, u32);
static SELECTED: OnceLock<Size> = OnceLock::new();

/// Set at launch only; the title's resolution setting requires a restart.
pub fn set_present_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = SELECTED.set((width, height));
    }
}

pub(crate) fn for_planes(scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    resolve(SELECTED.get().copied(), scene, overlays)
}

fn resolve(selected: Option<Size>, scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    selected.unwrap_or_else(|| overlays.fold(scene, |(w, h), (x, y)| (w.max(x), h.max(y))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menus_gameplay_and_hud_toggles_do_not_resize_an_explicit_output() {
        let hd = (1920, 1080);
        let uhd = (3840, 2160);
        for output in [hd, (2560, 1440), uhd] {
            for (scene, planes) in [(uhd, &[][..]), (hd, &[uhd][..]), (hd, &[][..])] {
                assert_eq!(resolve(Some(output), scene, planes.iter().copied()), output);
            }
        }
    }

    #[test]
    fn without_a_mode_the_title_still_sizes_the_display_with_all_its_planes() {
        assert_eq!(resolve(None, (1280, 720), [].into_iter()), (1280, 720));
        assert_eq!(resolve(None, (1920, 1080), [(3840, 2160)].into_iter()), (3840, 2160));
        assert_eq!(resolve(None, (1920, 1200), [(2560, 1080)].into_iter()), (2560, 1200));
    }
}
