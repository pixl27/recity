//! The output mode and the sizes of the display planes composited into it
//! are independent. In particular a 1080p scene can carry a 4K UI plane.
use std::sync::OnceLock;

type Size = (u32, u32);
static SELECTED: OnceLock<Size> = OnceLock::new();
static MAX_IMPLICIT: OnceLock<Size> = OnceLock::new();

/// Set at launch only; the title's resolution setting requires a restart.
pub fn set_present_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = SELECTED.set((width, height));
    }
}

/// Caps implicit swapchain sizing (used when no explicit resolution was requested)
/// so a high-res UI overlay plane does not inflate a default Series S swapchain to 4K.
pub fn set_default_present_cap(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = MAX_IMPLICIT.set((width, height));
    }
}

/// The overscan (`LARP_OVERSCAN`): pixels the title renders past each side
/// of the output chosen, in whole groups of 8, at most 512; 0 unless set.
/// The title is given an output that much wider (its camera then sees that
/// much more on each side at the same height, as on a wider screen) and
/// only the middle of its picture is shown: Frame Warp turns the picture
/// into rendered pixels instead of the edge it had nothing past
/// (`crate::framewarp`). Read once: the output size is set at the start.
pub fn overscan() -> u32 {
    static PIXELS: OnceLock<u32> = OnceLock::new();
    *PIXELS.get_or_init(|| {
        std::env::var("LARP_OVERSCAN")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(0, |px| px.min(512) / 8 * 8)
    })
}

/// The output the title is given for the output `size` chosen: wider by
/// the overscan on each side, for a 16:9 size; any other as it is.
pub fn rendered_size(size: Size) -> Size {
    rendered_with(size, overscan())
}

fn rendered_with((w, h): Size, pad: u32) -> Size {
    if pad == 0 || w == 0 || u64::from(w) * 9 != u64::from(h) * 16 {
        return (w, h);
    }
    (w + 2 * pad, h)
}

/// The output chosen for the title's `size`: undoes [`rendered_size`].
pub fn chosen_size(size: Size) -> Size {
    chosen_with(size, overscan())
}

fn chosen_with(size: Size, pad: u32) -> Size {
    let (w, h) = size;
    if pad == 0 || w <= 2 * pad {
        return size;
    }
    let narrow = (w - 2 * pad, h);
    if rendered_with(narrow, pad) == size { narrow } else { size }
}

/// The part of the title's picture width that is shown, under the overscan
/// of the output chosen at the start; none without one.
pub(crate) fn overscan_part() -> Option<f64> {
    let size = SELECTED.get().copied()?;
    let wide = rendered_size(size);
    (wide != size).then(|| f64::from(size.0) / f64::from(wide.0))
}

/// For the title's output `size`: the factor on the upscaler's scale that
/// renders as many pixels as for the output chosen, where `size` is that
/// output overscanned (the square root of the part shown); 1 for any other.
pub(crate) fn same_pixels_scale(size: Size) -> f64 {
    same_pixels_with(size, overscan())
}

fn same_pixels_with(size: Size, pad: u32) -> f64 {
    let chosen = chosen_with(size, pad);
    if chosen == size || size.0 == 0 {
        return 1.0;
    }
    (f64::from(chosen.0) / f64::from(size.0)).sqrt()
}

/// For the scene plane (`plane`, its size) drawn over a target of `size`:
/// the part of its width shown (the target's width over the plane's), where
/// the plane is the overscanned picture of that target; 0 for any other.
pub(crate) fn shown_part(plane: [u64; 2], size: [u32; 2]) -> f32 {
    shown_part_with(plane, size, overscan())
}

fn shown_part_with(plane: [u64; 2], size: [u32; 2], pad: u32) -> f32 {
    let wide = rendered_with((size[0], size[1]), pad);
    if pad == 0 || wide == (size[0], size[1]) || plane != [u64::from(wide.0), u64::from(wide.1)] {
        return 0.0;
    }
    size[0] as f32 / wide.0 as f32
}

pub(crate) fn for_planes(scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    resolve(SELECTED.get().copied(), MAX_IMPLICIT.get().copied(), scene, overlays)
}

fn resolve(selected: Option<Size>, cap: Option<Size>, scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    selected.unwrap_or_else(|| {
        let (w, h) = overlays.fold(scene, |(w, h), (x, y)| (w.max(x), h.max(y)));
        match cap {
            Some((cw, ch)) => (w.min(cw), h.min(ch)),
            None => (w, h),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_overscan_widens_a_16_9_output_and_shows_its_middle() {
        assert_eq!(rendered_with((1920, 1080), 144), (2208, 1080));
        assert_eq!(rendered_with((1920, 1080), 0), (1920, 1080));
        // Not 16:9: left alone.
        assert_eq!(rendered_with((3440, 1440), 144), (3440, 1440));
        let part = shown_part_with([2208, 1080], [1920, 1080], 144);
        assert!((part - 1920.0 / 2208.0).abs() < 1e-6);
        // The middle starts on a whole texel: 144 of 2208.
        assert!((((0.0 - 0.5) * part + 0.5) * 2208.0 - 144.0).abs() < 1e-3);
        assert_eq!(shown_part_with([1920, 1080], [1920, 1080], 144), 0.0);
        assert_eq!(shown_part_with([2208, 1080], [1920, 1080], 0), 0.0);
        assert_eq!(shown_part_with([3840, 2160], [1920, 1080], 144), 0.0);
    }

    #[test]
    fn the_overscanned_output_renders_as_many_pixels_as_the_one_chosen() {
        assert_eq!(chosen_with((2208, 1080), 144), (1920, 1080));
        assert_eq!(chosen_with((3440, 1440), 144), (3440, 1440));
        assert_eq!(same_pixels_with((1920, 1080), 144), 1.0);
        assert_eq!(same_pixels_with((2208, 1080), 0), 1.0);
        // DLSS Quality (2/3) on 1920x1080 renders 1280x720; on 2208x1080
        // with the factor, each side on the title's 16-line grid: 1376x672.
        let scale = 2.0 / 3.0 * same_pixels_with((2208, 1080), 144);
        let side = |output: f64| ((output * scale / 16.0 + 0.5).floor() * 16.0) as u32;
        let (w, h) = (side(2208.0), side(1080.0));
        assert_eq!((w, h), (1376, 672));
        let ratio = f64::from(w * h) / f64::from(1280 * 720);
        assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
    }

    #[test]
    fn menus_gameplay_and_hud_toggles_do_not_resize_an_explicit_output() {
        let hd = (1920, 1080);
        let uhd = (3840, 2160);
        for output in [hd, (2560, 1440), (3840, 1200), uhd] {
            for (scene, planes) in [(uhd, &[][..]), (hd, &[uhd][..]), (hd, &[][..]), (output, &[uhd][..])] {
                assert_eq!(resolve(Some(output), None, scene, planes.iter().copied()), output);
            }
        }
    }

    #[test]
    fn without_a_mode_the_title_still_sizes_the_display_with_all_its_planes() {
        assert_eq!(resolve(None, None, (1280, 720), [].into_iter()), (1280, 720));
        assert_eq!(resolve(None, None, (1920, 1080), [(3840, 2160)].into_iter()), (3840, 2160));
        assert_eq!(resolve(None, None, (1920, 1200), [(2560, 1080)].into_iter()), (2560, 1200));
    }

    #[test]
    fn series_s_default_cap_prevents_4k_ui_overlay_from_inflating_swapchain_but_preserves_explicit_mode() {
        let cap = Some((1920, 1080));
        assert_eq!(resolve(None, cap, (1920, 1080), [(3840, 2160)].into_iter()), (1920, 1080));
        assert_eq!(resolve(None, cap, (1280, 720), [].into_iter()), (1280, 720));
        assert_eq!(resolve(Some((2560, 1440)), cap, (2560, 1440), [(3840, 2160)].into_iter()), (2560, 1440));
    }
}
