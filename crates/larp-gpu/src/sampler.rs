//! Samplers as the host describes them, from the console's sampler
//! description (`CreateSamplerX`), which names the hardware's sampler
//! fields. (Immediate samplers in shader code come decoded with the
//! translation.)

use windows::Win32::Graphics::Direct3D12::*;

/// The fields both forms share.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fields {
    /// Point 0, bilinear 1, anisotropic point 2, anisotropic bilinear 3.
    mag: u32,
    min: u32,
    /// None 0, point 1, linear 2.
    mip: u32,
    /// Plain 0, minimum 1, maximum 2.
    mode: u32,
    /// Host address modes.
    address: [u32; 3],
    anisotropy: u32,
    /// Host comparison function.
    compare: u32,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    border: [f32; 4],
}

impl Fields {
    fn host(&self) -> D3D12_SAMPLER_DESC {
        let linear = |f: u32| u32::from(f == 1 || f == 3);
        // Anisotropic point with one tap reads one texel: a point sampler. As an anisotropic one
        // the host would smooth it (vodka v0.9.0 951d0324e, from larp-more-better).
        let one_tap = self.mag == 2 && self.min == 2 && self.anisotropy <= 1;
        let aniso = !one_tap && (self.mag >= 2 || self.min >= 2);
        // The console compares when the instruction says so, with the
        // sampler's function; the host needs a comparison sampler for that.
        // A sampler given a real test (less ... greater-or-equal) is one;
        // never, always and none are plain samplers.
        const LESS: u32 = 2;
        const GREATER_EQUAL: u32 = 7;
        let compares = (LESS..=GREATER_EQUAL).contains(&self.compare);
        let reduction = match self.mode {
            1 => 2,
            2 => 3,
            _ => u32::from(compares),
        };
        let filter = if aniso {
            0x55
        } else {
            linear(self.min) << 4 | linear(self.mag) << 2 | u32::from(self.mip == 2)
        };
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER((reduction << 7 | filter) as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(self.address[0] as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(self.address[1] as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(self.address[2] as i32),
            // Tequila 94e3ef8: leave LARP_MIP_BIAS to the shared host policy.
            MipLODBias: self.bias,
            MaxAnisotropy: if aniso {
                self.anisotropy.clamp(1, 16)
            } else {
                1
            },
            ComparisonFunc: D3D12_COMPARISON_FUNC(self.compare.max(1) as i32),
            BorderColor: self.border,
            MinLOD: self.min_lod,
            // Without a mip filter the console samples mip 0 only.
            MaxLOD: if self.mip == 0 {
                self.min_lod
            } else {
                self.max_lod
            },
        }
    }
}

/// The console's sampler description (27 words): flags, magnification,
/// minification, mip and depth filters, filter mode, three address modes,
/// minimum and maximum LOD, LOD bias, secondary bias, anisotropy, its bias
/// and threshold, comparison, border color, then tuning words.
pub(crate) fn console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let f = |i: usize| f32::from_bits(words[i]);
    Fields {
        mag: words[1],
        min: words[2],
        mip: words[3],
        mode: words[5],
        address: [words[6], words[7], words[8]],
        min_lod: f(9),
        max_lod: f(10),
        bias: level_bias(f(11), f(12), upscaler_bias()),
        anisotropy: words[13],
        compare: words[16],
        border: [f(17), f(18), f(19), f(20)],
    }
    .host()
}

/// What becomes of the bias the title sets for its upscaler: the second LOD
/// bias word of its samplers (word 12), with `LARP_SECONDARY_MIP_BIAS`
/// (vodka v0.9.0-rc.3 f5377c8e3, v0.9.0 951d0324e).
///
/// The title leaves the primary bias (word 11) at 0 and writes
/// `log2(render / output) - 1` into word 12 of its material samplers, for
/// every upscaler, its own included: the curve of `LARP_MIP_BIAS=auto`
/// ([`takes_upscaler_bias`]). Its samplers for post-processing carry 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpscalerBias {
    /// Word 12 as the title gives it (`1`, `on`, `sharp`, and unset).
    Sharp,
    /// One level softer and never above 0, `log2(render / output)`: fine
    /// repeating textures shimmer less (`soft`).
    Soft,
    /// Word 12 left out (`0`, `off`).
    Off,
}

impl UpscalerBias {
    fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("soft") => Self::Soft,
            Some("off" | "0" | "false" | "no") => Self::Off,
            _ => Self::Sharp,
        }
    }

    /// What this mode makes of word 12, within the console field's signed
    /// 1.4 range. Only a negative value is the upscaler's: a positive one is
    /// a sampler's own blur and is added whole unless off.
    fn of(self, secondary: f32) -> f32 {
        let given = if secondary.is_finite() { secondary } else { 0.0 };
        let taken = match self {
            Self::Off => return 0.0,
            // Before the clamp, so that Ultra Performance (-2.585) gives log2(1/3) and not -1.
            Self::Soft if given < 0.0 => (given + 1.0).min(0.0),
            Self::Sharp | Self::Soft => given,
        };
        taken.clamp(-2.0, 31.0 / 16.0)
    }

    /// Whether this mode takes an upscaler bias from `words`.
    fn takes(self, words: &[u32; 27]) -> bool {
        let secondary = f32::from_bits(words[12]);
        self != Self::Off && secondary.is_finite() && secondary < 0.0
    }
}

/// The mode for this run, read and said once, at the first sampler.
fn upscaler_bias() -> UpscalerBias {
    static MODE: std::sync::OnceLock<UpscalerBias> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = UpscalerBias::parse(std::env::var("LARP_SECONDARY_MIP_BIAS").ok().as_deref());
        tracing::info!(?mode, "samplers: the title's own bias for its upscaler (LARP_SECONDARY_MIP_BIAS)");
        mode
    })
}

/// Whether [`console`] gives the sampler of `words` the title's upscaler
/// bias: `LARP_MIP_BIAS=auto` then adds no second one.
pub(crate) fn takes_upscaler_bias(words: &[u32; 27]) -> bool {
    upscaler_bias().takes(words)
}

/// The LOD bias of a console sampler: `primary`, plus what `mode` makes of
/// `secondary` (held to its field's range, -2 to 31/16). A value that is
/// not finite counts as 0; a primary alone passes as it is (-0 kept); the
/// sum is held to D3D12's range.
fn level_bias(primary: f32, secondary: f32, mode: UpscalerBias) -> f32 {
    let primary = if primary.is_finite() { primary } else { 0.0 };
    let secondary = mode.of(secondary);
    let sum = if secondary == 0.0 { primary } else { primary + secondary };
    sum.clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX)
}

#[cfg(test)]
mod tests {
    use super::{D3D12_FILTER_ANISOTROPIC, D3D12_MIP_LOD_BIAS_MAX, D3D12_MIP_LOD_BIAS_MIN, UpscalerBias, console, level_bias};

    /// Primary and secondary add; the secondary is held to -2..=1.9375
    /// first and the sum to D3D12's -16..=15.99; a value not finite
    /// counts as 0; -0 alone stays -0.
    #[test]
    fn the_secondary_bias_adds_to_the_primary_within_both_ranges() {
        assert_eq!((D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX), (-16.0, 15.99));
        for (primary, secondary, expected) in [
            (0.0f32, -1.5f32, -1.5f32),
            (-0.25, -2.0, -2.25),
            (1.0, 3.0, 2.9375),
            (-1.0, -5.0, -3.0),
            (-0.0, -0.0, -0.0),
            (f32::NAN, -4.0, -2.0),
            (0.5, f32::INFINITY, 0.5),
            (f32::NEG_INFINITY, f32::NAN, 0.0),
            (15.0, 1.0, 15.99),
            (-15.0, -2.0, -16.0),
        ] {
            assert_eq!(level_bias(primary, secondary, UpscalerBias::Sharp).to_bits(), expected.to_bits(), "{primary} {secondary}");
        }
    }

    /// With the switch off the secondary bias is not read: the primary
    /// passes as before (a value not finite still counts as 0).
    #[test]
    fn with_the_switch_off_the_primary_passes_alone() {
        for (primary, expected) in [(0.0f32, 0.0f32), (-0.0, -0.0), (-0.25, -0.25), (f32::NAN, 0.0)] {
            assert_eq!(level_bias(primary, -1.5, UpscalerBias::Off).to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn soft_is_one_level_above_the_titles_and_never_sharpens_less_than_nothing() {
        for (given, soft) in [(-1.585f32, -0.585f32), (-1.0, 0.0), (-0.5, 0.0), (-2.585, -1.585), (0.0, 0.0), (0.75, 0.75)] {
            assert!((UpscalerBias::Soft.of(given) - soft).abs() < 1e-6, "{given}");
        }
    }

    #[test]
    fn the_switch_names_its_three_modes() {
        for (value, mode) in [
            (None, UpscalerBias::Sharp),
            (Some("1"), UpscalerBias::Sharp),
            (Some("sharp"), UpscalerBias::Sharp),
            (Some(" Soft "), UpscalerBias::Soft),
            (Some("0"), UpscalerBias::Off),
            (Some("off"), UpscalerBias::Off),
        ] {
            assert_eq!(UpscalerBias::parse(value), mode, "{value:?}");
        }
        let mut words = [0; 27];
        for (bias, taken) in [(-1.585f32, true), (0.0, false), (0.5, false), (f32::NAN, false)] {
            words[12] = bias.to_bits();
            assert_eq!(UpscalerBias::Sharp.takes(&words), taken, "{bias}");
            assert!(!UpscalerBias::Off.takes(&words));
        }
    }

    #[test]
    fn anisotropic_point_with_one_tap_is_a_point_sampler() {
        let mut words = [0; 27];
        words[10] = 8.0f32.to_bits();
        let filter = |words: &[u32; 27]| {
            let made = console(words);
            (made.Filter.0, made.MaxAnisotropy)
        };
        for (filters, taps, expected) in [
            ([2, 2, 1], 1, (0, 1)),
            ([2, 2, 0], 0, (0, 1)),
            ([2, 2, 2], 1, (1, 1)),
            ([2, 2, 1], 2, (D3D12_FILTER_ANISOTROPIC.0, 2)),
            ([3, 3, 2], 1, (D3D12_FILTER_ANISOTROPIC.0, 1)),
            ([2, 3, 2], 1, (D3D12_FILTER_ANISOTROPIC.0, 1)),
        ] {
            words[1..=3].copy_from_slice(&filters);
            words[13] = taps;
            assert_eq!(filter(&words), expected, "{filters:?} {taps}");
        }
    }

    #[test]
    fn console_passes_title_bias_to_the_shared_policy_unchanged() {
        let mut words = [0; 27];
        words[10] = 8.0f32.to_bits();
        for filters in [[1, 1, 2], [3, 3, 2], [0, 0, 1], [1, 1, 0]] {
            words[1..=3].copy_from_slice(&filters);
            for bias in [-1.5f32, -0.0, 0.5] {
                words[11] = bias.to_bits();
                assert_eq!(console(&words).MipLODBias.to_bits(), words[11]);
            }
        }
    }
}
