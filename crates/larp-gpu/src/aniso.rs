//! `LARP_ANISO`: anisotropic filtering for the samplers the title makes in its
//! sampler heaps (`CreateSampler` and `CreateSamplerX`, through
//! `crate::mip_bias::adjust`), off unless set.
//!
//! A number from 2 to 16 (`LARP_ANISO=16`): samplers that already filter
//! anisotropically get at least that many samples, and samplers that filter
//! linearly on all three (minification, magnification and between mips:
//! trilinear) become anisotropic with that many. Kept as the title made
//! them: comparison and minimum/maximum samplers, samplers without a mip
//! range (no mip filter, or `min_lod >= max_lod`: the interface, lookup
//! tables), and samplers with any point filter (pixel-exact reads, and
//! point-mip ones: D3D12's anisotropic filter blends between mips). Static
//! samplers in root signatures (the shaders' immediate samplers) are not
//! touched: they are part of a pipeline's description.
//!
//! The mip bias (`crate::mip_bias`) sharpens a texture seen face on; seen at
//! a grazing angle (the ground, a wall along the view) a trilinear sampler
//! still blurs it, as it picks one mip for the longest side of the pixel's
//! footprint. Anisotropic filtering takes several samples along that side.
//!
//! One INFO line says the level at the first sampler; one more, with what
//! became of the samplers and the title's own anisotropy, at the upscaler's
//! line a minute after its first dispatch ([`summarise_now`]).

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// The environment variable name.
pub(crate) const SWITCH: &str = "LARP_ANISO";

/// `D3D12_FILTER_ANISOTROPIC`: anisotropic minification and magnification,
/// linear between mips.
const ANISOTROPIC: i32 = 0x55;
/// The filter's anisotropic bit and its three linear bits (mip, magnification,
/// minification).
const ANISO_BIT: i32 = 0x40;
const LINEAR_ALL: i32 = 0x15;

/// The level `LARP_ANISO` names: 0 off (unset, unreadable, 0 or 1), else 2 to
/// 16.
fn parse(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).map_or(0, |n| if n < 2 { 0 } else { n.min(16) })
}

fn level() -> u32 {
    static LEVEL: OnceLock<u32> = OnceLock::new();
    *LEVEL.get_or_init(|| parse(std::env::var(SWITCH).ok().as_deref()))
}

/// What became of one sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// Trilinear, made anisotropic.
    Upgraded,
    /// Anisotropic with fewer samples, raised.
    Raised,
    /// Anisotropic with as many or more already.
    Enough,
    /// Comparison or minimum/maximum.
    Reduction,
    /// No mip range.
    FlatLod,
    /// A point filter somewhere.
    Point,
}

/// `desc` at anisotropy `level`, or as it was when it is one of the kinds
/// kept.
fn apply(mut desc: D3D12_SAMPLER_DESC, level: u32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let filter = desc.Filter.0;
    let verdict = if (filter >> 7) & 3 != 0 {
        Verdict::Reduction
    } else if desc.MinLOD >= desc.MaxLOD {
        Verdict::FlatLod
    } else if filter & ANISO_BIT != 0 {
        if desc.MaxAnisotropy >= level {
            Verdict::Enough
        } else {
            desc.MaxAnisotropy = level;
            Verdict::Raised
        }
    } else if filter & LINEAR_ALL == LINEAR_ALL {
        desc.Filter = D3D12_FILTER(ANISOTROPIC);
        desc.MaxAnisotropy = level;
        Verdict::Upgraded
    } else {
        Verdict::Point
    };
    (desc, verdict)
}

#[derive(Default)]
struct Stats {
    total: u64,
    /// Upgraded, raised, enough, reduction, flat LOD, point.
    verdicts: [u64; 6],
    /// The title's own anisotropy of its anisotropic samplers: 1, 2, 3-4,
    /// 5-8, 9-16.
    own: [u64; 5],
}

impl Stats {
    fn add(&mut self, own: &D3D12_SAMPLER_DESC, verdict: Verdict) {
        self.total += 1;
        let at = match verdict {
            Verdict::Upgraded => 0,
            Verdict::Raised => 1,
            Verdict::Enough => 2,
            Verdict::Reduction => 3,
            Verdict::FlatLod => 4,
            Verdict::Point => 5,
        };
        self.verdicts[at] += 1;
        if matches!(verdict, Verdict::Raised | Verdict::Enough) {
            let bucket = match own.MaxAnisotropy {
                0 | 1 => 0,
                2 => 1,
                3 | 4 => 2,
                5..=8 => 3,
                _ => 4,
            };
            self.own[bucket] += 1;
        }
    }

    fn summary(&self, level: u32) -> String {
        let v = self.verdicts;
        let o = self.own;
        format!(
            "LARP_ANISO: {level}x; {} samplers: made anisotropic (were trilinear) {}, raised {}, enough already {}, kept: \
             comparison or min/max {}, no mip range {}, a point filter {}; the title's own anisotropy of its anisotropic \
             ones 1: {}, 2: {}, 3-4: {}, 5-8: {}, 9-16: {}",
            self.total, v[0], v[1], v[2], v[3], v[4], v[5], o[0], o[1], o[2], o[3], o[4]
        )
    }
}

fn stats() -> &'static Mutex<Stats> {
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    STATS.get_or_init(Mutex::default)
}

static ANNOUNCED: AtomicBool = AtomicBool::new(false);
static SUMMARISED: AtomicBool = AtomicBool::new(false);

/// The sampler the title made, at the switch's anisotropy. Off (the default):
/// `desc` as it came, at the cost of one `OnceLock` read.
pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    let level = level();
    if level == 0 {
        return desc;
    }
    let (out, verdict) = apply(desc, level);
    if !ANNOUNCED.swap(true, Relaxed) {
        tracing::info!(
            "LARP_ANISO: {level}x anisotropic filtering on the title's trilinear and anisotropic heap samplers"
        );
    }
    if !SUMMARISED.load(Relaxed) {
        stats().lock().unwrap_or_else(|e| e.into_inner()).add(&desc, verdict);
    }
    out
}

/// The summary, once, where the switch is set and a sampler was made
/// (`crate::dlss` asks a minute after the upscaler's first dispatch).
pub(crate) fn summarise_now() {
    let level = level();
    if level == 0 || SUMMARISED.swap(true, Relaxed) {
        return;
    }
    let line = {
        let stats = stats().lock().unwrap_or_else(|e| e.into_inner());
        (stats.total > 0).then(|| stats.summary(level))
    };
    if let Some(line) = line {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(filter: i32, aniso: u32, min_lod: f32, max_lod: f32) -> D3D12_SAMPLER_DESC {
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER(filter),
            MaxAnisotropy: aniso,
            MinLOD: min_lod,
            MaxLOD: max_lod,
            ..Default::default()
        }
    }

    #[test]
    fn the_level_is_2_to_16_or_off() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("")), 0);
        assert_eq!(parse(Some("1")), 0);
        assert_eq!(parse(Some("8")), 8);
        assert_eq!(parse(Some(" 16 ")), 16);
        assert_eq!(parse(Some("64")), 16);
        assert_eq!(parse(Some("on")), 0);
    }

    #[test]
    fn trilinear_becomes_anisotropic_and_fewer_samples_are_raised() {
        let (d, v) = apply(desc(0x15, 1, 0.0, 15.0), 16);
        assert_eq!((d.Filter.0, d.MaxAnisotropy, v), (ANISOTROPIC, 16, Verdict::Upgraded));
        let (d, v) = apply(desc(0x55, 4, 0.0, 15.0), 16);
        assert_eq!((d.Filter.0, d.MaxAnisotropy, v), (0x55, 16, Verdict::Raised));
        let (d, v) = apply(desc(0x55, 16, 0.0, 15.0), 8);
        assert_eq!((d.Filter.0, d.MaxAnisotropy, v), (0x55, 16, Verdict::Enough));
    }

    #[test]
    fn exact_reads_comparisons_and_flat_ranges_are_kept() {
        // Point anywhere: min-mag-mip point, bilinear with point mips, point
        // magnification.
        for filter in [0x00, 0x14, 0x11, 0x05] {
            let before = desc(filter, 1, 0.0, 15.0);
            let (d, v) = apply(before, 16);
            assert_eq!((d.Filter.0, d.MaxAnisotropy, v), (filter, 1, Verdict::Point), "{filter:#x}");
        }
        // Comparison (shadow maps) and minimum/maximum, trilinear and
        // anisotropic.
        for filter in [0x95, 0xd5, 0x115, 0x195, 0x1d5] {
            let (d, v) = apply(desc(filter, 1, 0.0, 15.0), 16);
            assert_eq!((d.Filter.0, v), (filter, Verdict::Reduction), "{filter:#x}");
        }
        // No mip range: the interface's samplers.
        let (d, v) = apply(desc(0x15, 1, 0.0, 0.0), 16);
        assert_eq!((d.Filter.0, d.MaxAnisotropy, v), (0x15, 1, Verdict::FlatLod));
    }

    #[test]
    fn the_summary_counts_each_kind_and_the_titles_own_anisotropy() {
        let mut s = Stats::default();
        for (filter, aniso) in [(0x15, 1), (0x55, 4), (0x55, 16), (0x95, 1), (0x00, 1)] {
            let d = desc(filter, aniso, 0.0, 15.0);
            s.add(&d, apply(d, 16).1);
        }
        let line = s.summary(16);
        assert!(line.contains("5 samplers"), "{line}");
        assert!(line.contains("made anisotropic (were trilinear) 1, raised 1, enough already 1"), "{line}");
        assert!(line.contains("comparison or min/max 1, no mip range 0, a point filter 1"), "{line}");
        assert!(line.contains("3-4: 1, 5-8: 0, 9-16: 1"), "{line}");
    }
}
