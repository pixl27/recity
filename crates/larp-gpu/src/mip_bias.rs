//! `LARP_MIP_BIAS`: an opt-in texture LOD bias added to the samplers the title
//! makes (`CreateSampler` and `CreateSamplerX`), off by default. Unset or
//! empty: the title's own bias, the descriptor untouched.
//!
//! - `auto`: NVIDIA's advice for DLSS (Programming Guide 3.5, `DlssMipLevelBias
//!   = NativeBias + log2(render width / display width) - 1.0`): the title's
//!   bias plus `log2(ratio) - 1`, only while an upscaler (DLSS/FSR) is active
//!   (else nothing). At 720 to 1080, 1440, 2160: -1.585, -2.0, -2.585.
//! - `auto-soft`: `log2(ratio)` only (the guide's bound when `auto` flickers;
//!   Intel's XeSS / AMD FSR formula): -0.585, -1.0, -1.585.
//! - a number (`-1.5`, `0.5`): that offset. `0` changes nothing and still
//!   logs the summary below: the diagnostic alone.
//!
//! The offset is added to the title's incoming `desc.MipLODBias` (so it stacks
//! on top of any in-game `manual_mip_bias` or title upscaler bias already
//! written into the descriptor) and the sum is clamped to the D3D12 range.
//! Kept as the title made them: comparison samplers, minimum and maximum
//! reduction samplers, samplers whose LOD range is flat (no mip filter, or
//! `min_lod >= max_lod`), and point samplers (point minification and
//! magnification, not anisotropic).
//!
//! Timing: `auto` and `auto-soft` read the active render/display ratio at the
//! moment `host::make` builds the sampler (`dlss::reset_hooked`,
//! `dlss::resetting`, `dlss::render_size` and `dlss::dispatch` populate the
//! ratio). Samplers created before the ratio is known receive offset `0.0`
//! until recreated; static samplers in root signatures (the shaders'
//! immediate samplers) are not touched. One INFO line logs the mode; once,
//! after 30 s or 256 samplers (or at the upscaler's line a minute after its
//! first dispatch, [`summarise_now`]), a second logs the histogram of incoming
//! title biases and changed/kept counts, after which the enabled path is
//! lock-free.
//!
//! The title's own global mip bias (the f32 its upscaler code sets,
//! `larp_game::hooks` `MipCounts::mip_bias`) is said once a minute after the
//! first upscaler dispatch with the render/display ratio ([`title_bias_line`]),
//! whatever the switch: whether the title already biases for the render scale.
//!
//! From vodka v0.7.0 (ad61e457; first in 7bb21547, larpcity/larp #2018,
//! Tequila 94e3ef8), GPL-3.0 as this program. Changed here: a comparison
//! sampler is one whose filter compares (D3D12 reads `ComparisonFunc` for no
//! other, and a title description may leave it 0); the summary can be asked
//! for ([`summarise_now`]); the title's global bias line.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The environment variable name.
pub(crate) const SWITCH: &str = "LARP_MIP_BIAS";

/// Samplers seen after which the summary is logged (or [`SUMMARY_AFTER`]).
const SUMMARY_SAMPLERS: u64 = 256;
const SUMMARY_AFTER: Duration = Duration::from_secs(30);
/// The most an offset can be (the D3D12 range's size).
const MAX_OFFSET: f32 = 16.0;

/// The scene's width over the display's width while DLSS/FSR is active, as f32
/// bits (`0`: upscaler off or unknown). Updated by `crate::dlss` via [`set_scale`].
static RENDER_RATIO: AtomicU32 = AtomicU32::new(0);
/// Set once the one-time histogram summary has been logged so steady-state
/// sampler creation never touches the stats mutex.
static SUMMARISED: AtomicBool = AtomicBool::new(false);
/// The title's global mip bias (an f32 in its mapped image), as an address;
/// 0 where this build has none known ([`title_bias_at`]).
static TITLE_BIAS_AT: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Off,
    Auto,
    AutoSoft,
    Offset(f32),
}

/// The mode a value names; anything unreadable is off.
pub(crate) fn parse(value: &str) -> Mode {
    let value = value.trim();
    if value.eq_ignore_ascii_case("auto") {
        return Mode::Auto;
    }
    if value.eq_ignore_ascii_case("auto-soft") {
        return Mode::AutoSoft;
    }
    match value.parse::<f32>() {
        Ok(v) if v.is_finite() => Mode::Offset(v.clamp(-MAX_OFFSET, MAX_OFFSET)),
        _ => Mode::Off,
    }
}

/// The mode configured by `LARP_MIP_BIAS` at startup.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| std::env::var(SWITCH).map_or(Mode::Off, |v| parse(&v)))
}

/// Updates the render-to-display width ratio used by `LARP_MIP_BIAS=auto`
/// and `auto-soft`. Pass `Some(render_width / display_width)` while an
/// upscaler is active, or `None` when off.
pub(crate) fn set_scale(ratio: Option<f32>) {
    let bits = ratio.filter(|r| r.is_finite() && *r > 0.0).map_or(0, f32::to_bits);
    RENDER_RATIO.store(bits, Relaxed);
}

fn render_ratio() -> Option<f32> {
    let bits = RENDER_RATIO.load(Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}

fn describe(mode: Mode) -> String {
    match mode {
        Mode::Off => "off, the title's own bias".into(),
        Mode::Auto => "auto, log2(render/display) - 1 with upscaler on, else 0".into(),
        Mode::AutoSoft => "auto-soft, log2(render/display) with upscaler on, else 0".into(),
        Mode::Offset(v) => format!("offset {v:+.3}"),
    }
}

/// The offset to add for `mode`, given the scene's width over the display's
/// (`None`: upscaler off). Always finite.
pub(crate) fn offset(mode: Mode, ratio: Option<f32>) -> f32 {
    let log = |ratio: Option<f32>| ratio.filter(|r| r.is_finite() && *r > 0.0).map(f32::log2);
    let v = match mode {
        Mode::Off => 0.0,
        Mode::Auto => log(ratio).map_or(0.0, |l| l - 1.0),
        Mode::AutoSoft => log(ratio).unwrap_or(0.0),
        Mode::Offset(v) => v,
    };
    if v.is_finite() {
        v.clamp(-MAX_OFFSET, MAX_OFFSET)
    } else {
        0.0
    }
}

/// [`offset`] for one sampler. `biased`: it already has the title's upscaler
/// bias (`crate::sampler::takes_upscaler_bias`), which `auto` and `auto-soft`
/// would add a second time (vodka v0.9.0 951d0324e).
fn offset_beside(mode: Mode, ratio: Option<f32>, biased: bool) -> f32 {
    match mode {
        Mode::Auto | Mode::AutoSoft if biased => 0.0,
        _ => offset(mode, ratio),
    }
}

/// What became of one sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Changed,
    /// The offset was 0 or the sum clamped back to the same bias.
    Same,
    Comparison,
    Reduction,
    FlatLod,
    Point,
}

/// `desc` with `offset` added to its bias, or as it was when it is one of the
/// kinds kept. A comparison sampler is one whose filter's reduction compares
/// (`D3D12_FILTER_REDUCTION_TYPE_COMPARISON`); its `ComparisonFunc` is read
/// for no other filter.
fn apply(mut desc: D3D12_SAMPLER_DESC, offset: f32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let filter = desc.Filter.0;
    let reduction = (filter >> 7) & 3;
    let verdict = if reduction == 1 {
        Verdict::Comparison
    } else if reduction != 0 {
        Verdict::Reduction
    } else if desc.MinLOD >= desc.MaxLOD {
        Verdict::FlatLod
    } else if filter & 0x40 == 0 && filter & 0x14 == 0 {
        Verdict::Point
    } else if offset == 0.0 {
        Verdict::Same
    } else {
        let bias = if desc.MipLODBias.is_nan() { 0.0 } else { desc.MipLODBias };
        let new = (bias + offset).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
        if new == desc.MipLODBias {
            Verdict::Same
        } else {
            desc.MipLODBias = new;
            Verdict::Changed
        }
    };
    (desc, verdict)
}

/// Bucket edges of the title's own biases (upper bounds, the last open).
const EDGES: [f32; 6] = [-1.0, -0.5, -0.01, 0.01, 0.5, 1.0];
const LABELS: [&str; 7] = ["<-1", "-1..-0.5", "-0.5..0", "0", "0..0.5", "0.5..1", ">1"];

#[derive(Default)]
struct Stats {
    first: Option<Instant>,
    announced: bool,
    summarised: bool,
    total: u64,
    buckets: [u64; 7],
    changed: u64,
    same: u64,
    kept: [u64; 4],
}

impl Stats {
    fn add(&mut self, own: f32, verdict: Verdict) {
        self.total += 1;
        let own = if own.is_nan() { 0.0 } else { own };
        self.buckets[EDGES.iter().position(|&e| own < e).unwrap_or(EDGES.len())] += 1;
        match verdict {
            Verdict::Changed => self.changed += 1,
            Verdict::Same => self.same += 1,
            Verdict::Comparison => self.kept[0] += 1,
            Verdict::Reduction => self.kept[1] += 1,
            Verdict::FlatLod => self.kept[2] += 1,
            Verdict::Point => self.kept[3] += 1,
        }
    }

    fn summary(&self) -> String {
        let hist = LABELS
            .iter()
            .zip(self.buckets)
            .map(|(l, n)| format!("{l}: {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "LARP_MIP_BIAS: {} samplers; the title's own biases {hist}; changed {}, unchanged by the sum {}, kept: comparison {}, min/max {}, flat LOD range {}, point {}",
            self.total, self.changed, self.same, self.kept[0], self.kept[1], self.kept[2], self.kept[3]
        )
    }

    /// One sampler the title made (its own bias `own`, what became of it)
    /// at `now`: the INFO lines it calls for, the mode's at the first and
    /// the summary once.
    fn note(&mut self, mode: Mode, ratio: Option<f32>, own: f32, verdict: Verdict, now: Instant) -> [Option<String>; 2] {
        let first = *self.first.get_or_insert(now);
        let mut lines = [None, None];
        if !self.announced {
            self.announced = true;
            lines[0] = Some(format!(
                "LARP_MIP_BIAS: {}; offset now {:+.3} (render/display {})",
                describe(mode),
                offset(mode, ratio),
                ratio.map_or("n/a, upscaler off".to_string(), |r| format!("{r:.3}"))
            ));
        }
        self.add(own, verdict);
        if !self.summarised && (self.total >= SUMMARY_SAMPLERS || now.saturating_duration_since(first) >= SUMMARY_AFTER) {
            self.summarised = true;
            lines[1] = Some(self.summary());
        }
        lines
    }

    /// The summary, if it is not said yet and a sampler was noted.
    fn flush(&mut self) -> Option<String> {
        if self.summarised || self.total == 0 {
            return None;
        }
        self.summarised = true;
        Some(self.summary())
    }
}

fn stats() -> &'static Mutex<Stats> {
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    STATS.get_or_init(Mutex::default)
}

pub(crate) fn adjust_console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    adjust_beside(crate::sampler::console(words), || crate::sampler::takes_upscaler_bias(words))
}

/// The sampler the title made, with the switch's offset on its bias. Off (the
/// default): `desc` as it came, at the cost of one `OnceLock` read.
pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    adjust_beside(desc, || false)
}

/// [`adjust`], with whether `desc` already has the title's upscaler bias.
fn adjust_beside(desc: D3D12_SAMPLER_DESC, biased: impl FnOnce() -> bool) -> D3D12_SAMPLER_DESC {
    // `LARP_ANISO` first: the bias below reads the filter it leaves.
    let desc = crate::aniso::adjust(desc);
    let mode = mode();
    if mode == Mode::Off {
        return desc;
    }
    let ratio = render_ratio();
    let (out, verdict) = apply(desc, offset_beside(mode, ratio, biased()));
    if SUMMARISED.load(Relaxed) {
        return out;
    }
    let lines = {
        let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
        let lines = stats.note(mode, ratio, desc.MipLODBias, verdict, Instant::now());
        if stats.summarised {
            SUMMARISED.store(true, Relaxed);
        }
        lines
    };
    for line in lines.into_iter().flatten() {
        tracing::info!("{line}");
    }
    out
}

/// The summary now, where the switch is set and it was not said yet (the
/// title may make fewer than [`SUMMARY_SAMPLERS`] samplers, none after
/// [`SUMMARY_AFTER`]).
pub(crate) fn summarise_now() {
    if mode() == Mode::Off || SUMMARISED.load(Relaxed) {
        return;
    }
    let line = {
        let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
        let line = stats.flush();
        if stats.summarised {
            SUMMARISED.store(true, Relaxed);
        }
        line
    };
    if let Some(line) = line {
        tracing::info!("{line}");
    }
}

/// The title's global mip bias is the f32 at `at`, an address in its mapped
/// image (`apps/larp`, from `larp_game::hooks` `MipCounts::mip_bias`).
pub(crate) fn title_bias_at(at: usize) {
    TITLE_BIAS_AT.store(at, Relaxed);
}

/// The title's global mip bias now, where this build's address is known.
fn title_bias() -> Option<f32> {
    let at = TITLE_BIAS_AT.load(Relaxed);
    // SAFETY: an f32 global of the title's image (`title_bias_at`), mapped
    // for as long as the title runs.
    (at != 0).then(|| unsafe { std::ptr::read_volatile(at as *const f32) })
}

/// The line on the title's own global bias (`bias`, `None` unknown) against
/// the render/display ratio of an upscaler dispatch `render` wide for an
/// output `display` wide, and what `LARP_MIP_BIAS` (`mode`, the ratio it
/// holds `held`) adds.
fn title_bias_text(bias: Option<f32>, render: u32, display: u32, mode: Mode, held: Option<f32>) -> String {
    let bias = bias.map_or("unknown for this build".to_owned(), |b| format!("{b:+.3}"));
    let ratio = (render > 0 && display > 0).then(|| render as f32 / display as f32);
    let guide = ratio.map_or("n/a".to_owned(), |r| {
        let l = r.log2();
        format!("{r:.4} ({render}/{display}): log2 {l:+.3}, NVIDIA's DLSS bias log2 - 1 = {:+.3}", l - 1.0)
    });
    format!(
        "mip bias: the title's global sampler mip bias {bias}; render/display {guide}; LARP_MIP_BIAS {}, offset now {:+.3}",
        describe(mode),
        offset(mode, held)
    )
}

/// The line on the title's own global bias, for an upscaler dispatch
/// `render` wide for an output `display` wide (`crate::dlss` says it once,
/// a minute after the first dispatch).
pub(crate) fn title_bias_line(render: u32, display: u32) -> String {
    title_bias_text(title_bias(), render, display, mode(), render_ratio())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(words: impl FnOnce(&mut [u32; 27])) -> D3D12_SAMPLER_DESC {
        let mut w = [0u32; 27];
        w[1] = 1; // bilinear
        w[2] = 1;
        w[3] = 2; // linear mips
        w[10] = 1000.0f32.to_bits();
        words(&mut w);
        crate::sampler::console(&w)
    }

    /// A description in the host's layout, as the title hands
    /// `CreateSampler`: trilinear, LOD 0..1000.
    fn host(filter: i32, func: i32, bias: f32) -> D3D12_SAMPLER_DESC {
        D3D12_SAMPLER_DESC {
            Filter: D3D12_FILTER(filter),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            MipLODBias: bias,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D12_COMPARISON_FUNC(func),
            BorderColor: [0.0; 4],
            MinLOD: 0.0,
            MaxLOD: 1000.0,
        }
    }

    #[test]
    fn the_switch_parses() {
        assert_eq!(parse(""), Mode::Off);
        assert_eq!(parse("nonsense"), Mode::Off);
        assert_eq!(parse("NaN"), Mode::Off);
        assert_eq!(parse("inf"), Mode::Off);
        assert_eq!(parse(" auto "), Mode::Auto);
        assert_eq!(parse("AUTO-SOFT"), Mode::AutoSoft);
        assert_eq!(parse("-1.5"), Mode::Offset(-1.5));
        assert_eq!(parse("0.5"), Mode::Offset(0.5));
        assert_eq!(parse("-99"), Mode::Offset(-MAX_OFFSET));
        assert_eq!(parse("99"), Mode::Offset(MAX_OFFSET));
    }

    /// `0` is a mode, not off: the summary is said, nothing is changed.
    #[test]
    fn zero_is_the_diagnostic_alone() {
        assert_eq!(parse("0"), Mode::Offset(0.0));
        assert_ne!(parse("0"), Mode::Off);
        assert_eq!(offset(parse("0"), Some(1280.0 / 1920.0)), 0.0);
        for d in [
            desc(|w| w[11] = (-0.75f32).to_bits()),
            desc(|w| (w[1], w[2], w[13]) = (3, 3, 16)),
            host(0x15, 0, 0.5),
        ] {
            let (out, v) = apply(d, offset(parse("0"), Some(0.5)));
            assert_eq!(v, Verdict::Same);
            assert_eq!(format!("{out:?}"), format!("{d:?}"));
        }
    }

    #[test]
    fn the_offsets_follow_the_guide() {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-3;
        let r = |render: f32, display: f32| Some(render / display);
        // log2(2/3) = -0.58496, log2(1/2) = -1, log2(1/3) = -1.58496.
        assert!(close(offset(Mode::Auto, r(720.0, 1080.0)), -1.585));
        assert!(close(offset(Mode::Auto, r(1280.0, 1920.0)), -1.585));
        assert!(close(offset(Mode::Auto, r(720.0, 1440.0)), -2.0));
        assert!(close(offset(Mode::Auto, r(720.0, 2160.0)), -2.585));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1080.0)), -0.585));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 1440.0)), -1.0));
        assert!(close(offset(Mode::AutoSoft, r(720.0, 2160.0)), -1.585));
        // Native (DLAA): auto still lowers by one, auto-soft by nothing.
        assert_eq!(offset(Mode::Auto, r(1920.0, 1920.0)), -1.0);
        assert_eq!(offset(Mode::AutoSoft, r(1920.0, 1920.0)), 0.0);
        // Without upscaler, or an unusable ratio: nothing.
        for ratio in [None, Some(0.0), Some(-1.0), Some(f32::NAN), Some(f32::INFINITY)] {
            assert_eq!(offset(Mode::Auto, ratio), 0.0, "{ratio:?}");
            assert_eq!(offset(Mode::AutoSoft, ratio), 0.0, "{ratio:?}");
        }
        // A number whatever the upscaler, clamped to 16.
        assert_eq!(offset(Mode::Offset(0.5), None), 0.5);
        assert_eq!(offset(Mode::Offset(-1.5), Some(0.5)), -1.5);
        assert_eq!(offset(Mode::Offset(-40.0), None), -16.0);
        assert_eq!(offset(Mode::Offset(f32::NAN), None), 0.0);
        assert_eq!(offset(Mode::Off, r(720.0, 1080.0)), 0.0);
        // A ratio so small its log is past the range: clamped too
        // (log2(2^-20) - 1 = -21).
        assert_eq!(offset(Mode::Auto, Some(2f32.powi(-20))), -16.0);
    }

    #[test]
    fn the_curve_is_not_added_to_the_titles_own_and_a_number_is() {
        let ratio = Some(0.5);
        for mode in [Mode::Auto, Mode::AutoSoft] {
            assert_eq!(offset_beside(mode, ratio, true), 0.0, "{mode:?}");
            assert_eq!(offset_beside(mode, ratio, false), offset(mode, ratio), "{mode:?}");
        }
        for biased in [false, true] {
            assert_eq!(offset_beside(Mode::Offset(0.5), ratio, biased), 0.5);
            assert_eq!(offset_beside(Mode::Off, ratio, biased), 0.0);
        }
    }

    #[test]
    fn the_offset_adds_to_the_titles_bias_and_clamps() {
        let own = desc(|w| w[11] = (-0.5f32).to_bits());
        let (d, v) = apply(own, -1.5);
        assert_eq!((d.MipLODBias, v), (-2.0, Verdict::Changed));
        // Everything else is as it was.
        let mut back = d;
        back.MipLODBias = own.MipLODBias;
        assert_eq!(format!("{back:?}"), format!("{own:?}"));
        let (d, _) = apply(own, -100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MIN);
        assert_eq!(D3D12_MIP_LOD_BIAS_MIN, -16.0);
        let (d, _) = apply(own, 100.0);
        assert_eq!(d.MipLODBias, D3D12_MIP_LOD_BIAS_MAX);
        assert_eq!(D3D12_MIP_LOD_BIAS_MAX, 15.99);
        let (d, v) = apply(own, 0.0);
        assert_eq!((d.MipLODBias, v), (-0.5, Verdict::Same));
        // A bias already at the end the offset pushes towards stays.
        let at_min = desc(|w| w[11] = (-16.0f32).to_bits());
        assert_eq!(apply(at_min, -1.0).1, Verdict::Same);
        // A positive bias of the title's: 0.25 - 1.585 = -1.335.
        let (d, _) = apply(desc(|w| w[11] = 0.25f32.to_bits()), -1.585);
        assert!((d.MipLODBias - -1.335).abs() < 1e-6);
        // A bias that is not a number counts as 0.
        let (d, v) = apply(desc(|w| w[11] = f32::NAN.to_bits()), -1.0);
        assert_eq!((d.MipLODBias, v), (-1.0, Verdict::Changed));
    }

    #[test]
    fn the_kinds_kept_keep_the_titles_bias() {
        let bias = 0.25f32.to_bits();
        let kept = |d: D3D12_SAMPLER_DESC, why: Verdict| {
            let (out, v) = apply(d, -2.0);
            assert_eq!(v, why);
            assert_eq!(out.MipLODBias, 0.25);
            assert_eq!(format!("{out:?}"), format!("{d:?}"));
        };
        // Comparison (LESS..GREATER_EQUAL), minimum, maximum.
        kept(desc(|w| (w[11], w[16]) = (bias, 4)), Verdict::Comparison);
        kept(desc(|w| (w[11], w[5]) = (bias, 1)), Verdict::Reduction);
        kept(desc(|w| (w[11], w[5]) = (bias, 2)), Verdict::Reduction);
        // No mip filter (max = min), or min >= max given.
        kept(desc(|w| (w[11], w[3]) = (bias, 0)), Verdict::FlatLod);
        kept(desc(|w| (w[11], w[9], w[10]) = (bias, 3.0f32.to_bits(), 3.0f32.to_bits())), Verdict::FlatLod);
        kept(desc(|w| (w[11], w[9], w[10]) = (bias, 4.0f32.to_bits(), 2.0f32.to_bits())), Verdict::FlatLod);
        // Point minification and magnification, whatever the mip filter.
        kept(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 0)), Verdict::Point);
        kept(desc(|w| (w[11], w[1], w[2], w[3]) = (bias, 0, 0, 1)), Verdict::Point);
        // Point magnification alone, or anisotropic, are biased.
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2]) = (bias, 0, 1)), -2.0).1, Verdict::Changed);
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2]) = (bias, 1, 0)), -2.0).1, Verdict::Changed);
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2], w[13]) = (bias, 3, 3, 8)), -2.0).1, Verdict::Changed);
        // Anisotropic point (console 2) is anisotropic on the host.
        assert_eq!(apply(desc(|w| (w[11], w[1], w[2], w[13]) = (bias, 2, 2, 4)), -2.0).1, Verdict::Changed);
    }

    /// The host layout as the title hands `CreateSampler`: what compares is
    /// the filter, not `ComparisonFunc` (0 or any other value on a plain
    /// filter is biased).
    #[test]
    fn a_comparison_sampler_is_one_whose_filter_compares() {
        const TRILINEAR: i32 = 0x15; // D3D12_FILTER_MIN_MAG_MIP_LINEAR
        const ANISOTROPIC: i32 = 0x55;
        const CMP_TRILINEAR: i32 = 0x95; // D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR
        const MIN_TRILINEAR: i32 = 0x115; // D3D12_FILTER_MINIMUM_MIN_MAG_MIP_LINEAR
        const MAX_TRILINEAR: i32 = 0x195; // D3D12_FILTER_MAXIMUM_MIN_MAG_MIP_LINEAR
        for func in [0, 1, 4, 8] {
            let (d, v) = apply(host(TRILINEAR, func, 0.5), -1.5);
            assert_eq!((d.MipLODBias, v), (-1.0, Verdict::Changed), "func {func}");
            assert_eq!(apply(host(ANISOTROPIC, func, 0.0), -1.0).1, Verdict::Changed, "func {func}");
            assert_eq!(apply(host(CMP_TRILINEAR, func, 0.5), -1.5).1, Verdict::Comparison, "func {func}");
            assert_eq!(apply(host(MIN_TRILINEAR, func, 0.5), -1.5).1, Verdict::Reduction, "func {func}");
            assert_eq!(apply(host(MAX_TRILINEAR, func, 0.5), -1.5).1, Verdict::Reduction, "func {func}");
        }
        // D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR (1): a point sampler.
        assert_eq!(apply(host(0x1, 0, 0.0), -1.0).1, Verdict::Point);
    }

    /// Off (the default) hands the description back as it came.
    #[test]
    fn unset_leaves_the_descriptor_alone() {
        if mode() != Mode::Off {
            return; // the environment sets it
        }
        for d in [
            desc(|w| w[11] = (-0.75f32).to_bits()),
            desc(|w| w[16] = 4),
            desc(|w| w[3] = 0),
            host(0x15, 0, -0.5),
        ] {
            assert_eq!(format!("{:?}", adjust(d)), format!("{d:?}"));
        }
        assert_eq!(stats().lock().unwrap_or_else(|e| e.into_inner()).total, 0);
    }

    #[test]
    fn the_histogram_buckets_the_titles_biases() {
        let mut s = Stats::default();
        for (own, v) in [
            (-2.0, Verdict::Changed),
            (-1.0, Verdict::Changed),
            (0.0, Verdict::Same),
            (0.0, Verdict::Point),
            (0.4, Verdict::Comparison),
            (7.0, Verdict::Reduction),
            (f32::NAN, Verdict::FlatLod),
        ] {
            s.add(own, v);
        }
        assert_eq!(s.buckets, [1, 1, 0, 3, 1, 0, 1]);
        assert_eq!((s.total, s.changed, s.same, s.kept), (7, 2, 1, [1, 1, 1, 1]));
        assert!(s.summary().contains("7 samplers"));
    }

    /// The mode's line at the first sampler, the summary at the 256th or the
    /// first one 30 s after the first, once; [`Stats::flush`] says it
    /// earlier, once.
    #[test]
    fn the_summary_is_said_once() {
        let t0 = Instant::now();
        let mode = Mode::Offset(0.0);
        let mut s = Stats::default();
        let [a, b] = s.note(mode, None, 0.0, Verdict::Same, t0);
        assert!(a.is_some_and(|l| l.contains("offset +0.000") && l.contains("upscaler off")));
        assert!(b.is_none());
        for _ in 1..255 {
            assert_eq!(s.note(mode, None, 0.0, Verdict::Same, t0), [None, None]);
        }
        let [a, b] = s.note(mode, None, -0.5, Verdict::Point, t0);
        assert!(a.is_none());
        let line = b.expect("the 256th sampler says the summary");
        assert!(line.contains("256 samplers") && line.contains("changed 0") && line.contains("point 1"), "{line}");
        assert_eq!(s.note(mode, None, 0.0, Verdict::Same, t0), [None, None]);
        assert_eq!(s.flush(), None);

        let mut s = Stats::default();
        let _ = s.note(mode, Some(0.5), 0.0, Verdict::Same, t0);
        assert_eq!(s.note(mode, None, 0.0, Verdict::Same, t0 + Duration::from_secs(29))[1], None);
        let line = s.note(mode, None, 0.0, Verdict::Same, t0 + SUMMARY_AFTER)[1].clone();
        assert!(line.is_some_and(|l| l.contains("3 samplers")));

        let mut s = Stats::default();
        assert_eq!(s.flush(), None, "nothing noted, nothing said");
        let _ = s.note(mode, None, 0.0, Verdict::Same, t0);
        assert!(s.flush().is_some_and(|l| l.contains("1 samplers")));
        assert_eq!(s.flush(), None);
        assert_eq!(s.note(mode, None, 0.0, Verdict::Same, t0 + SUMMARY_AFTER), [None, None]);
    }

    #[test]
    fn the_title_bias_line_says_the_guides_bias() {
        // 1280/1920 = 0.6667: log2 -0.585, less one -1.585.
        let line = title_bias_text(Some(-1.585), 1280, 1920, Mode::Off, Some(1280.0 / 1920.0));
        assert!(line.contains("mip bias -1.585"), "{line}");
        assert!(line.contains("0.6667 (1280/1920): log2 -0.585, NVIDIA's DLSS bias log2 - 1 = -1.585"), "{line}");
        assert!(line.contains("LARP_MIP_BIAS off, the title's own bias, offset now +0.000"), "{line}");
        let line = title_bias_text(None, 960, 1920, Mode::Auto, Some(0.5));
        assert!(line.contains("unknown for this build") && line.contains("offset now -2.000"), "{line}");
        let line = title_bias_text(Some(0.0), 0, 1920, Mode::AutoSoft, None);
        assert!(line.contains("render/display n/a") && line.contains("offset now +0.000"), "{line}");
    }

    #[test]
    fn set_scale_updates_and_clears_render_ratio() {
        set_scale(Some(0.6667));
        assert_eq!(render_ratio(), Some(0.6667));
        set_scale(Some(0.0));
        assert_eq!(render_ratio(), None);
        set_scale(Some(-0.5));
        assert_eq!(render_ratio(), None);
        set_scale(Some(f32::NAN));
        assert_eq!(render_ratio(), None);
        set_scale(Some(0.5));
        assert_eq!(render_ratio(), Some(0.5));
        set_scale(None);
        assert_eq!(render_ratio(), None);
    }
}
