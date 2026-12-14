//! NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX feature 15): a
//! picture is turned, right before it goes to the window, by the look input
//! that came after its camera was set, so the view answers the mouse or the
//! stick sooner than the title's frame rate does.
//!
//! Ported from vodka v0.7.0 ad61e457 (`crates/larp-gpu/src/framewarp.rs`, as
//! of its 360e65aa), onto this layer's own present and frame generation. The
//! look latch (`larp_hle::mousehook`) and the pad polls (`larp_hle`'s
//! `gameinput`, the input script's stick merged in) publish watermarks of
//! the input the title has taken; at a present only the motion newer than
//! the rendered view is turned in, within a radial angle budget and about an
//! orbit inferred from recent camera positions. The interface stays
//! unwarped: only a picture whose interface comes as planes laid over it
//! (`crate::planes`) is turned; one with the interface drawn in is shown as
//! it is, and counted.
//!
//! Off unless `frame_warp = on` (settings.ini, `[layer]`) or
//! `LARP_FRAME_WARP=on`, the variable winning ([`configure`]). Without frame
//! generation the title's picture is turned in the present's copy
//! (`crate::host`); under larp's frame generation (`crate::dlssfg`),
//! `frame_warp_fg` / `LARP_FRAME_WARP_FG` says which pictures ([`FgMode`]),
//! each turned by the pacer at its show (`record_show`), a generated one
//! from the camera between its two frames that it stands for
//! (`interp_view`). Streamline's frame generation (`crate::slfg`) is left
//! out: vodka warps there, but larp runs its own.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::dlssfg::View;
use crate::host::{Host, transition};

/// NVIDIA NGX feature 15 (`NVSDK_NGX_Feature_Reserved15`, Reflex 2 Latewarp).
const NGX_FEATURE_LATEWARP: i32 = 15;

/// The runtime's file.
const DLL: &str = "nvngx_latewarp.dll";

/// `frame_warp` / `LARP_FRAME_WARP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The default: nothing is read or recorded.
    Off,
    /// NVIDIA Reflex 2 Frame Warp.
    On,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Mode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" | "default" => Some(Mode::Off),
            "1" | "on" | "true" | "yes" | "enabled" | "auto" | "nvidia" | "reflex2" | "reflex 2" | "latewarp"
            | "ngx" => Some(Mode::On),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::On => "on",
        }
    }
}

/// `frame_warp_fg` / `LARP_FRAME_WARP_FG`: what is warped while larp's frame
/// generation runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FgMode {
    /// The default: nothing while frame generation runs.
    Off = 0,
    /// vodka's: the title's own pictures, not the generated ones (vodka's
    /// `LARP_FRAME_WARP_WITH_FG=1`).
    Real = 1,
    /// Every picture shown, the generated ones too.
    All = 2,
}

impl FgMode {
    pub fn parse(s: &str) -> Option<FgMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "none" | "default" => Some(FgMode::Off),
            "real" | "1" | "on" | "true" | "yes" => Some(FgMode::Real),
            "all" | "every" | "generated" => Some(FgMode::All),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            FgMode::Off => "off",
            FgMode::Real => "real",
            FgMode::All => "all",
        }
    }

    fn from_u8(v: u8) -> FgMode {
        match v {
            1 => FgMode::Real,
            2 => FgMode::All,
            _ => FgMode::Off,
        }
    }
}

static MODE: AtomicBool = AtomicBool::new(false);
static FG_MODE: AtomicU8 = AtomicU8::new(FgMode::Off as u8);
/// 1.9 degrees by default keeps `nvngx_latewarp.dll` on its single-pass
/// gather kernel (below 2 degrees) (vodka).
static MAX_DEG_BITS: AtomicU32 = AtomicU32::new(1.9f32.to_bits());
static INPUT_DELAY_MS_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
static TRACE: AtomicBool = AtomicBool::new(false);
/// `LARP_FRAME_WARP_ORBIT=off`: every aim turns the camera about its lens
/// (orbit radius 0), so the warp is a pure rotation: nothing near the camera
/// moves against what is behind it, and no depth edge opens.
static ORBIT: AtomicBool = AtomicBool::new(true);
/// How much of the up and down turn foretold from the stick the warp makes
/// (`LARP_FRAME_WARP_PITCH`, 0 to 1; 0 unless set; the mouse's is made
/// whole). A stick pushed sideways is rarely level, and a third-person
/// camera that levels itself does not follow what is left of it: the warp
/// then pushed the picture up or down by a turn the title never made, and a
/// band at the top or the bottom of the screen had no picture. From
/// vodka-fw (tomk134/vodka-fw at 3d9d7e9ba1, patch series on vodka v0.7.0:
/// 27b6d77a, with the 0 default of 622df2a2).
static PITCH_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
/// The mirrored margin around the warp's picture and depth, in the output's
/// pixels on each side (`LARP_FRAME_WARP_EDGE_PAD`, whole groups of 8, 0 for
/// none, at most 512; 96 unless set, 0 under `LARP_OVERSCAN`): section 5.
/// This is the margin left and right; [`EDGE_PAD_Y`] the one above and below.
static EDGE_PAD: AtomicU32 = AtomicU32::new(96);
/// The mirrored margin above and below the warp's picture
/// (`LARP_FRAME_WARP_EDGE_PAD` sets it with the other,
/// `LARP_FRAME_WARP_EDGE_PAD_Y` alone): 96 unless set,
/// [`OVERSCAN_EDGE_PAD_Y`] under `LARP_OVERSCAN`.
static EDGE_PAD_Y: AtomicU32 = AtomicU32::new(96);
/// Under the overscan the sides have rendered pixels, but a turn still
/// reaches past the picture's top and bottom: the frame's corners on the side
/// turned to look along a shorter depth, so a turn of `a` about the lens
/// takes their rows from `1 / (cos a - t sin a)` times as far from the middle
/// as they are (`t` the tangent of half the shown width). At the overscan's
/// own cap ([`margin_yaw`]) that is 42 of 540 rows for `t` = 1 and 57 for
/// 1.5 (a 113 degree width): 64 rows cover both.
const OVERSCAN_EDGE_PAD_Y: u32 = 64;
/// `LARP_FRAME_WARP_STEADY=on` (off by default, not measured yet): the warp
/// is meant never to jump for a reason other than the look input. The
/// calibrators' trust reaches the aims through a weight eased over
/// [`STEADY_TAU_S`] instead of at once; a long frame, a big turn or a jump of
/// the camera skips a step without unlearning the input's scale; the camera
/// turning on its own (its easing out after a turn, a vehicle's turn) is no
/// evidence against the scale. Hypothesis behind it (13/12, the player's
/// session): the stick's calibration went from trusted to learning between
/// ten-second lines, and the trust cut by 3 a frame takes a turn's warp away
/// within a few pictures, so the picture would jump by the whole warp.
static STEADY: AtomicBool = AtomicBool::new(false);
/// The time constant of the eased trust (`STEADY`).
const STEADY_TAU_S: f64 = 0.3;
/// Title frames without look input after which the camera turning on its own
/// counts against the calibrators again (`STEADY`): its easing out is over.
const STEADY_QUIET_FRAMES: u32 = 8;
/// Where the two switches came from, for the start line.
static SOURCES: OnceLock<String> = OnceLock::new();

/// Lock states: `BLOCK_LOCKED` while the look is taken from the player (a
/// weapon or radio wheel open, `larp_hle`), `MENU_LOCKED` while the layer's
/// menu or the startup build holds the input.
static BLOCK_LOCKED: AtomicBool = AtomicBool::new(false);
static MENU_LOCKED: AtomicBool = AtomicBool::new(false);
static FIRST_PERSON: AtomicBool = AtomicBool::new(false);
static VEHICLE: AtomicBool = AtomicBool::new(false);
/// Bumped when the input stops meaning the camera's motion (a lock, a
/// discard): the calibration does not carry over it.
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// A switch's value: the variable's (`var`, `env`) if it is one of the
/// values, else the settings file's (`key`, `ini`, where `default` is
/// `default`) if it is one, else `default`; where it came from; and a
/// warning for each value given that is none of the values.
fn pick<T: Copy>(
    var: &str,
    env: Option<&str>,
    key: &str,
    ini: Option<&str>,
    parse: fn(&str) -> Option<T>,
    default: T,
) -> (T, String, Vec<String>) {
    let mut warnings = Vec::new();
    if let Some(v) = env.map(str::trim).filter(|v| !v.is_empty()) {
        match parse(v) {
            Some(x) => return (x, var.to_owned(), warnings),
            None => warnings.push(format!("{var}={v:?} is none of its values; the settings file's {key} is used")),
        }
    }
    if let Some(v) = ini.map(str::trim).filter(|v| !v.is_empty()) {
        if v.eq_ignore_ascii_case("default") {
            return (default, "default".to_owned(), warnings);
        }
        match parse(v) {
            Some(x) => return (x, format!("settings.ini {key}"), warnings),
            None => warnings.push(format!("settings.ini {key} = {v:?} is none of its values; the default is used")),
        }
    }
    (default, "default".to_owned(), warnings)
}

/// A number a variable gives, if it is one.
fn number(value: Option<String>) -> Option<f32> {
    value.and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite())
}

/// [`PITCH_BITS`] as a factor.
fn pitch_part() -> f64 {
    f32::from_bits(PITCH_BITS.load(Relaxed)) as f64
}

/// Sets the mode from the settings file's `frame_warp` and `frame_warp_fg`
/// (`ini_mode`, `ini_fg`, as written) and the variables, which win; reads
/// the tunables (`LARP_FRAME_WARP_MAX_DEG`, `LARP_FRAME_WARP_INPUT_DELAY_MS`,
/// `LARP_FRAME_WARP_TRACE`) and, when on, finds the runtime. Once, before
/// NGX is made ready: `crate::dlss::prepare` adds the runtime's folder to
/// NGX's search ([`latewarp_search_dir`]).
pub fn configure(ini_mode: Option<&str>, ini_fg: Option<&str>) {
    let var = |name: &str| std::env::var(name).ok();
    let (mode, mode_from, mut warnings) =
        pick("LARP_FRAME_WARP", var("LARP_FRAME_WARP").as_deref(), "frame_warp", ini_mode, Mode::parse, Mode::Off);
    // vodka's `LARP_FRAME_WARP_WITH_FG=1` is `real`.
    let (fg_var, fg_env) = match var("LARP_FRAME_WARP_FG") {
        Some(v) => ("LARP_FRAME_WARP_FG", Some(v)),
        None => ("LARP_FRAME_WARP_WITH_FG", var("LARP_FRAME_WARP_WITH_FG")),
    };
    let (fg, fg_from, more) = pick(fg_var, fg_env.as_deref(), "frame_warp_fg", ini_fg, FgMode::parse, FgMode::Off);
    warnings.extend(more);
    for warning in &warnings {
        tracing::warn!("frame warp: {warning}");
    }
    TRACE.store(var("LARP_FRAME_WARP_TRACE").is_some_and(|v| v.trim() == "1"), Relaxed);
    ORBIT.store(!var("LARP_FRAME_WARP_ORBIT").is_some_and(|v| matches!(v.trim(), "0" | "off" | "false")), Relaxed);
    STEADY.store(var("LARP_FRAME_WARP_STEADY").is_some_and(|v| matches!(v.trim(), "1" | "on" | "true")), Relaxed);
    if let Some(deg) = number(var("LARP_FRAME_WARP_MAX_DEG")) {
        MAX_DEG_BITS.store(deg.clamp(0.5, 60.0).to_bits(), Relaxed);
    }
    if let Some(ms) = number(var("LARP_FRAME_WARP_INPUT_DELAY_MS")) {
        INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Relaxed);
    }
    if let Some(part) = number(var("LARP_FRAME_WARP_PITCH")) {
        PITCH_BITS.store(part.clamp(0.0, 1.0).to_bits(), Relaxed);
    }
    let pad_px = |px: f32| px.clamp(0.0, 512.0) as u32 / 8 * 8;
    match number(var("LARP_FRAME_WARP_EDGE_PAD")) {
        Some(px) => {
            EDGE_PAD.store(pad_px(px), Relaxed);
            EDGE_PAD_Y.store(pad_px(px), Relaxed);
        }
        // Under the overscan the picture already has rendered pixels past
        // the screen's sides, and the turn stays within them (`within_margin`);
        // above and below it has none.
        None if crate::output_mode::overscan() > 0 => {
            EDGE_PAD.store(0, Relaxed);
            EDGE_PAD_Y.store(OVERSCAN_EDGE_PAD_Y, Relaxed);
        }
        None => {}
    }
    if let Some(px) = number(var("LARP_FRAME_WARP_EDGE_PAD_Y")) {
        EDGE_PAD_Y.store(pad_px(px), Relaxed);
    }
    let _ = SOURCES.set(format!(
        "frame_warp = {} ({mode_from}), frame_warp_fg = {} ({fg_from})",
        mode.name(),
        fg.name()
    ));
    FG_MODE.store(fg as u8, Relaxed);
    if mode == Mode::On {
        let _ = latewarp_dll_path();
    }
    MODE.store(mode == Mode::On, Release);
}

/// Whether Frame Warp is on.
#[inline]
pub fn active() -> bool {
    MODE.load(Relaxed)
}

/// What is warped under frame generation.
pub(crate) fn fg_mode() -> FgMode {
    FgMode::from_u8(FG_MODE.load(Relaxed))
}

#[inline]
fn look_locked() -> bool {
    BLOCK_LOCKED.load(Acquire) || MENU_LOCKED.load(Acquire)
}

/// The start line: at the first present, and again when frame generation
/// goes on, off or to another count (`fg_each`, the frames generated to each
/// of the title's; 0: off). Also where the ten-second lines are given.
pub(crate) fn at_present(fg_each: u32) {
    static SAID: AtomicU32 = AtomicU32::new(u32::MAX);
    let key = if active() { 1 + fg_each.min(1000) } else { 0 };
    if SAID.swap(key, Relaxed) != key {
        tracing::info!("{}", start_line(fg_each));
    }
    if active() {
        report_if_due();
    }
}

fn start_line(fg_each: u32) -> String {
    let sources = SOURCES.get().map_or("not configured", String::as_str);
    if !active() {
        return format!("frame warp: off ({sources})");
    }
    let runtime = latewarp_dll_path()
        .map_or_else(|| format!("{DLL} not found (searched: {})", search_list()), |p| p.display().to_string());
    let generation = if fg_each == 0 {
        "frame generation off: the title's picture is warped in the present's copy, before the interface planes"
            .to_owned()
    } else {
        format!(
            "frame generation on ({} generated to each frame): {}",
            fg_each,
            match fg_mode() {
                FgMode::Off => "frame_warp_fg = off, nothing is warped while it runs",
                FgMode::Real =>
                    "frame_warp_fg = real, the title's own pictures are warped at their show, before the interface \
                     planes; generated pictures are not",
                FgMode::All =>
                    "frame_warp_fg = all, every picture is warped at its show, before the interface planes, each from \
                     the camera it stands for",
            }
        )
    };
    format!(
        "frame warp: on ({sources}); runtime {runtime}; {generation}; budget {:.2} degrees, input delay {:.1} ms, \
         orbit {}, the stick's foretold up and down turn {:.2} of it, mirrored margin {} pixels left and right, {} \
         above and below",
        f32::from_bits(MAX_DEG_BITS.load(Relaxed)),
        f32::from_bits(INPUT_DELAY_MS_BITS.load(Relaxed)),
        if ORBIT.load(Relaxed) { "on" } else { "off" },
        f32::from_bits(PITCH_BITS.load(Relaxed)),
        EDGE_PAD.load(Relaxed),
        EDGE_PAD_Y.load(Relaxed),
    )
}

// ============================================================================
// 1. Live raw mouse and controller input, and the online camera calibration
// ============================================================================

/// Fixed-point scale for the integrated stick (`sx * dt`, 1e-6 precision).
const STICK_SCALE: f64 = 1_000_000.0;

static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// The consumed raw mouse and stick totals, taken right beside a frame's
/// camera in `crate::dlssfg::dispatched`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ConsumedInput {
    mouse_ts: u64,
    stick_ts: u64,
    scale: [f64; 2],
    generation: u64,
    first: bool,
    vehicle: bool,
    frame_ns: u64,
    pub(crate) mouse_x: i64,
    pub(crate) mouse_y: i64,
    pub(crate) stick_x: i64,
    pub(crate) stick_y: i64,
}

impl ConsumedInput {
    fn compatible(self, other: Self) -> bool {
        self.generation == other.generation && self.first == other.first && self.vehicle == other.vehicle
    }
}

/// Both axes of both devices under one lock, at the viewport's capture.
pub(crate) fn snapshot_consumed() -> ConsumedInput {
    if !active() {
        return ConsumedInput::default();
    }
    let tracker = pose();
    ConsumedInput {
        generation: GENERATION.load(Acquire),
        first: FIRST_PERSON.load(Relaxed),
        vehicle: VEHICLE.load(Relaxed),
        frame_ns: now_ns(),
        ..tracker.consumed
    }
}

/// Raw mouse counts that go to the direct camera (`larp_hle::mousehook`),
/// under the latch that hands them out.
pub fn record_mouse_counts(dx: i32, dy: i32) {
    if !active() || (dx == 0 && dy == 0) {
        return;
    }
    let mut tracker = pose();
    let (x, y) = tracker.live_mouse;
    tracker.push_mouse(now_ns(), x + i64::from(dx), y + i64::from(dy));
}

/// The direct camera took every count recorded so far, each turning it by
/// `scale` radians (yaw right, pitch up).
pub fn mark_input_consumed(scale: [f32; 2]) {
    if active() {
        let mut tracker = pose();
        tracker.consumed.scale = scale.map(f64::from);
        tracker.consume_mouse(now_ns());
    }
}

/// Counts recorded were dropped, not given to the camera.
pub fn discard_mouse() {
    if active() {
        let mut tracker = pose();
        if tracker.live_mouse != (tracker.consumed.mouse_x, tracker.consumed.mouse_y) {
            tracker.consume_mouse(now_ns());
            GENERATION.fetch_add(1, AcqRel);
        }
    }
}

/// The look is taken from the player (`larp_hle`: a weapon or radio wheel
/// is open), or given back.
pub fn set_look_locked(locked: bool) {
    if BLOCK_LOCKED.swap(locked, AcqRel) != locked {
        GENERATION.fetch_add(1, AcqRel);
    }
}

/// The layer's menu or the startup build holds the input (`larp_hle`'s
/// `gameinput`), or lets it go.
pub fn set_menu_locked(locked: bool) {
    if MENU_LOCKED.swap(locked, AcqRel) != locked {
        GENERATION.fetch_add(1, AcqRel);
    }
}

/// The first person option went on or off (`larp_hle::firstperson`).
pub fn set_first_person(on: bool) {
    FIRST_PERSON.store(on, Relaxed);
}

/// The player sits in a vehicle, or not (`larp_hle::vehicle`).
pub fn set_vehicle(on: bool) {
    VEHICLE.store(on, Relaxed);
}

/// A pad poll's right stick (`rx`, `ry` in -1..1, up positive): the stick of
/// the pad state the title reads, the input script's merged in.
pub fn record_stick(rx: f32, ry: f32) {
    if !active() || look_locked() {
        return;
    }
    pose().record_stick_at(now_ns(), rx, ry);
}

/// Radial deadzone and a gentle quadratic curve for an analog stick.
fn stick_curve(rx: f32, ry: f32) -> (f64, f64) {
    const DEADZONE: f64 = 0.12;
    let x = f64::from(rx);
    let y = f64::from(ry);
    let mag = (x * x + y * y).sqrt();
    if mag <= DEADZONE || !mag.is_finite() {
        return (0.0, 0.0);
    }
    let norm = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
    let shaped = norm * (0.45 + 0.55 * norm);
    let scale = shaped / mag;
    (x * scale, y * scale)
}

/// Median-window online axis calibrator with trust gate (ported from
/// `chasmlol/reflex2-framewarp-reshade`, vodka's note).
const CAL_WINDOW: usize = 15;
const CAL_MIN_SAMPLES: usize = 8;
const TRUST_MOST: i32 = 24;
const TRUST_ON: i32 = 10;
const TRUST_CUT: i32 = 3;

#[derive(Clone, Debug)]
pub(crate) struct AxisCalibrator {
    /// Learned radians per input unit (signed: captures the axis' sign and
    /// a Y inversion).
    per_unit: f64,
    known: bool,
    window: [f64; CAL_WINDOW],
    count: usize,
    next: usize,
    trust: i32,
    min_delta: f64,
    max_delta: f64,
    min_abs_per_unit: f64,
}

impl AxisCalibrator {
    fn new(min_delta: f64, max_delta: f64, min_abs_per_unit: f64) -> Self {
        Self {
            per_unit: 0.0,
            known: false,
            window: [0.0; CAL_WINDOW],
            count: 0,
            next: 0,
            trust: 0,
            min_delta,
            max_delta,
            min_abs_per_unit,
        }
    }

    #[inline]
    fn is_trusted(&self) -> bool {
        self.known && self.trust >= TRUST_ON
    }

    #[cfg(test)]
    fn per_unit(&self) -> f64 {
        if self.is_trusted() { self.per_unit } else { 0.0 }
    }

    /// For the ten-second line.
    fn state(&self) -> &'static str {
        if self.is_trusted() {
            "trusted"
        } else if self.known {
            "learning"
        } else {
            "unknown"
        }
    }

    fn reset(&mut self) {
        *self = Self::new(self.min_delta, self.max_delta, self.min_abs_per_unit);
    }

    fn observe_mouse(&mut self, delta: f64, angle: f64, scale: f64, old: f64) {
        if (delta != 0.0 || self.known)
            && scale.is_finite()
            && scale.abs() >= self.min_abs_per_unit
            && (!self.known || (scale - old).abs() > 0.04 * old.abs())
        {
            self.reset();
            self.per_unit = scale;
            self.known = true;
            self.trust = 5;
        }
        self.measure(delta, angle);
    }

    fn weighted_scale(&self) -> f64 {
        if !self.known {
            return 0.0;
        }
        let weight = (self.trust as f64 / TRUST_ON as f64).clamp(0.0, 1.0);
        self.per_unit * weight * weight * (3.0 - 2.0 * weight)
    }

    /// Updates calibration from one observed frame transition (`delta` input
    /// units produced `angle` radians of camera rotation).
    pub(crate) fn measure(&mut self, delta: f64, angle: f64) {
        if delta.abs() < 1e-9 {
            // Camera turned on its own (cutscene, auto-center, vehicle, smoothing tail).
            if angle.abs() > 0.01 {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
            return;
        }
        if self.known {
            let told = self.per_unit * delta;
            let off = (angle - told).abs();
            // Tolerance: up to 1.5 units + 20% of predicted turn (allows minor frame jitter
            // while rejecting wrong sensitivity, ADS zoom changes, or heavy 3P lag).
            let tol = (1.5 * self.per_unit.abs()).min(0.0025) + 0.20 * told.abs();
            if off <= tol {
                self.trust = (self.trust + 1).min(TRUST_MOST);
            } else {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
        }
        if delta.abs() < self.min_delta || delta.abs() > self.max_delta {
            return;
        }
        self.window[self.next] = angle / delta;
        self.next = (self.next + 1) % CAL_WINDOW;
        self.count = (self.count + 1).min(CAL_WINDOW);
        if self.count < CAL_MIN_SAMPLES {
            return;
        }
        let mut sorted = [0.0f64; CAL_WINDOW];
        sorted[..self.count].copy_from_slice(&self.window[..self.count]);
        sorted[..self.count].sort_by(f64::total_cmp);
        let middle = sorted[self.count / 2];
        let agree = sorted[..self.count].iter().filter(|&&v| (v - middle).abs() <= 0.15 * middle.abs()).count();
        if middle.abs() >= self.min_abs_per_unit && agree * 10 >= self.count * 6 {
            // A smoothed camera can lag input by several frames. Do not let
            // that transient reverse a known mouse axis or amplify it wildly.
            if self.known && self.min_delta >= 1.0 && !(0.15..=3.0).contains(&(middle / self.per_unit)) {
                return;
            }
            self.per_unit = middle;
            self.known = true;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MouseSample {
    ts_ns: u64,
    x: i64,
    y: i64,
}

/// Which look input an aim had beyond what its camera had taken.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Look {
    mouse: bool,
    pad: bool,
}

struct PoseTracker {
    consumed: ConsumedInput,
    live_mouse: (i64, i64),
    /// The integrated, shaped right stick (`sx * dt`, `sy * dt`, times
    /// [`STICK_SCALE`]) as of the last poll.
    live_stick: (i64, i64),
    correction: [f64; 2],
    orbit: Orbit,
    latest: Option<(View, ConsumedInput)>,
    budget: f64,
    mouse_history: VecDeque<MouseSample>,
    stick_last_ts_ns: u64,
    stick_rx: f32,
    stick_ry: f32,
    /// Online calibrators for raw mouse counts (yaw from dx, pitch from dy).
    mouse_yaw: AxisCalibrator,
    mouse_pitch: AxisCalibrator,
    /// Online calibrators for the integrated stick (`sx*dt`, `sy*dt`).
    stick_yaw: AxisCalibrator,
    stick_pitch: AxisCalibrator,
    /// The previous rendered camera and its consumed input.
    prev_view: Option<View>,
    prev_consumed: Option<ConsumedInput>,
    /// The calibrators' weighted scales (mouse yaw, mouse pitch, stick yaw,
    /// stick pitch), eased over [`STEADY_TAU_S`] (`STEADY`).
    steady: [f64; 4],
    /// Title frames since the last one with look input.
    quiet: u32,
}

impl PoseTracker {
    fn new() -> Self {
        Self {
            consumed: ConsumedInput::default(),
            live_mouse: (0, 0),
            live_stick: (0, 0),
            correction: [0.0; 2],
            orbit: Orbit::default(),
            latest: None,
            budget: 0.7,
            mouse_history: VecDeque::with_capacity(512),
            stick_last_ts_ns: 0,
            stick_rx: 0.0,
            stick_ry: 0.0,
            mouse_yaw: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            mouse_pitch: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            stick_yaw: AxisCalibrator::new(0.004, 1.0, 0.25),
            stick_pitch: AxisCalibrator::new(0.004, 1.0, 0.25),
            prev_view: None,
            prev_consumed: None,
            steady: [0.0; 4],
            quiet: u32::MAX,
        }
    }

    /// The scales the aims turn the look input by (mouse yaw, mouse pitch,
    /// stick yaw, stick pitch): eased under `STEADY`, else the calibrators'
    /// own.
    fn scales(&self) -> [f64; 4] {
        if STEADY.load(Relaxed) {
            self.steady
        } else {
            self.raw_scales()
        }
    }

    fn raw_scales(&self) -> [f64; 4] {
        [
            self.mouse_yaw.weighted_scale(),
            self.mouse_pitch.weighted_scale(),
            self.stick_yaw.weighted_scale(),
            self.stick_pitch.weighted_scale(),
        ]
    }

    fn consume_mouse(&mut self, ts: u64) {
        (self.consumed.mouse_x, self.consumed.mouse_y) = self.live_mouse;
        self.consumed.mouse_ts = ts;
    }

    fn push_mouse(&mut self, ts_ns: u64, x: i64, y: i64) {
        self.live_mouse = (x, y);
        if self.mouse_history.len() >= 512 {
            self.mouse_history.pop_front();
        }
        self.mouse_history.push_back(MouseSample { ts_ns, x, y });
    }

    fn live_mouse_at(&self, target: u64, base: ConsumedInput) -> (i64, i64) {
        self.mouse_history
            .iter()
            .rev()
            .find(|s| s.ts_ns <= target && s.ts_ns > base.mouse_ts)
            .map_or((base.mouse_x, base.mouse_y), |s| (s.x, s.y))
    }

    /// The newest input sample an aim at `now` (input `delay` behind it)
    /// reads: the last mouse packet it counts and the last pad poll.
    fn sampled_at(&self, now: u64, delay: u64) -> u64 {
        let target = now.saturating_sub(delay);
        let mouse = self.mouse_history.iter().rev().find(|s| s.ts_ns <= target).map_or(0, |s| s.ts_ns);
        mouse.max(self.stick_last_ts_ns)
    }

    /// A poll of the stick at `ts_ns`: the stick held since the last poll is
    /// integrated; it is the consumed stick from then on (the title reads
    /// the poll's state).
    fn record_stick_at(&mut self, ts_ns: u64, rx: f32, ry: f32) {
        let prev_ts = self.stick_last_ts_ns;
        let (prev_rx, prev_ry) = (self.stick_rx, self.stick_ry);
        self.stick_last_ts_ns = ts_ns;
        self.stick_rx = rx;
        self.stick_ry = ry;
        if prev_ts != 0 && ts_ns > prev_ts {
            let dt = ((ts_ns - prev_ts) as f64 * 1e-9).min(0.05);
            let (sx, sy) = stick_curve(prev_rx, prev_ry);
            self.live_stick.0 += (sx * dt * STICK_SCALE).round() as i64;
            self.live_stick.1 += (sy * dt * STICK_SCALE).round() as i64;
        }
        (self.consumed.stick_x, self.consumed.stick_y) = self.live_stick;
        self.consumed.stick_ts = ts_ns;
    }

    /// Learns from the step to the title's frame `view`, whose input is `c`:
    /// the calibrators, the orbit and the frame-rate budget. The step, with
    /// the frame before; none for a cut (`reset`, a lock, another camera or
    /// zoom, a jump), which starts the learning anew.
    fn observe(&mut self, view: &View, c: ConsumedInput, reset: bool) -> Option<Step> {
        let prev = self.prev_view.zip(self.prev_consumed);
        self.prev_view = Some(*view);
        self.prev_consumed = Some(c);
        let (v, p) = prev?;
        let (yaw, pitch, jump) = observed_camera_delta(&v, view);
        let dt = c.frame_ns.saturating_sub(p.frame_ns);
        let steady = STEADY.load(Relaxed);
        // Another camera, zoom or mapping: what was learnt no longer holds.
        let cut = reset
            || !c.compatible(p)
            || (v.fov - view.fov).abs() > 0.12
            || dot3(axis(&v, 1), axis(view, 1)) < 0.9;
        // A step that says nothing of the input's scale (`STEADY`: skipped,
        // the scale kept; else a cut).
        let skip = dt == 0 || dt > 120_000_000 || yaw.hypot(pitch) > 0.61 || jump > 6.0;
        if cut || skip {
            self.orbit = Orbit::default();
            self.correction = [0.0; 2];
            if cut || !steady {
                for a in [&mut self.mouse_yaw, &mut self.mouse_pitch, &mut self.stick_yaw, &mut self.stick_pitch] {
                    a.reset();
                }
                self.steady = [0.0; 4];
            }
            return None;
        }
        let mouse = [(c.mouse_x - p.mouse_x) as f64, (c.mouse_y - p.mouse_y) as f64];
        let stick = [(c.stick_x - p.stick_x) as f64 / STICK_SCALE, (c.stick_y - p.stick_y) as f64 / STICK_SCALE];
        let input_turn = mouse != [0.0; 2] || stick != [0.0; 2];
        self.quiet = if input_turn { 0 } else { self.quiet.saturating_add(1) };
        // Under `STEADY`, the camera turning with no input is evidence against
        // the scales only once its easing out is over, and never in a vehicle
        // (the vehicle turns it).
        let own_turn_counts = !steady || (!c.vehicle && self.quiet >= STEADY_QUIET_FRAMES);
        if stick == [0.0; 2] && (mouse != [0.0; 2] || own_turn_counts) {
            self.mouse_yaw.observe_mouse(mouse[0], yaw, c.scale[0], p.scale[0]);
            self.mouse_pitch.observe_mouse(mouse[1], pitch, c.scale[1], p.scale[1]);
        }
        if mouse == [0.0; 2] && (stick != [0.0; 2] || own_turn_counts) {
            self.stick_yaw.measure(stick[0], yaw);
            self.stick_pitch.measure(stick[1], pitch);
        }
        if !c.first && !c.vehicle {
            self.orbit.observe(&v, view, input_turn);
        }
        // Reduce the spatial budget at longer native frame intervals.
        let seconds = c.frame_ns.saturating_sub(p.frame_ns) as f64 * 1e-9;
        let time_gain = (0.0167 / seconds).clamp(0.45, 1.0);
        self.budget += (time_gain - self.budget) * 0.2;
        let ease = 1.0 - (-seconds / STEADY_TAU_S).exp();
        let goal = self.raw_scales();
        for (s, g) in self.steady.iter_mut().zip(goal) {
            *s += (g - *s) * ease;
        }
        Some(Step { earlier: (v, p), seconds, mouse, stick, observed: [yaw, pitch] })
    }

    fn predict(&mut self, view: &View, c: ConsumedInput, now: u64, delay: u64, reset: bool) -> Prediction {
        let Some(Step { seconds, mouse, stick, observed, .. }) = self.observe(view, c, reset) else {
            return Prediction::default();
        };
        let error = [observed[0] - self.correction[0], observed[1] - self.correction[1]];
        // Prefer a newer validated viewport if the render thread has advanced.
        // Its consumed watermark replaces the old one for the residual only.
        let newer = self.latest.filter(|(n, b)| {
            let (x, y, d) = observed_camera_delta(view, n);
            delay == 0
                && b.compatible(c)
                && b.frame_ns > c.frame_ns
                && b.frame_ns <= now
                && b.frame_ns - c.frame_ns < 55_000_000
                && (n.fov - view.fov).abs() < 0.015
                && (b.mouse_x != c.mouse_x || b.mouse_y != c.mouse_y || b.stick_x != c.stick_x || b.stick_y != c.stick_y)
                && x.hypot(y) < 0.15
                && d < 0.6
                && dot3(axis(n, 1), axis(view, 1)) > 0.99
        });
        let (base, b) = newer.unwrap_or((*view, c));
        let (lx, ly, _) = observed_camera_delta(view, &base);
        let (mx, my) = if delay == 0 { self.live_mouse } else { self.live_mouse_at(now.saturating_sub(delay), b) };
        let remaining = [(mx - b.mouse_x) as f64, (my - b.mouse_y) as f64];
        let mut pad = [
            (self.consumed.stick_x - b.stick_x) as f64 / STICK_SCALE,
            (self.consumed.stick_y - b.stick_y) as f64 / STICK_SCALE,
        ];
        let elapsed = now.saturating_sub(self.stick_last_ts_ns);
        if self.stick_last_ts_ns != 0 && elapsed < 50_000_000 {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let seconds = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * seconds;
            pad[1] += sy * seconds;
        }
        let look = Look { mouse: remaining != [0.0; 2], pad: pad != [0.0; 2] };
        let use_mouse = remaining != [0.0; 2]
            || (pad == [0.0; 2] && (mouse != [0.0; 2] || (stick == [0.0; 2] && b.mouse_ts >= b.stick_ts)));
        let scales = self.scales();
        let (axes, units, ts) = if use_mouse {
            ([scales[0], scales[1]], remaining, b.mouse_ts)
        } else {
            ([scales[2], scales[3]], pad, b.stick_ts)
        };
        let mut raw = [lx, ly];
        if ts > 0 && now.saturating_sub(ts) < 100_000_000 {
            let part = [1.0, if use_mouse { 1.0 } else { pitch_part() }];
            for i in 0..2 {
                raw[i] += axes[i] * units[i] * part[i];
            }
        }
        // Smooth changes to the correction, never the underlying rendered
        // camera (the budget follows the frame rate: `observe`).
        let response = if c.first {
            0.006
        } else if c.vehicle {
            0.022
        } else {
            0.013
        };
        let alpha = 1.0 - (-seconds / response).exp();
        let limit = self.limit(view, c);
        let goal = within_margin(radial_clamp(raw, limit), view);
        for i in 0..2 {
            let old = self.correction[i];
            let weight = if old * goal[i] < 0.0 || goal[i] == 0.0 { alpha.max(0.88) } else { alpha };
            self.correction[i] += (goal[i] - old) * weight;
        }
        let mag = self.correction[0].hypot(self.correction[1]);
        if mag > limit {
            self.correction = self.correction.map(|x| x * limit / mag);
        }
        self.correction = within_margin(self.correction, view);
        let trusted = newer.is_some() || scales.iter().any(|&s| s != 0.0);
        let sampled = self.sampled_at(now, delay);
        Prediction {
            turn: self.correction,
            radius: orbit_radius(self.orbit.effective()),
            trusted,
            age_ms: if ts == 0 { 0.0 } else { (now.saturating_sub(ts) as f64 * 1e-6).min(100.0) },
            aim_age_ms: (sampled != 0).then(|| now.saturating_sub(sampled) as f64 * 1e-6),
            look,
            observed,
            error,
            raw,
            newer: newer.is_some(),
        }
    }

    /// The aim at `now` of a picture that shows the camera `base`, whose
    /// input is `mark` (the title frame's, or between two frames' for a
    /// generated picture), of the title frame whose input is `c`: the look
    /// input since `mark`, turned by the calibrators, within the budget,
    /// about the orbit. The turned camera, the turn in degrees, which input
    /// there was, the age of the newest sample read and the turn in degrees
    /// before the budget.
    fn aim_at(&self, base: &View, mark: Mark, c: ConsumedInput, now: u64, delay: u64) -> (View, f64, Look, Option<f64>, f64) {
        // A device whose input the camera last took this long ago is not
        // turning it (vodka's 100 ms is under two frames at 13 fps).
        const FRESH_NS: u64 = 250_000_000;
        let (mx, my) = if delay == 0 { self.live_mouse } else { self.live_mouse_at(now.saturating_sub(delay), c) };
        let mut remaining = [mx as f64 - mark.mouse[0], my as f64 - mark.mouse[1]];
        let mut pad = [
            self.live_stick.0 as f64 / STICK_SCALE - mark.stick[0],
            self.live_stick.1 as f64 / STICK_SCALE - mark.stick[1],
        ];
        let elapsed = now.saturating_sub(self.stick_last_ts_ns);
        if self.stick_last_ts_ns != 0 && elapsed < 50_000_000 {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let seconds = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * seconds;
            pad[1] += sy * seconds;
        }
        if c.mouse_ts == 0 || now.saturating_sub(c.mouse_ts) >= FRESH_NS {
            remaining = [0.0; 2];
        }
        if c.stick_ts == 0 || now.saturating_sub(c.stick_ts) >= FRESH_NS {
            pad = [0.0; 2];
        }
        let look = Look { mouse: remaining != [0.0; 2], pad: pad != [0.0; 2] };
        let s = self.scales();
        let raw = [s[0] * remaining[0] + s[2] * pad[0], s[1] * remaining[1] + s[3] * pad[1] * pitch_part()];
        let [yaw, pitch] = within_margin(radial_clamp(raw, self.limit(base, c)), base);
        let sampled = self.sampled_at(now, delay);
        (
            orbit_view(base, yaw, pitch, orbit_radius(self.orbit.effective())),
            yaw.hypot(pitch).to_degrees(),
            look,
            (sampled != 0).then(|| now.saturating_sub(sampled) as f64 * 1e-6),
            raw[0].hypot(raw[1]).to_degrees(),
        )
    }

    /// The angle budget (radians) of a turn from `view`, whose input is `c`:
    /// [`MAX_DEG_BITS`] for the camera's kind (first person, vehicle, third
    /// person), the frame rate ([`PoseTracker::budget`]) and the zoom.
    fn limit(&self, view: &View, c: ConsumedInput) -> f64 {
        let profile = if c.first {
            1.0
        } else if c.vehicle {
            0.36
        } else {
            0.68
        };
        let zoom = (f64::from(view.fov) / 0.95).clamp(0.45, 1.0);
        f64::from(f32::from_bits(MAX_DEG_BITS.load(Relaxed))).to_radians() * profile * self.budget * zoom
    }

    /// For the ten-second line.
    fn calibration(&self) -> String {
        format!(
            "mouse {}/{}, pad {}/{} (yaw/pitch)",
            self.mouse_yaw.state(),
            self.mouse_pitch.state(),
            self.stick_yaw.state(),
            self.stick_pitch.state()
        )
    }
}

/// One step between two of the title's frames ([`PoseTracker::observe`]).
struct Step {
    /// The frame before: its camera and its input.
    earlier: (View, ConsumedInput),
    seconds: f64,
    /// Mouse counts and stick-seconds taken between the two.
    mouse: [f64; 2],
    stick: [f64; 2],
    /// The camera's turn, yaw and pitch.
    observed: [f64; 2],
}

/// The look input a picture's camera had taken: mouse counts and
/// stick-seconds, between two frames' for a generated picture.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mark {
    mouse: [f64; 2],
    stick: [f64; 2],
}

impl Mark {
    fn of(c: ConsumedInput) -> Mark {
        Mark {
            mouse: [c.mouse_x as f64, c.mouse_y as f64],
            stick: [c.stick_x as f64 / STICK_SCALE, c.stick_y as f64 / STICK_SCALE],
        }
    }

    /// `t` of the way from `a`'s to `b`'s.
    fn between(a: ConsumedInput, b: ConsumedInput, t: f64) -> Mark {
        let (a, b) = (Mark::of(a), Mark::of(b));
        let lerp = |x: [f64; 2], y: [f64; 2]| [x[0] + (y[0] - x[0]) * t, x[1] + (y[1] - x[1]) * t];
        Mark { mouse: lerp(a.mouse, b.mouse), stick: lerp(a.stick, b.stick) }
    }
}

pub(crate) fn publish_view(view: Option<View>, c: ConsumedInput) {
    let mut tracker = pose();
    tracker.latest = view.map(|v| (v, c));
}

#[derive(Default)]
struct Prediction {
    turn: [f64; 2],
    radius: f64,
    /// Since the consumed watermark the residual starts from (vodka's).
    age_ms: f64,
    /// Since the newest input sample the aim reads.
    aim_age_ms: Option<f64>,
    look: Look,
    trusted: bool,
    observed: [f64; 2],
    error: [f64; 2],
    raw: [f64; 2],
    newer: bool,
}

/// The orbit radius an aim turns about: none with `LARP_FRAME_WARP_ORBIT=off`.
fn orbit_radius(radius: f64) -> f64 {
    radius_if(ORBIT.load(Relaxed), radius)
}

fn radius_if(orbit: bool, radius: f64) -> f64 {
    if orbit { radius } else { 0.0 }
}

/// Under the overscan (`crate::output_mode::overscan`), where `part` of the
/// title's picture width is shown: the widest yaw (radians) a turn from
/// `view`'s camera makes before the shown middle reaches past the rendered
/// picture's edge. None without one.
fn margin_yaw(view: &View, part: Option<f64>) -> Option<f64> {
    let part = part.filter(|p| *p > 0.0 && *p < 1.0)?;
    // The tangent of the half width the title rendered.
    let wide = 1.0 / view.to_clip[0][0];
    (wide.is_finite() && wide > 0.0).then(|| wide.atan() - (wide * part).atan())
}

/// `turn` with its yaw within [`margin_yaw`] of `view`, under the overscan.
fn within_margin(turn: [f64; 2], view: &View) -> [f64; 2] {
    match margin_yaw(view, crate::output_mode::overscan_part()) {
        Some(cap) => [turn[0].clamp(-cap, cap), turn[1]],
        None => turn,
    }
}

fn radial_clamp(turn: [f64; 2], limit: f64) -> [f64; 2] {
    let mag = turn[0].hypot(turn[1]);
    if !mag.is_finite() || mag < 1e-10 {
        return [0.0; 2];
    }
    turn.map(|x| x * soft_clamp(mag, limit) / mag)
}

fn axis(v: &View, row: usize) -> [f64; 3] {
    std::array::from_fn(|i| v.to_world[row][i])
}

// For an orbit around a fixed pivot, position = pivot + radius * camera_back.
// Reject poorly explained translation and inconsistent radius estimates.
#[derive(Default)]
struct Orbit {
    radius: f64,
    confidence: f64,
}

impl Orbit {
    fn observe(&mut self, prev: &View, cur: &View, driven: bool) {
        let back: [f64; 3] = std::array::from_fn(|i| cur.to_world[2][i] - prev.to_world[2][i]);
        let moved: [f64; 3] = std::array::from_fn(|i| cur.to_world[3][i] - prev.to_world[3][i]);
        let angle_sq = dot3(back, back);
        if !driven || angle_sq < 0.003_f64.powi(2) {
            if dot3(moved, moved) > 0.0004 {
                self.confidence *= 0.65;
            }
            return;
        }
        let r = dot3(moved, back) / angle_sq;
        let residual: [f64; 3] = std::array::from_fn(|i| moved[i] - r * back[i]);
        if !(0.45..=6.0).contains(&r) || dot3(residual, residual) > 0.12 * dot3(moved, moved) {
            self.confidence *= 0.55;
        } else if self.confidence < 0.05 {
            self.radius = r;
            self.confidence = 0.1;
        } else if (r - self.radius).abs() > 0.35 * self.radius {
            self.confidence *= 0.5;
        } else {
            self.radius += (r - self.radius) * 0.18;
            self.confidence = (self.confidence + 0.14).min(1.0);
        }
    }

    fn effective(&self) -> f64 {
        self.radius * ((self.confidence - 0.25) / 0.75).clamp(0.0, 1.0)
    }
}

fn pose() -> MutexGuard<'static, PoseTracker> {
    static POSE: OnceLock<Mutex<PoseTracker>> = OnceLock::new();
    POSE.get_or_init(|| Mutex::new(PoseTracker::new())).lock().unwrap_or_else(|e| e.into_inner())
}

// ============================================================================
// 2. Camera geometry
// ============================================================================

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, 0.0] }
}

/// Rodrigues rotation of `v` around unit axis `k` by `angle` radians.
fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Soft-knee clamp so fast flicks saturate smoothly below `limit`.
#[inline]
fn soft_clamp(x: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = limit * 0.75;
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let span = limit - knee;
        let out = knee + span * (excess / (excess + span));
        out.copysign(x)
    }
}

/// Yaw around world Z (positive: to the right) and pitch from elevation
/// (positive: up), matching [`orbit_view`]; and how far the camera moved.
fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = [-prev.to_world[2][0], -prev.to_world[2][1], -prev.to_world[2][2]];
    let f_cur = axis(cur, 2).map(|x| -x);
    let dyaw = (f_prev[1] * f_cur[0] - f_prev[0] * f_cur[1]).atan2(f_prev[0] * f_cur[0] + f_prev[1] * f_cur[1]);
    let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
    let dpitch = elevation(f_cur) - elevation(f_prev);
    let dx = cur.to_world[3][0] - prev.to_world[3][0];
    let dy = cur.to_world[3][1] - prev.to_world[3][1];
    let dz = cur.to_world[3][2] - prev.to_world[3][2];
    (dyaw, dpitch, (dx * dx + dy * dy + dz * dz).sqrt())
}

/// `rendered` turned by `yaw_right_rad` about the world's Z axis and by
/// `pitch_up_rad`, about a pivot `radius` behind the camera (third person).
fn orbit_view(rendered: &View, yaw_right_rad: f64, pitch_up_rad: f64, radius: f64) -> View {
    let right0 = [rendered.to_world[0][0], rendered.to_world[0][1], rendered.to_world[0][2]];
    let back0 = [rendered.to_world[2][0], rendered.to_world[2][1], rendered.to_world[2][2]];
    let fwd0 = [-back0[0], -back0[1], -back0[2]];
    let pos0 = [rendered.to_world[3][0], rendered.to_world[3][1], rendered.to_world[3][2]];

    let w_up = [0.0, 0.0, 1.0]; // Z-up even at steep pitch.
    let yaw_angle = -yaw_right_rad;
    let right1 = norm3(rotate_axis(right0, w_up, yaw_angle));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, yaw_angle));

    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    const MAX_PITCH: f64 = 1.48;
    let bound = MAX_PITCH.max(cur_pitch.abs());
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-bound, bound) - cur_pitch;

    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = [-fwd2[0], -fwd2[1], -fwd2[2]];

    // Keep the inferred pivot stationary. Bound translation at 5 cm even
    // if a noisy radius estimate coincides with a fast turn.
    let shift: [f64; 3] = std::array::from_fn(|i| radius * (back2[i] - back0[i]));
    let gain = 0.05 / dot3(shift, shift).sqrt().max(0.05);
    let pos0: [f64; 3] = std::array::from_fn(|i| pos0[i] + gain * shift[i]);
    with_axes(rendered, right2, up2, back2, pos0)
}

/// The camera between `a` (at 0) and `b` (at 1) at `t`: the rotation that
/// takes `a`'s axes to `b`'s, `t` of its angle about its axis (a slerp,
/// whichever hand the axes are), and `t` of the way from `a`'s position to
/// `b`'s; `b`'s projection.
fn interp_view(a: &View, b: &View, t: f64) -> View {
    let axes = |v: &View| [axis(v, 0), axis(v, 1), axis(v, 2)];
    let (from, to) = (axes(a), axes(b));
    // Q = sum over the axes of to_i from_i^T: Q from_j = to_j.
    let q: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|k| (0..3).map(|i| to[i][r] * from[i][k]).sum()));
    let cos = ((q[0][0] + q[1][1] + q[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    // Q - Q^T = 2 sin(angle) [axis]x.
    let skew = [q[2][1] - q[1][2], q[0][2] - q[2][0], q[1][0] - q[0][1]];
    let twice_sin = dot3(skew, skew).sqrt();
    let turned = if twice_sin < 1e-12 {
        from
    } else {
        let k = skew.map(|x| x / twice_sin);
        let angle = cos.acos();
        from.map(|x| rotate_axis(x, k, t * angle))
    };
    let at: [f64; 3] = std::array::from_fn(|i| a.to_world[3][i] + (b.to_world[3][i] - a.to_world[3][i]) * t);
    with_axes(b, turned[0], turned[1], turned[2], at)
}

/// `like`'s projection with these axes and position.
fn with_axes(like: &View, right: [f64; 3], up: [f64; 3], back: [f64; 3], at: [f64; 3]) -> View {
    let to_world = [
        [right[0], right[1], right[2], 0.0],
        [up[0], up[1], up[2], 0.0],
        [back[0], back[1], back[2], 0.0],
        [at[0], at[1], at[2], 1.0],
    ];
    let from_world = [
        [right[0], up[0], back[0], 0.0],
        [right[1], up[1], back[1], 0.0],
        [right[2], up[2], back[2], 0.0],
        [-dot3(at, right), -dot3(at, up), -dot3(at, back), 1.0],
    ];
    View { to_world, from_world, ..*like }
}

#[inline]
fn to_f32_16(m: &[[f64; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[r][c] as f32;
        }
    }
    out
}

// ============================================================================
// 3. The runtime (`nvngx_latewarp.dll`) and its NGX feature
// ============================================================================

/// Where the runtime may be, in the order looked at: `LARP_LATEWARP_PATH`
/// (the file, or a folder with it), `LARP_DLSS_PATH`, `LARP_STREAMLINE_DIR`,
/// the program's folder, its `dlss` and its `streamline` folders. (NVIDIA's
/// own copies under `C:\ProgramData\NVIDIA\NGX\models\latewarp` come after.)
fn dll_candidates(
    latewarp: Option<&Path>,
    dlss: Option<&Path>,
    streamline: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = latewarp {
        let named = p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dll"));
        out.push(if named { p.to_path_buf() } else { p.join(DLL) });
    }
    for dir in [dlss, streamline].into_iter().flatten() {
        out.push(dir.join(DLL));
    }
    if let Some(dir) = exe_dir {
        out.push(dir.join(DLL));
        out.push(dir.join("dlss").join(DLL));
        out.push(dir.join("streamline").join(DLL));
    }
    out
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).and_then(|v| larp_core::config::env_path_value(&v))
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))
}

/// NVIDIA's own copies of the runtime (its NGX models' updates).
const NVIDIA_MODELS: &str = r"C:\ProgramData\NVIDIA\NGX\models\latewarp";

fn search_list() -> String {
    let candidates = dll_candidates(
        env_path("LARP_LATEWARP_PATH").as_deref(),
        env_path("LARP_DLSS_PATH").as_deref(),
        env_path("LARP_STREAMLINE_DIR").as_deref(),
        exe_dir().as_deref(),
    );
    candidates.iter().map(|p| p.display().to_string()).chain([format!("{NVIDIA_MODELS}\\**")]).collect::<Vec<_>>().join(", ")
}

/// The runtime, found once ([`dll_candidates`], then NVIDIA's copies).
pub(crate) fn latewarp_dll_path() -> Option<PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let candidates = dll_candidates(
                env_path("LARP_LATEWARP_PATH").as_deref(),
                env_path("LARP_DLSS_PATH").as_deref(),
                env_path("LARP_STREAMLINE_DIR").as_deref(),
                exe_dir().as_deref(),
            );
            candidates
                .into_iter()
                .find(|p| p.is_file())
                .or_else(|| find_file_recursive(Path::new(NVIDIA_MODELS), DLL, 4))
        })
        .clone()
}

fn find_file_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target)) {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_file_recursive(&p, target, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

/// The runtime's folder while Frame Warp is on, for NGX's search
/// (`crate::dlss::prepare`).
pub(crate) fn latewarp_search_dir() -> Option<String> {
    if !active() {
        return None;
    }
    latewarp_dll_path().and_then(|p| p.parent().map(|d| d.display().to_string()))
}

/// Said once each.
static CREATE_SAID: AtomicBool = AtomicBool::new(false);
static EVALUATE_SAID: AtomicBool = AtomicBool::new(false);

/// NGX's Frame Warp feature on one lane, its parameter map and the four
/// matrices it reads by pointer.
struct NgxLatewarp {
    params: *mut crate::dlss::Params,
    handle: *mut c_void,
    size: [u32; 2],
    frame_id: u32,
    mats: Box<[[f32; 16]; 4]>,
    failed: bool,
    /// NGX's answers to the last creation and evaluation (the smoke test's).
    created: Option<u32>,
    evaluated: Option<u32>,
    /// Features made for another size and the warps still to record on the
    /// lane before each is let go (the lists that named it have run by then).
    retired: Vec<(*mut c_void, u32)>,
}

impl NgxLatewarp {
    fn new() -> Result<Self, String> {
        let dll = latewarp_dll_path().ok_or_else(|| format!("{DLL} not found"))?;
        let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
        let _held = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: the core's export; it writes the map's pointer.
        let r = unsafe { (ngx.allocate)(&mut params) };
        if !crate::dlss::succeeded(r) || params.is_null() {
            return Err(format!("no NGX parameter map ({})", crate::dlss::result_text(r)));
        }
        tracing::info!(dll = %dll.display(), "frame warp: NGX parameter map made for feature 15");
        Ok(Self {
            params,
            handle: std::ptr::null_mut(),
            size: [0, 0],
            frame_id: 0,
            mats: Box::new([[0.0; 16]; 4]),
            failed: false,
            created: None,
            evaluated: None,
            retired: Vec::new(),
        })
    }

    /// Records on `list` the warp of `color` (in a shader's read outside the
    /// pixel stage) into `output` (unordered access), `out_size`, with the
    /// frame's `depth` of `depth_size`, from the `rendered` camera to
    /// `target`. Err: why not.
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        color: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        target: &View,
        rendered: &View,
    ) -> Result<(), Unwarped> {
        if self.failed {
            return Err(Unwarped::NoFeature);
        }
        let Some(ngx) = crate::dlss::ngx() else {
            self.failed = true;
            return Err(Unwarped::NoFeature);
        };
        let _held = crate::dlss::lock();
        let map = crate::dlss::Map { params: self.params, layout: ngx.layout };
        self.retired.retain_mut(|(handle, left)| {
            *left = left.saturating_sub(1);
            if *left == 0 {
                // SAFETY: a feature of ours, named by no list that may still run.
                unsafe { (ngx.release)(*handle) };
            }
            *left != 0
        });
        if self.handle.is_null() || self.size != out_size {
            if !self.handle.is_null() {
                self.retired.push((self.handle, 32));
                self.handle = std::ptr::null_mut();
            }
            map.set_u32(c"CreationNodeMask", 1);
            map.set_u32(c"VisibilityNodeMask", 1);
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: an open list of ours, feature 15, a live map.
            let r = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_LATEWARP, self.params, &mut handle) };
            self.created = Some(r);
            if !crate::dlss::succeeded(r) || handle.is_null() {
                if !CREATE_SAID.swap(true, Relaxed) {
                    tracing::warn!(
                        result = %crate::dlss::result_text(r),
                        width = out_size[0],
                        height = out_size[1],
                        "frame warp: NGX would not make feature 15 (Reflex 2 Frame Warp); pictures are shown unwarped \
                         (said once)"
                    );
                }
                self.failed = true;
                return Err(Unwarped::NoFeature);
            }
            self.handle = handle;
            self.size = out_size;
            tracing::info!(width = out_size[0], height = out_size[1], "frame warp: NGX feature 15 made");
        }

        // The four row-major camera matrices, `Latewarp.MatrixBuffer` left
        // null: the runtime then picks its single-pass gather kernel below
        // 2 degrees (vodka).
        self.mats[0] = to_f32_16(&target.from_world);
        self.mats[1] = to_f32_16(&target.to_clip);
        self.mats[2] = to_f32_16(&rendered.from_world);
        self.mats[3] = to_f32_16(&rendered.to_clip);

        map.set_resource(c"Latewarp.HudlessColor", color.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
        map.set_resource(c"Latewarp.MatrixBuffer", std::ptr::null_mut());
        map.set_pointer(c"Latewarp.WorldToViewMatrix", self.mats[0].as_ptr().cast());
        map.set_pointer(c"Latewarp.ViewToClipMatrix", self.mats[1].as_ptr().cast());
        map.set_pointer(c"Latewarp.PrevRenderedWorldToViewMatrix", self.mats[2].as_ptr().cast());
        map.set_pointer(c"Latewarp.PrevRenderedViewToClipMatrix", self.mats[3].as_ptr().cast());
        let rect = |x: &std::ffi::CStr, y: &std::ffi::CStr, w: &std::ffi::CStr, h: &std::ffi::CStr, size: [u32; 2]| {
            map.set_u32(x, 0);
            map.set_u32(y, 0);
            map.set_u32(w, size[0]);
            map.set_u32(h, size[1]);
        };
        rect(
            c"Latewarp.HudlessColor.Subrect.Base.X",
            c"Latewarp.HudlessColor.Subrect.Base.Y",
            c"Latewarp.HudlessColor.Subrect.Width",
            c"Latewarp.HudlessColor.Subrect.Height",
            out_size,
        );
        rect(
            c"Latewarp.Output.Subrect.Base.X",
            c"Latewarp.Output.Subrect.Base.Y",
            c"Latewarp.Output.Subrect.Width",
            c"Latewarp.Output.Subrect.Height",
            out_size,
        );
        rect(
            c"Latewarp.Depth.Subrect.Base.X",
            c"Latewarp.Depth.Subrect.Base.Y",
            c"Latewarp.Depth.Subrect.Width",
            c"Latewarp.Depth.Subrect.Height",
            depth_size,
        );
        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);

        // SAFETY: an open list of ours; the inputs readable by a compute
        // shader, the output in unordered access; `self.mats` outlives the call.
        let r = unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        self.evaluated = Some(r);
        if !crate::dlss::succeeded(r) {
            if !EVALUATE_SAID.swap(true, Relaxed) {
                tracing::warn!(
                    result = %crate::dlss::result_text(r),
                    "frame warp: NGX's evaluation of feature 15 failed; pictures are shown unwarped from now on (said \
                     once)"
                );
            }
            self.failed = true;
            return Err(Unwarped::Evaluation);
        }
        Ok(())
    }
}

// ============================================================================
// 4. Lanes, the card's time and the ten-second lines
// ============================================================================

/// A picture of ours that Frame Warp reads or writes rests here: readable by
/// a copy, a pixel shader and a compute shader.
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_COPY_SOURCE.0,
);

/// Timestamp pairs a lane keeps: a warp's pair is read this many warps
/// after half of them (its list has long run by then).
const RING: u32 = 64;

/// The card's time of the warps on one queue: a ring of timestamp pairs,
/// each resolved into a mapped read-back buffer.
struct Timer {
    heap: ID3D12QueryHeap,
    _readback: ID3D12Resource,
    ptr: *const u64,
    freq: u64,
    present_queue: bool,
    recorded: u32,
    kinds: [Option<Kind>; RING as usize],
}

impl Timer {
    fn new(host: &Host, present_queue: bool) -> Option<Timer> {
        let freq = host.timestamp_frequency(present_queue)?;
        let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * RING, NodeMask: 0 };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain object creation.
        unsafe { host.device.CreateQueryHeap(&desc, &mut heap) }.ok()?;
        let heap = heap?;
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let buffer = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(16 * RING),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain object creation.
        unsafe {
            host.device.CreateCommittedResource(
                &props,
                D3D12_HEAP_FLAG_NONE,
                &buffer,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
        }
        .ok()?;
        let readback = readback?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: a read-back buffer, mapped for the run.
        unsafe { readback.Map(0, None, Some(&mut ptr)) }.ok()?;
        Some(Timer {
            heap,
            _readback: readback,
            ptr: ptr.cast::<u64>(),
            freq,
            present_queue,
            recorded: 0,
            kinds: [None; RING as usize],
        })
    }

    /// The slot the next warp is timed in, its first stamp recorded on
    /// `list`; and the warp read back from half the ring ago, if any.
    fn begin(&mut self, list: &ID3D12GraphicsCommandList) -> (u32, Option<(Kind, f32)>) {
        let slot = self.recorded % RING;
        let old = (self.recorded >= RING / 2).then(|| (self.recorded - RING / 2) % RING).and_then(|old| {
            let kind = self.kinds[old as usize].take()?;
            // SAFETY: the mapped buffer holds `2 * RING` stamps.
            let (t0, t1) = unsafe { (*self.ptr.add(2 * old as usize), *self.ptr.add(2 * old as usize + 1)) };
            let ms = (t1 > t0).then(|| (t1 - t0) as f64 * 1000.0 / self.freq as f64)?;
            (ms <= 50.0).then_some((kind, ms as f32))
        });
        // SAFETY: an open list of ours and our heap.
        unsafe { list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot) };
        (slot, old)
    }

    fn end(&mut self, list: &ID3D12GraphicsCommandList, slot: u32, kind: Kind) {
        // SAFETY: an open list of ours, our heap and read-back buffer.
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot + 1);
            list.ResolveQueryData(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot, 2, &self._readback, 16 * u64::from(slot));
        }
        self.kinds[slot as usize] = Some(kind);
        self.recorded = self.recorded.wrapping_add(1);
    }
}

/// The two kinds of pictures counted apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The title's own.
    Title = 0,
    /// Frame generation's.
    Generated = 1,
}

/// Why a picture was shown unwarped while Frame Warp is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Unwarped {
    /// No plane over it: the interface is drawn into it.
    Interface,
    /// No NGX feature (no runtime, NGX not ready, or NGX would not make it).
    NoFeature,
    /// NGX's evaluation failed.
    Evaluation,
    /// No depth or camera came with the frame.
    NoInputs,
    /// A texture of ours could not be made.
    NoTexture,
    /// Read back at once (a saved frame): shown as the title drew it.
    ReadBack,
    /// Frame generation runs and `frame_warp_fg = off`.
    FgOff,
    /// A generated picture under `frame_warp_fg = real`.
    FgReal,
    /// The look is not the player's (the layer's menu, a wheel) or the
    /// camera changed kind since the frame.
    Locked,
}

impl Unwarped {
    fn text(self) -> &'static str {
        match self {
            Unwarped::Interface => "interface drawn into the picture (no plane over it)",
            Unwarped::NoFeature => "no NGX feature",
            Unwarped::Evaluation => "NGX evaluation failed",
            Unwarped::NoInputs => "no depth or camera with the frame",
            Unwarped::NoTexture => "no texture of ours",
            Unwarped::ReadBack => "read back at once",
            Unwarped::FgOff => "frame_warp_fg = off",
            Unwarped::FgReal => "generated, frame_warp_fg = real",
            Unwarped::Locked => "look locked or camera changed",
        }
    }

    /// Not asked for: a WARN says it.
    fn failure(self) -> bool {
        !matches!(self, Unwarped::ReadBack | Unwarped::FgOff | Unwarped::FgReal | Unwarped::Locked)
    }
}

/// What was counted of one kind of picture since the last line.
#[derive(Default)]
struct Counts {
    warped: u64,
    /// Aimed, and turned under 0.02 degrees: shown as they are.
    still: u64,
    gpu_ms: Vec<f32>,
    aim_age_ms: Vec<f32>,
    angle_deg: Vec<f32>,
    camera_age_ms: Vec<f32>,
    /// The turn asked for before the budget, and how many warps the budget cut.
    wanted_deg: Vec<f32>,
    clamped: u64,
    /// How old the turn on screen is after the warp: the title camera's age,
    /// less the part of it the warp made up (the applied share of the turn
    /// asked for, brought to the aim's age).
    shown_age_ms: Vec<f32>,
    /// Aims with mouse input beyond the camera's, with pad input, with none.
    looked: u64,
    mouse: u64,
    pad: u64,
    without: u64,
    unwarped: Vec<(Unwarped, u64)>,
}

impl Counts {
    fn any(&self) -> bool {
        self.warped != 0 || self.still != 0 || !self.unwarped.is_empty() || !self.gpu_ms.is_empty()
    }

    fn look(&mut self, look: Look) {
        self.looked += u64::from(look.mouse || look.pad);
        self.mouse += u64::from(look.mouse);
        self.pad += u64::from(look.pad);
        self.without += u64::from(!look.mouse && !look.pad);
    }

    fn unwarped(&mut self, why: Unwarped, n: u64) {
        match self.unwarped.iter_mut().find(|(w, _)| *w == why) {
            Some((_, count)) => *count += n,
            None => self.unwarped.push((why, n)),
        }
    }
}

/// The mean and the 95th percentile (nearest rank) of `values`.
fn mean_p95(values: &mut [f32]) -> Option<(f32, f32)> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64;
    let rank = ((values.len() - 1) as f64 * 0.95).round() as usize;
    Some((mean as f32, values[rank]))
}

/// Where the look input comes from (the ten-second line).
const AIM_SOURCE: &str = "the pad state the title reads (input script merged in) and the direct camera's mouse counts";

/// One kind's ten-second line.
fn kind_line(name: &str, c: &mut Counts, seconds: f64, calibration: &str) -> String {
    let stat = |v: &mut Vec<f32>, unit: &str, digits: usize| match mean_p95(v) {
        Some((mean, p95)) => format!("mean {mean:.digits$} {unit} p95 {p95:.digits$} {unit}"),
        None => "none".to_owned(),
    };
    let mut line = format!(
        "frame warp, {name}, last {seconds:.1} s: {} warped, {} turned under 0.02 degrees",
        c.warped, c.still
    );
    line.push_str(&format!(
        "; warp card time {} ({} timed)",
        stat(&mut c.gpu_ms, "ms", 3),
        c.gpu_ms.len()
    ));
    line.push_str(&format!("; aim age {}", stat(&mut c.aim_age_ms, "ms", 1)));
    line.push_str(&format!("; warp angle {}", stat(&mut c.angle_deg, "degrees", 2)));
    line.push_str(&format!("; title camera age at the warp {}", stat(&mut c.camera_age_ms, "ms", 1)));
    line.push_str(&format!(
        "; turn asked {}, {} cut by the budget; turn age shown {}",
        stat(&mut c.wanted_deg, "degrees", 2),
        c.clamped,
        stat(&mut c.shown_age_ms, "ms", 1)
    ));
    line.push_str(&format!(
        "; aims from {AIM_SOURCE}: {} with look input (mouse {}, pad {}), {} without",
        c.looked,
        c.mouse,
        c.pad,
        c.without
    ));
    if !c.unwarped.is_empty() {
        let list: Vec<String> = c.unwarped.iter().map(|(why, n)| format!("{} {n}", why.text())).collect();
        line.push_str(&format!("; unwarped: {}", list.join(", ")));
    }
    line.push_str(&format!("; calibration {calibration}"));
    line
}

struct Telemetry {
    since: Instant,
    kinds: [Counts; 2],
}

fn telemetry() -> MutexGuard<'static, Option<Telemetry>> {
    static TELEMETRY: Mutex<Option<Telemetry>> = Mutex::new(None);
    TELEMETRY.lock().unwrap_or_else(|e| e.into_inner())
}

fn count(kind: Kind, f: impl FnOnce(&mut Counts)) {
    let mut t = telemetry();
    let t = t.get_or_insert_with(|| Telemetry { since: Instant::now(), kinds: Default::default() });
    f(&mut t.kinds[kind as usize]);
}

/// A picture of `kind` shown unwarped while Frame Warp is on, `n` times.
pub(crate) fn note_unwarped(kind: Kind, why: Unwarped, n: u64) {
    if active() && n != 0 {
        count(kind, |c| c.unwarped(why, n));
    }
}

/// The ten-second lines, when ten seconds have passed: one per kind with
/// anything counted, and one WARN for pictures shown unwarped for a reason
/// not asked for.
fn report_if_due() {
    let taken = {
        let mut t = telemetry();
        match t.as_ref() {
            Some(t) if t.since.elapsed() >= Duration::from_secs(10) => {}
            _ => return,
        }
        t.take()
    };
    let Some(mut t) = taken else { return };
    let seconds = t.since.elapsed().as_secs_f64();
    let calibration = pose().calibration();
    let mut failures: Vec<String> = Vec::new();
    for (kind, name) in [(Kind::Title, "title pictures"), (Kind::Generated, "generated pictures")] {
        let c = &mut t.kinds[kind as usize];
        if !c.any() {
            continue;
        }
        tracing::info!("{}", kind_line(name, c, seconds, &calibration));
        for (why, n) in &c.unwarped {
            if why.failure() {
                failures.push(format!("{name}: {} {n}", why.text()));
            }
        }
    }
    if !failures.is_empty() {
        tracing::warn!(
            "frame warp: pictures shown unwarped in the last {seconds:.1} s while it is on ({})",
            failures.join(", ")
        );
    }
    *telemetry() = Some(Telemetry { since: Instant::now(), kinds: Default::default() });
}

/// What a lane keeps: its feature, its textures and its timer.
#[derive(Default)]
struct Lane {
    ngx: Option<NgxLatewarp>,
    tried: bool,
    /// Our copy of the title's picture (without frame generation) and the
    /// warp's output, each with the size and format it was made for.
    src: Option<(ID3D12Resource, [u32; 2], DXGI_FORMAT)>,
    out: Option<(ID3D12Resource, [u32; 2], DXGI_FORMAT)>,
    timer: Option<Timer>,
    timer_tried: Option<bool>,
    /// The mirrored margin's pass (made once; none if it could not be) and
    /// textures (section 5), and textures of earlier sizes that lists in
    /// flight may still read.
    margin_pass: Option<MarginPass>,
    margin_tried: bool,
    margin: Option<Margin>,
    margin_kept: VecDeque<ID3D12Resource>,
}

// SAFETY: NGX's objects are used under `crate::dlss::lock`; the timer's
// mapping is read under the engine's lock; the rest are free-threaded.
unsafe impl Send for Lane {}

impl Lane {
    /// Whether a warp can be recorded: the feature's map is made (once) and
    /// nothing failed.
    fn ready(&mut self) -> Result<(), Unwarped> {
        if !self.tried {
            self.tried = true;
            match NgxLatewarp::new() {
                Ok(ngx) => self.ngx = Some(ngx),
                Err(why) => {
                    if !CREATE_SAID.swap(true, Relaxed) {
                        tracing::warn!("frame warp: no NGX feature 15 ({why}); pictures are shown unwarped (said once)");
                    }
                }
            }
        }
        match &self.ngx {
            Some(ngx) if !ngx.failed => Ok(()),
            _ => Err(Unwarped::NoFeature),
        }
    }

    fn timer(&mut self, host: &Host, present_queue: bool) -> Option<&mut Timer> {
        if self.timer_tried != Some(present_queue) {
            self.timer_tried = Some(present_queue);
            self.timer = Timer::new(host, present_queue);
        }
        self.timer.as_mut().filter(|t| t.present_queue == present_queue)
    }
}

/// A texture of ours of `size` and `format` in `slot`, made if the one there
/// is of another size or format (the old one lives on in the lists that hold it).
fn ensure(
    slot: &mut Option<(ID3D12Resource, [u32; 2], DXGI_FORMAT)>,
    size: [u32; 2],
    format: DXGI_FORMAT,
    writable: bool,
) -> Option<ID3D12Resource> {
    if let Some((t, s, f)) = slot.as_ref()
        && *s == size
        && *f == format
    {
        return Some(t.clone());
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: if writable { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let made = crate::dlssfg::texture(&desc, REST)?;
    *slot = Some((made.clone(), size, format));
    Some(made)
}

/// The lanes: 0, the graphics queue's (the present's copy, frame
/// generation's copy of the title's picture); 1, the lists that show frame
/// generation's pictures.
const GRAPHICS: usize = 0;

fn lanes() -> MutexGuard<'static, [Lane; 2]> {
    static LANES: OnceLock<Mutex<[Lane; 2]>> = OnceLock::new();
    LANES.get_or_init(|| Mutex::new(Default::default())).lock().unwrap_or_else(|e| e.into_inner())
}

/// Records on `list` the warp of `color` (ours, in [`REST`]) into the lane's
/// output, both left in [`REST`]; times it; counts it as `kind`. The output,
/// or why not.
#[allow(clippy::too_many_arguments)]
fn warp(
    lane: &mut Lane,
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    present_queue: bool,
    kind: Kind,
    color: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    depth: (&ID3D12Resource, [u32; 2], bool),
    rendered: &View,
    target: &View,
) -> Result<ID3D12Resource, Unwarped> {
    lane.ready()?;
    let out = ensure(&mut lane.out, size, format, true).ok_or(Unwarped::NoTexture)?;
    let stamp = lane.timer(host, present_queue).map(|t| t.begin(list));
    if let Some((_, Some((timed, ms)))) = stamp {
        count(timed, |c| c.gpu_ms.push(ms));
    }
    let done = match record_margin(lane, host, list, color, size, format, (depth.0, depth.1)) {
        // The warp reads and writes the wider pictures; the frame is their
        // middle.
        Some(m) => {
            let done = lane.ngx.as_mut().ok_or(Unwarped::NoFeature).and_then(|ngx| {
                let (wide_target, wide_rendered) = (padded_view(target, m.scale), padded_view(rendered, m.scale));
                ngx.evaluate(list, &m.color, &m.depth, &m.out, m.size, m.depth_size, depth.2, &wide_target, &wide_rendered)
            });
            if done.is_ok() {
                record_middle(list, &m, &out, size);
            } else {
                // SAFETY: an open list of ours; the wider output left in
                // unordered access by `record_margin`.
                unsafe { list.ResourceBarrier(&[transition(&m.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST)]) };
            }
            done
        }
        None => {
            // SAFETY: an open list of ours; our textures in their states of rest.
            unsafe { list.ResourceBarrier(&[transition(&out, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]) };
            let done = lane.ngx.as_mut().ok_or(Unwarped::NoFeature).and_then(|ngx| {
                ngx.evaluate(list, color, depth.0, &out, size, depth.1, depth.2, target, rendered)
            });
            // SAFETY: as above.
            unsafe { list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST)]) };
            done
        }
    };
    if let (Some((slot, _)), Some(timer)) = (stamp, lane.timer.as_mut()) {
        timer.end(list, slot, kind);
    }
    done.map(|()| out)
}

/// A frame's depth and camera as Frame Warp takes them.
pub(crate) struct WarpFrameInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) depth_size: [u32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reset: bool,
    pub(crate) view: View,
    pub(crate) consumed: ConsumedInput,
}

/// A warp of the title's picture, aimed before the list that records it.
pub(crate) struct Plan {
    inputs: WarpFrameInputs,
    aimed: Aimed,
}

/// Where a picture is turned to, by how much, and how old its input and its
/// camera are.
struct Aimed {
    target: View,
    angle_deg: f64,
    aim_age_ms: Option<f64>,
    camera_age_ms: f64,
    /// The turn before the budget.
    wanted_deg: f64,
}

/// Under this a picture is shown as it is.
const STILL_DEG: f64 = 0.02;

/// The aim for the title's frame `inputs`, its look input counted as `kind`.
fn aim(inputs: &WarpFrameInputs, kind: Kind) -> Aimed {
    let now = now_ns();
    let delay = (f64::from(f32::from_bits(INPUT_DELAY_MS_BITS.load(Relaxed))) * 1_000_000.0) as u64;
    let c = inputs.consumed;
    let pred = {
        let mut tracker = pose();
        let reset = inputs.reset
            || look_locked()
            || c.generation != GENERATION.load(Acquire)
            || c.first != FIRST_PERSON.load(Relaxed)
            || c.vehicle != VEHICLE.load(Relaxed);
        tracker.predict(&inputs.view, c, now, delay, reset)
    };
    let [dyaw, dpitch] = pred.turn;
    let angle_deg = dyaw.hypot(dpitch).to_degrees();
    if TRACE.load(Relaxed) {
        tracing::info!(
            frame_ns = c.frame_ns,
            mouse_ns = c.mouse_ts,
            pad_ns = c.stick_ts,
            first = c.first,
            vehicle = c.vehicle,
            observed = ?pred.observed,
            raw = ?pred.raw,
            applied = ?pred.turn,
            next_frame_residual = ?pred.error,
            radius = pred.radius,
            newer = pred.newer,
            trusted = pred.trusted,
            age_ms = pred.age_ms,
            "frame warp: camera trace (radians)"
        );
    }
    count(kind, |c| c.look(pred.look));
    Aimed {
        target: orbit_view(&inputs.view, dyaw, dpitch, pred.radius),
        angle_deg,
        aim_age_ms: pred.aim_age_ms,
        camera_age_ms: now.saturating_sub(c.frame_ns) as f64 * 1e-6,
        wanted_deg: pred.raw[0].hypot(pred.raw[1]).to_degrees(),
    }
}

/// How old the turn on screen is after a warp that applied `applied` of the
/// `wanted` degrees asked for: the part made up is as old as the aim, the
/// rest as old as the title's camera.
fn shown_age_ms(camera_age_ms: f64, aim_age_ms: f64, applied: f64, wanted: f64) -> f64 {
    let share = if wanted > 1e-9 { (applied / wanted).clamp(0.0, 1.0) } else { 1.0 };
    camera_age_ms - (camera_age_ms - aim_age_ms.min(camera_age_ms)) * share
}

fn warped(kind: Kind, aimed: &Aimed) {
    count(kind, |c| {
        c.warped += 1;
        c.angle_deg.push(aimed.angle_deg as f32);
        if let Some(age) = aimed.aim_age_ms {
            c.aim_age_ms.push(age as f32);
        }
        c.camera_age_ms.push(aimed.camera_age_ms as f32);
        c.wanted_deg.push(aimed.wanted_deg as f32);
        if aimed.wanted_deg > aimed.angle_deg + 1e-3 {
            c.clamped += 1;
        }
        let shown = shown_age_ms(
            aimed.camera_age_ms,
            aimed.aim_age_ms.unwrap_or(0.0),
            aimed.angle_deg,
            aimed.wanted_deg,
        );
        c.shown_age_ms.push(shown as f32);
    });
}

/// Without frame generation: the warp of the present's picture (`size`,
/// `format`; `planes_over` planes go over it), if one is due, with what it
/// needs ready, taking the frame's inputs (`crate::dlssfg`). With a plan the
/// caller brackets the title's picture for a copy's read.
pub(crate) fn plan_direct(planes_over: usize, read_now: bool, size: [u32; 2], format: DXGI_FORMAT) -> Option<Plan> {
    if !active() {
        return None;
    }
    let Some(inputs) = crate::dlssfg::take_for_framewarp() else {
        note_unwarped(Kind::Title, Unwarped::NoInputs, 1);
        return None;
    };
    // Aimed whatever comes of it: the calibration follows every frame.
    let aimed = aim(&inputs, Kind::Title);
    let why = if read_now {
        Some(Unwarped::ReadBack)
    } else if planes_over == 0 {
        Some(Unwarped::Interface)
    } else {
        None
    };
    if let Some(why) = why {
        note_unwarped(Kind::Title, why, 1);
        return None;
    }
    if aimed.angle_deg < STILL_DEG {
        count(Kind::Title, |c| c.still += 1);
        return None;
    }
    let ready = {
        let mut lanes = lanes();
        let lane = &mut lanes[GRAPHICS];
        lane.ready().and_then(|()| {
            let src = ensure(&mut lane.src, size, format, false);
            let out = ensure(&mut lane.out, size, format, true);
            src.zip(out).map(|_| ()).ok_or(Unwarped::NoTexture)
        })
    };
    if let Err(why) = ready {
        note_unwarped(Kind::Title, why, 1);
        return None;
    }
    Some(Plan { inputs, aimed })
}

/// Records `plan` on `list`: the title's picture `title` (bracketed for a
/// copy's read) copied into ours and warped. The picture to show (the warp's
/// output, or our copy unwarped if the warp failed) and what the list holds
/// until it has run.
pub(crate) fn record_direct(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    plan: Plan,
    title: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<(ID3D12Resource, Box<dyn std::any::Any + Send>)> {
    let mut lanes = lanes();
    let lane = &mut lanes[GRAPHICS];
    let src = ensure(&mut lane.src, size, format, false)?;
    // SAFETY: an open list of ours; the title's picture where a copy reads
    // it, ours at rest and left there.
    unsafe {
        list.ResourceBarrier(&[transition(&src, REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyResource(&src, title);
        list.ResourceBarrier(&[transition(&src, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
    }
    let inputs = &plan.inputs;
    let depth = (&inputs.depth, inputs.depth_size, inputs.depth_inverted);
    let result = warp(lane, host, list, false, Kind::Title, &src, size, format, depth, &inputs.view, &plan.aimed.target);
    drop(lanes);
    let shown = match result {
        Ok(out) => {
            warped(Kind::Title, &plan.aimed);
            out
        }
        Err(why) => {
            note_unwarped(Kind::Title, why, 1);
            src.clone()
        }
    };
    Some((shown.clone(), Box::new((src, shown, plan.inputs.depth))))
}

/// The lane of the lists that show frame generation's pictures.
const SHOWS: usize = 1;

/// Under frame generation (`frame_warp_fg` real or all): what the pacer's
/// warps of a title frame's pictures need. The depth is our copy of the
/// frame's for its set of pictures (`crate::dlssfg`), which the title's next
/// frame does not write.
pub(crate) struct FrameAim {
    depth: ID3D12Resource,
    depth_size: [u32; 2],
    depth_inverted: bool,
    view: View,
    consumed: ConsumedInput,
    /// The frame before, its camera and input, where the step from it was
    /// no cut: the generated pictures stand between the two.
    earlier: Option<(View, ConsumedInput)>,
    /// Generated pictures shown before the title's.
    each: u32,
    fg: FgMode,
}

/// Under frame generation, at a frame of the title's (its camera `view`,
/// input `consumed`; `cut` where the title's camera cuts, `anew` where the
/// generation starts anew and its pictures stand for this camera): learns
/// from its camera, and gives what its pictures' warps need, `depth` our
/// copy of its depth (`depth_size`, inverted or not; none: no warp),
/// `generated` pictures shown before its own, `planes_over` planes laid
/// over each.
#[allow(clippy::too_many_arguments)]
pub(crate) fn frame_aim(
    view: View,
    consumed: ConsumedInput,
    cut: bool,
    anew: bool,
    depth: Option<(ID3D12Resource, [u32; 2], bool)>,
    generated: u32,
    planes_over: usize,
) -> Option<Arc<FrameAim>> {
    if !active() {
        return None;
    }
    let fg = fg_mode();
    if fg == FgMode::Off {
        note_unwarped(Kind::Title, Unwarped::FgOff, 1);
        note_unwarped(Kind::Generated, Unwarped::FgOff, u64::from(generated));
        return None;
    }
    let reset = cut
        || look_locked()
        || consumed.generation != GENERATION.load(Acquire)
        || consumed.first != FIRST_PERSON.load(Relaxed)
        || consumed.vehicle != VEHICLE.load(Relaxed);
    let earlier = pose().observe(&view, consumed, reset).map(|step| step.earlier).filter(|_| !anew);
    let generated_why = if fg == FgMode::Real { Unwarped::FgReal } else { Unwarped::Interface };
    if planes_over == 0 {
        note_unwarped(Kind::Title, Unwarped::Interface, 1);
        note_unwarped(Kind::Generated, generated_why, u64::from(generated));
        return None;
    }
    let Some((depth, depth_size, depth_inverted)) = depth else {
        note_unwarped(Kind::Title, Unwarped::NoTexture, 1);
        note_unwarped(Kind::Generated, Unwarped::NoTexture, u64::from(generated));
        return None;
    };
    Some(Arc::new(FrameAim { depth, depth_size, depth_inverted, view, consumed, earlier, each: generated, fg }))
}

/// At its show (`crate::dlssfg`'s pacer), right before its planes: records
/// on `list` the warp of a picture of `aim`'s frame, `color` (ours, of
/// `size` and `format`, in `rest`, left there), aimed at the look input now.
/// The title's own picture (`generated` none) stands for the frame's camera;
/// generated picture `i` for the camera (i + 1) / (each + 1) of the way from
/// the frame before's, and for the input between theirs. `present_queue`:
/// the list goes to the present queue. The warp's output, readable by a
/// copy and a pixel shader; none: the picture is shown as it is.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_show(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    present_queue: bool,
    aim: &FrameAim,
    color: &ID3D12Resource,
    rest: D3D12_RESOURCE_STATES,
    generated: Option<usize>,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<ID3D12Resource> {
    if !active() {
        return None;
    }
    let kind = if generated.is_some() { Kind::Generated } else { Kind::Title };
    if aim.fg == FgMode::Real && generated.is_some() {
        note_unwarped(kind, Unwarped::FgReal, 1);
        return None;
    }
    let now = now_ns();
    let c = aim.consumed;
    if look_locked()
        || c.generation != GENERATION.load(Acquire)
        || c.first != FIRST_PERSON.load(Relaxed)
        || c.vehicle != VEHICLE.load(Relaxed)
    {
        note_unwarped(kind, Unwarped::Locked, 1);
        return None;
    }
    let t = generated.map_or(1.0, |i| (i as f64 + 1.0) / (f64::from(aim.each) + 1.0));
    let (base, mark) = match (&aim.earlier, generated) {
        (Some((v0, c0)), Some(_)) => (interp_view(v0, &aim.view, t), Mark::between(*c0, c, t)),
        _ => (aim.view, Mark::of(c)),
    };
    let delay = (f64::from(f32::from_bits(INPUT_DELAY_MS_BITS.load(Relaxed))) * 1_000_000.0) as u64;
    let (target, angle_deg, look, aim_age_ms, wanted_deg) = pose().aim_at(&base, mark, c, now, delay);
    count(kind, |counts| counts.look(look));
    let say = |shown: &View| {
        if TRACE.load(Relaxed) {
            trace_show(kind, generated, now, &base, shown, angle_deg, wanted_deg, look);
        }
    };
    if angle_deg < STILL_DEG {
        count(kind, |counts| counts.still += 1);
        say(&base);
        return None;
    }
    let aimed = Aimed {
        target,
        angle_deg,
        aim_age_ms,
        camera_age_ms: now.saturating_sub(c.frame_ns) as f64 * 1e-6,
        wanted_deg,
    };
    let mut lanes = lanes();
    let lane = &mut lanes[SHOWS];
    if let Err(why) = lane.ready() {
        note_unwarped(kind, why, 1);
        drop(lanes);
        say(&base);
        return None;
    }
    if rest != REST {
        // SAFETY: an open list of ours; `color` ours, in `rest`.
        unsafe { list.ResourceBarrier(&[transition(color, rest, REST)]) };
    }
    let depth = (&aim.depth, aim.depth_size, aim.depth_inverted);
    let result = warp(lane, host, list, present_queue, kind, color, size, format, depth, &base, &aimed.target);
    if rest != REST {
        // SAFETY: as above.
        unsafe { list.ResourceBarrier(&[transition(color, REST, rest)]) };
    }
    drop(lanes);
    match result {
        Ok(out) => {
            warped(kind, &aimed);
            say(&aimed.target);
            Some(out)
        }
        Err(why) => {
            note_unwarped(kind, why, 1);
            say(&base);
            None
        }
    }
}

/// The camera `v` looks along: yaw to the right of world +Y and pitch up, in
/// degrees (as [`observed_camera_delta`] measures a step).
fn yaw_pitch_deg(v: &View) -> (f64, f64) {
    let f = axis(v, 2).map(|x| -x);
    (f[0].atan2(f[1]).to_degrees(), f[2].atan2(f[0].hypot(f[1])).to_degrees())
}

/// Under `LARP_FRAME_WARP_TRACE=1`, one line a picture shown under frame
/// generation: the camera it was rendered for (for a generated picture, the
/// one it stands for) and the camera it was shown at, so a run tells how
/// evenly the shown camera turned from picture to picture against the
/// rendered one (tools\fwshow.py).
#[allow(clippy::too_many_arguments)]
fn trace_show(kind: Kind, generated: Option<usize>, now: u64, base: &View, shown: &View, applied: f64, wanted: f64, look: Look) {
    let (by, bp) = yaw_pitch_deg(base);
    let (sy, sp) = yaw_pitch_deg(shown);
    let (scales, trust) = {
        let p = pose();
        (p.scales(), [p.stick_yaw.trust, p.stick_pitch.trust])
    };
    tracing::info!(
        "frame warp show: t_ns={now} kind={kind:?} i={} base_yaw={by:.4} base_pitch={bp:.4} shown_yaw={sy:.4} \
         shown_pitch={sp:.4} applied={applied:.4} wanted={wanted:.4} pad={} mouse={} scale_yaw={:.6} \
         scale_pitch={:.6} trust={}/{} steady={}",
        generated.map_or(-1, |i| i as i64),
        u8::from(look.pad),
        u8::from(look.mouse),
        scales[2],
        scales[3],
        trust[0],
        trust[1],
        u8::from(STEADY.load(Relaxed)),
    );
}

// ============================================================================
// 5. A mirrored margin around the warp's picture and depth
// ============================================================================
//
// A turn moves the picture, and along the edges it moves away from there is
// nothing rendered to take: `nvngx_latewarp.dll` fills that strip from the
// edge line. So the warp is given a picture and a depth with a mirrored
// margin around them (`LARP_FRAME_WARP_EDGE_PAD` pixels a side), and cameras
// whose projections cover that wider picture; the frame is the middle of its
// output. What the margin brings in is the picture's own edge reflected, not
// what is really there, but with the edge's texture. A turn wider than the
// margin still shows the edge line past it. From vodka-fw (tomk134/vodka-fw
// at 3d9d7e9ba1, patch series on vodka v0.7.0: 1d559c9a), onto larp's lanes.

const MARGIN_HLSL: &str = r#"
cbuffer Cb : register(b0) {
    int2 g_src_size;
    int2 g_pad;
};
Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

int mirrored(int v, int n) {
    v = v < 0 ? -v - 1 : v;
    v = v >= n ? 2 * n - 1 - v : v;
    return clamp(v, 0, n - 1);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy) - g_pad;
    int2 s = int2(mirrored(p.x, g_src_size.x), mirrored(p.y, g_src_size.y));
    g_dst[id.xy] = g_src.Load(int3(s, 0));
}
"#;

/// The wider depth's format: what the warp reads of a depth is its first
/// channel.
const MARGIN_DEPTH_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R32_FLOAT;
/// Tables of two descriptors (the source's, the copy's) in a lane's ring: a
/// warp takes two, so a table is written again 128 warps on, long after the
/// list that read it ran.
const MARGIN_TABLES: u32 = 256;
/// Textures of earlier sizes a lane keeps for lists in flight.
const MARGIN_KEPT: usize = 9;

/// The margin's compute pass: a root signature of four constants and a
/// table (t0, u0), its pipeline and a ring of tables in its own heap.
struct MarginPass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: u32,
}

impl MarginPass {
    fn new(device: &ID3D12Device) -> Result<MarginPass, String> {
        let range = |kind, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1)];
        let params = [
            crate::host::root_param_constants(0, 4),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the description points at the live parameters and ranges;
        // the blob's bytes are used before it is dropped; plain heap creation.
        let (root, heap) = unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature ({e})"))?;
            let blob = blob.ok_or("its root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes).map_err(|e| format!("its root signature ({e})"))?;
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: MARGIN_TABLES * 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its heap ({e})"))?;
            (root, heap)
        };
        let code = crate::host::compile(MARGIN_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .map_err(|e| format!("its shader did not compile ({e})"))?;
        // SAFETY: the description points at the live code and root signature
        // through the call.
        let pso = unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
        .map_err(|e| format!("its pipeline ({e})"))?;
        // SAFETY: plain queries of a live heap and device.
        unsafe {
            Ok(MarginPass {
                cpu: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: heap.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                heap,
                root,
                pso,
                next: 0,
            })
        }
    }
}

/// What the warp reads and writes in place of the frame's own textures,
/// each at rest in [`REST`]: the wider picture and depth and the warp's
/// wider output.
#[derive(Clone)]
struct Margin {
    color: ID3D12Resource,
    depth: ID3D12Resource,
    out: ID3D12Resource,
    /// The wider picture's and depth's sizes.
    size: [u32; 2],
    depth_size: [u32; 2],
    /// The margin on x and y, in the picture's pixels and in the depth's.
    pad: [u32; 2],
    depth_pad: [u32; 2],
    /// The frame's part of the wider picture, on x and y.
    scale: [f64; 2],
    /// What they were made for: the frame's size and format, its depth's
    /// size, the margin.
    made_for: ([u32; 2], DXGI_FORMAT, [u32; 2], [u32; 2]),
}

/// The margin's textures for a frame of `size`, `format` and `depth_size`,
/// with `pad` pixels on each side left and right (`pad[0]`) and above and
/// below (`pad[1]`): of the sizes the warp reads.
fn margin_textures(size: [u32; 2], format: DXGI_FORMAT, depth_size: [u32; 2], pad: [u32; 2]) -> Option<Margin> {
    // The depth's margin is the same part of its picture.
    let depth_pad = [0, 1].map(|i| (f64::from(pad[i]) * f64::from(depth_size[i]) / f64::from(size[i])).round() as u32);
    let wide = [size[0] + 2 * pad[0], size[1] + 2 * pad[1]];
    let wide_depth = [depth_size[0] + 2 * depth_pad[0], depth_size[1] + 2 * depth_pad[1]];
    let texture = |size: [u32; 2], format| {
        crate::dlssfg::texture(
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            REST,
        )
    };
    Some(Margin {
        color: texture(wide, format)?,
        depth: texture(wide_depth, MARGIN_DEPTH_FORMAT)?,
        out: texture(wide, format)?,
        size: wide,
        depth_size: wide_depth,
        pad,
        depth_pad,
        scale: [0, 1].map(|i| f64::from(size[i]) / f64::from(wide[i])),
        made_for: (size, format, depth_size, pad),
    })
}

/// The camera `view` with its projection over a picture `scale` times as
/// wide: what was at the frame's edge is `scale` of the way to the wider
/// picture's.
fn padded_view(view: &View, scale: [f64; 2]) -> View {
    let mut wide = *view;
    for r in 0..4 {
        wide.to_clip[r][0] *= scale[0];
        wide.to_clip[r][1] *= scale[1];
    }
    for c in 0..4 {
        wide.from_clip[0][c] /= scale[0];
        wide.from_clip[1][c] /= scale[1];
    }
    wide
}

/// Records on `list` the wider copies of the frame's picture `color` (ours,
/// of `size` and `format`, in [`REST`]) and of its depth (`depth`'s first
/// `depth.1` pixels, in a shader's read outside the pixel stage), each
/// mirrored into its margin, and gives the lane's margin textures, left in
/// [`REST`]. None (the warp then reads the frame's own): no margin is set,
/// the picture's format cannot be written by a shader, or something of it
/// could not be made.
fn record_margin(
    lane: &mut Lane,
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    color: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    depth: (&ID3D12Resource, [u32; 2]),
) -> Option<Margin> {
    let pad = [EDGE_PAD.load(Relaxed), EDGE_PAD_Y.load(Relaxed)];
    if pad == [0, 0] || size.contains(&0) || depth.1.contains(&0) {
        return None;
    }
    let wide_format = crate::mvfg::write_format(format);
    if wide_format != crate::mvfg::read_format(format) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(format = format.0, "frame warp: no mirrored margin for pictures of this format (said once)");
        }
        return None;
    }
    if !lane.margin_tried {
        lane.margin_tried = true;
        match MarginPass::new(&host.device) {
            Ok(pass) => lane.margin_pass = Some(pass),
            Err(why) => tracing::warn!("frame warp: no mirrored margin: {why}; the warp reads the frame as it is"),
        }
    }
    lane.margin_pass.as_ref()?;
    let made_for = (size, wide_format, depth.1, pad);
    if lane.margin.as_ref().is_none_or(|m| m.made_for != made_for) {
        if let Some(old) = lane.margin.take() {
            lane.margin_kept.extend([old.color, old.depth, old.out]);
            while lane.margin_kept.len() > MARGIN_KEPT {
                lane.margin_kept.pop_front();
            }
        }
        let made = margin_textures(size, wide_format, depth.1, pad)?;
        tracing::info!(
            left_right = pad[0],
            above_below = pad[1],
            width = made.size[0],
            height = made.size[1],
            depth_width = made.depth_size[0],
            depth_height = made.depth_size[1],
            "frame warp: the warp reads a picture with a mirrored margin"
        );
        lane.margin = Some(made);
    }
    let m = lane.margin.clone()?;
    let pass = lane.margin_pass.as_mut()?;
    // SAFETY: a live resource.
    let depth_format = crate::mvfg::read_format(unsafe { depth.0.GetDesc() }.Format);
    let jobs = [
        (color, wide_format, &m.color, wide_format, size, m.pad, m.size),
        (depth.0, depth_format, &m.depth, MARGIN_DEPTH_FORMAT, depth.1, m.depth_pad, m.depth_size),
    ];
    // SAFETY: an open list of ours; live resources; tables of our own ring
    // that no list in flight reads; each copy left at rest.
    unsafe {
        list.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        for (src, src_format, dst, dst_format, src_size, margin, dst_size) in jobs {
            let table = pass.next % MARGIN_TABLES * 2;
            pass.next = pass.next.wrapping_add(1);
            let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((table + at) * pass.step) as usize };
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: src_format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: dst_format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
            };
            host.device.CreateShaderResourceView(src, Some(&srv), cpu(0));
            host.device.CreateUnorderedAccessView(dst, None::<&ID3D12Resource>, Some(&uav), cpu(1));
            let constants: [i32; 4] = [src_size[0] as i32, src_size[1] as i32, margin[0] as i32, margin[1] as i32];
            list.ResourceBarrier(&[transition(dst, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(table * pass.step) });
            list.Dispatch(dst_size[0].div_ceil(8), dst_size[1].div_ceil(8), 1);
            list.ResourceBarrier(&[transition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST)]);
        }
        list.ResourceBarrier(&[transition(&m.out, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
    }
    Some(m)
}

/// Records on `list` the copy of the middle of `m`'s output (in unordered
/// access, after the warp) into `out` (of `size`, in [`REST`]); both left in
/// [`REST`].
fn record_middle(list: &ID3D12GraphicsCommandList, m: &Margin, out: &ID3D12Resource, size: [u32; 2]) {
    let [x, y] = m.pad;
    let middle = D3D12_BOX { left: x, top: y, front: 0, right: x + size[0], bottom: y + size[1], back: 1 };
    // SAFETY: an open list of ours; our textures in the states named; the
    // copy's locations borrow them for the call alone.
    unsafe {
        list.ResourceBarrier(&[
            transition(&m.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(out, REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(out),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&m.out),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&middle));
        list.ResourceBarrier(&[
            transition(&m.out, D3D12_RESOURCE_STATE_COPY_SOURCE, REST),
            transition(out, D3D12_RESOURCE_STATE_COPY_DEST, REST),
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_view(pos: [f64; 3], yaw_right: f64, pitch_up: f64) -> View {
        let base = View {
            to_world: [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [pos[0], pos[1], pos[2], 1.0]],
            from_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-pos[0], -pos[2], pos[1], 1.0],
            ],
            to_clip: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.7777778, 0.0, 0.0], [0.0, 0.0, 0.0001, -1.0], [0.0, 0.0, 0.1, 0.0]],
            from_clip: [[1.0, 0.0, 0.0, 0.0], [0.0, 0.5625, 0.0, 0.0], [0.0, 0.0, 0.0, 10.0], [0.0, 0.0, -1.0, 0.001]],
            near: 0.1,
            far: 1000.0,
            fov: 1.0,
            aspect: 16.0 / 9.0,
        };
        if yaw_right == 0.0 && pitch_up == 0.0 { base } else { orbit_view(&base, yaw_right, pitch_up, 0.0) }
    }

    /// A row vector times a matrix, as the views' matrices are applied.
    fn times(v: [f64; 4], m: &crate::dlssfg::M4) -> [f64; 4] {
        std::array::from_fn(|c| (0..4).map(|r| v[r] * m[r][c]).sum())
    }

    #[test]
    fn the_overscan_caps_the_yaw_where_the_shown_edge_meets_the_rendered_one() {
        // 1920 of 2208 shown, the shown view 79.3 degrees wide (the title's
        // 50 vertical at 16:9).
        let shown = (25.0f64.to_radians().tan()) * 16.0 / 9.0;
        let part = 1920.0 / 2208.0;
        let mut view = test_view([0.0; 3], 0.0, 0.0);
        view.to_clip[0][0] = part / shown;
        let cap = margin_yaw(&view, Some(part)).unwrap();
        let expected = (shown / part).atan() - shown.atan();
        assert!((cap - expected).abs() < 1e-12);
        assert!((cap.to_degrees() - 3.97).abs() < 0.02, "{}", cap.to_degrees());
        // The shown edge turned by the cap lands on the rendered edge.
        assert!(((shown.atan() + cap).tan() - shown / part).abs() < 1e-9);
        assert_eq!(margin_yaw(&view, None), None);
        assert_eq!(margin_yaw(&view, Some(1.0)), None);
    }

    #[test]
    fn the_overscan_margin_above_and_below_covers_the_corners_of_a_capped_turn() {
        let part = 1920.0 / 2208.0;
        // The rows a corner of the shown frame is taken from, past the
        // picture's top or bottom, for a turn of `a` toward its side: the
        // corner (t, 1) of the frame turned about the lens lies at depth
        // cos a - t sin a, so its row is 1 / that from the middle.
        let wedge = |shown: f64| {
            let mut view = test_view([0.0; 3], 0.0, 0.0);
            view.to_clip[0][0] = part / shown;
            let a = margin_yaw(&view, Some(part)).unwrap();
            540.0 * (1.0 / (a.cos() - shown * a.sin()) - 1.0)
        };
        // The 50 degree vertical of the test above: about 34 rows.
        let w50 = wedge(25.0f64.to_radians().tan() * 16.0 / 9.0);
        assert!((w50 - 34.0).abs() < 1.0, "{w50}");
        assert!((wedge(1.0) - 42.0).abs() < 1.0, "{}", wedge(1.0));
        for shown in [0.5, 0.8, 1.0, 1.2, 1.5] {
            assert!(wedge(shown) < f64::from(OVERSCAN_EDGE_PAD_Y), "{shown}: {}", wedge(shown));
        }
        assert_eq!(OVERSCAN_EDGE_PAD_Y % 8, 0);
    }

    #[test]
    fn the_wider_view_puts_the_frame_edge_inside_the_margin_and_still_inverts() {
        // A 2560x1440 frame with 96 pixels a side.
        let scale = [2560.0 / 2752.0, 1440.0 / 1632.0];
        let view = test_view([0.0; 3], 0.3, -0.1);
        let wide = padded_view(&view, scale);
        // A point in camera space at the frame's top right corner.
        let corner = times([1.0, 1.0, 0.5, 1.0], &view.from_clip);
        let corner = corner.map(|x| x / corner[3]);
        let in_frame = times(corner, &view.to_clip);
        let in_wide = times(corner, &wide.to_clip);
        assert!((in_frame[0] / in_frame[3] - 1.0).abs() < 1e-6);
        assert!((in_frame[1] / in_frame[3] - 1.0).abs() < 1e-6);
        // In the wider picture it is the margin's width in from its edge:
        // 96 pixels of 2752 across 2 units of x, of 1632 for y.
        assert!((in_wide[0] / in_wide[3] - (1.0 - 2.0 * 96.0 / 2752.0)).abs() < 1e-6);
        assert!((in_wide[1] / in_wide[3] - (1.0 - 2.0 * 96.0 / 1632.0)).abs() < 1e-6);
        assert!((in_wide[2] - in_frame[2]).abs() < 1e-12 && (in_wide[3] - in_frame[3]).abs() < 1e-12);
        // The wider projection's inverse is still its inverse.
        let back = times(in_wide, &wide.from_clip);
        for i in 0..4 {
            assert!((back[i] / back[3] - corner[i]).abs() < 1e-6, "{i}: {back:?} {corner:?}");
        }
    }

    #[test]
    fn mode_parser_handles_reflex2_aliases_and_defaults_off() {
        assert_eq!(Mode::parse("off"), Some(Mode::Off));
        assert_eq!(Mode::parse("0"), Some(Mode::Off));
        assert_eq!(Mode::parse("default"), Some(Mode::Off));
        assert_eq!(Mode::parse("on"), Some(Mode::On));
        assert_eq!(Mode::parse(" ON "), Some(Mode::On));
        assert_eq!(Mode::parse("1"), Some(Mode::On));
        assert_eq!(Mode::parse("reflex2"), Some(Mode::On));
        assert_eq!(Mode::parse("bogus"), None);
        assert_eq!(FgMode::parse("all"), Some(FgMode::All));
        assert_eq!(FgMode::parse("real"), Some(FgMode::Real));
        // vodka's `LARP_FRAME_WARP_WITH_FG=1`.
        assert_eq!(FgMode::parse("1"), Some(FgMode::Real));
        assert_eq!(FgMode::parse("off"), Some(FgMode::Off));
        assert_eq!(FgMode::parse("default"), Some(FgMode::Off));
        assert_eq!(FgMode::parse("most"), None);
        for m in [FgMode::Off, FgMode::Real, FgMode::All] {
            assert_eq!(FgMode::from_u8(m as u8), m);
        }
    }

    #[test]
    fn the_variable_wins_over_the_settings_file_and_a_bad_value_falls_back() {
        let p = |env, ini| pick("LARP_FRAME_WARP", env, "frame_warp", ini, Mode::parse, Mode::Off);
        // Nothing written: off, from the default.
        assert_eq!(p(None, None).0, Mode::Off);
        assert_eq!(p(None, None).1, "default");
        // The file alone.
        assert_eq!(p(None, Some("on")).0, Mode::On);
        assert_eq!(p(None, Some("on")).1, "settings.ini frame_warp");
        assert_eq!(p(None, Some("default")).0, Mode::Off);
        // The variable wins either way.
        assert_eq!(p(Some("off"), Some("on")).0, Mode::Off);
        assert_eq!(p(Some("on"), Some("off")).0, Mode::On);
        assert_eq!(p(Some("on"), None).1, "LARP_FRAME_WARP");
        // A blank variable is not set.
        let (m, from, warnings) = p(Some("  "), Some("on"));
        assert_eq!((m, from.as_str(), warnings.len()), (Mode::On, "settings.ini frame_warp", 0));
        // A bad variable: a warning, and the file's value.
        let (m, _, warnings) = p(Some("maybe"), Some("on"));
        assert_eq!((m, warnings.len()), (Mode::On, 1));
        assert!(warnings[0].contains("LARP_FRAME_WARP=\"maybe\""), "{warnings:?}");
        // A bad file value: a warning, and the default.
        let (m, from, warnings) = p(None, Some("sometimes"));
        assert_eq!((m, from.as_str(), warnings.len()), (Mode::Off, "default", 1));
        // Both bad: two warnings.
        assert_eq!(p(Some("x"), Some("y")).2.len(), 2);
        let f = pick("LARP_FRAME_WARP_FG", Some("all"), "frame_warp_fg", Some("real"), FgMode::parse, FgMode::Off);
        assert_eq!(f.0, FgMode::All);
    }

    #[test]
    fn the_runtime_is_looked_for_in_the_documented_order() {
        let exe = Path::new(r"C:\larp");
        let all = dll_candidates(
            Some(Path::new(r"D:\dl\latewarp")),
            Some(Path::new(r"D:\dlss")),
            Some(Path::new(r"D:\sl")),
            Some(exe),
        );
        let want: Vec<PathBuf> = [
            r"D:\dl\latewarp\nvngx_latewarp.dll",
            r"D:\dlss\nvngx_latewarp.dll",
            r"D:\sl\nvngx_latewarp.dll",
            r"C:\larp\nvngx_latewarp.dll",
            r"C:\larp\dlss\nvngx_latewarp.dll",
            r"C:\larp\streamline\nvngx_latewarp.dll",
        ]
        .into_iter()
        .map(PathBuf::from)
        .collect();
        assert_eq!(all, want);
        // `LARP_LATEWARP_PATH` may name the file itself.
        let file = dll_candidates(Some(Path::new(r"E:\x\nvngx_latewarp.DLL")), None, None, None);
        assert_eq!(file, vec![PathBuf::from(r"E:\x\nvngx_latewarp.DLL")]);
        // Unset variables are skipped.
        assert_eq!(dll_candidates(None, None, None, Some(exe)), want[3..].to_vec());
        assert!(dll_candidates(None, None, None, None).is_empty());
    }

    #[test]
    fn axis_calibrator_learns_scale_and_gates_trust() {
        let mut cal = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        assert!(!cal.is_trusted());
        let true_scale = 0.0018_f64;
        for _ in 0..20 {
            cal.measure(20.0, 20.0 * true_scale);
        }
        assert!(cal.is_trusted());
        assert!((cal.per_unit() - true_scale).abs() < 1e-6);

        // Sudden unpredicted camera jump (cutscene / smoothing mismatch) cuts trust.
        for _ in 0..5 {
            cal.measure(20.0, 20.0 * true_scale * 2.5);
        }
        assert!(!cal.is_trusted());
    }

    #[test]
    fn target_view_rotation_matches_observed_delta() {
        let v0 = test_view([10.0, 20.0, 1.8], 0.0, 0.0);
        let v1 = orbit_view(&v0, 0.03, 0.015, 0.0);
        let (dyaw, dpitch, pos_jump) = observed_camera_delta(&v0, &v1);
        assert!((dyaw - 0.03).abs() < 1e-5, "dyaw={dyaw}");
        assert!((dpitch - 0.015).abs() < 1e-5, "dpitch={dpitch}");
        assert!(pos_jump < 1e-9);
    }

    #[test]
    fn a_turn_to_the_right_moves_the_forward_axis_toward_the_old_right_axis() {
        // By hand: the test camera looks down world +Y (its back axis is
        // -Y) with its right axis +X. A yaw of +90 degrees to the right
        // looks down +X.
        let v0 = test_view([0.0; 3], 0.0, 0.0);
        let v1 = orbit_view(&v0, std::f64::consts::FRAC_PI_2, 0.0, 0.0);
        let forward = axis(&v1, 2).map(|x| -x);
        assert!((forward[0] - 1.0).abs() < 1e-9 && forward[1].abs() < 1e-9 && forward[2].abs() < 1e-9, "{forward:?}");
        // A pitch up of 0.1 raises the forward axis' elevation by 0.1.
        let v2 = orbit_view(&v0, 0.0, 0.1, 0.0);
        let f2 = axis(&v2, 2).map(|x| -x);
        assert!((f2[2] - 0.1f64.sin()).abs() < 1e-9, "{f2:?}");
    }

    #[test]
    fn diagonal_turn_respects_radial_limit() {
        let limit = 1.9_f64.to_radians();
        let [x, y] = radial_clamp([0.2, -0.1], limit);
        assert!(x.hypot(y) < limit && x.hypot(y) > 0.95 * limit);
        assert!((x + 2.0 * y).abs() < 1e-10);
        assert_eq!(radial_clamp([f64::NAN, 0.0], limit), [0.0; 2]);
    }

    #[test]
    fn orbit_preserves_pivot_and_rejects_unrelated_translation() {
        let mut v = test_view([15.0, 10.0, 2.0], 0.0, 0.0);
        let mut orbit = Orbit::default();
        for _ in 0..12 {
            let next = orbit_view(&v, 0.01, 0.003, 3.0);
            for i in 0..3 {
                let pivot = |v: &View| v.to_world[3][i] - 3.0 * v.to_world[2][i];
                assert!((pivot(&v) - pivot(&next)).abs() < 1e-9);
                assert!((dot3(axis(&next, 3), axis(&next, i)) + next.from_world[3][i]).abs() < 1e-9);
            }
            orbit.observe(&v, &next, true);
            v = next;
        }
        assert!((orbit.effective() - 3.0).abs() < 1e-8);
        let mut bad = orbit_view(&v, 0.01, 0.0, 0.0);
        bad.to_world[3][2] += 0.5;
        for _ in 0..3 {
            orbit.observe(&v, &bad, true);
        }
        assert_eq!(orbit.effective(), 0.0);
        let far = orbit_view(&v, 0.2, 0.1, 5.5);
        assert!(observed_camera_delta(&v, &far).2 <= 0.050001);
    }

    #[test]
    fn steep_pitch_and_yaw_wrap_use_world_z() {
        let v = test_view([0.0; 3], 3.13, -1.16);
        let next = orbit_view(&v, 0.04, -0.01, 0.0);
        let (yaw, pitch, _) = observed_camera_delta(&v, &next);
        assert!((yaw - 0.04).abs() < 1e-8 && (pitch + 0.01).abs() < 1e-8);
    }

    #[test]
    fn delayed_input_never_rewinds_past_the_consumed_packet() {
        let mut t = PoseTracker::new();
        t.push_mouse(10, 3, 5);
        t.consume_mouse(11);
        let base = t.consumed;
        t.push_mouse(12, 10, 20);
        t.push_mouse(13, 20, 30);
        assert_eq!(t.live_mouse_at(5, base), (3, 5));
        assert_eq!(t.live_mouse_at(12, base), (10, 20));
        assert_eq!(t.live_mouse_at(14, base), (20, 30));
        assert_eq!((t.consumed.mouse_x, t.consumed.mouse_y), (3, 5));
    }

    #[test]
    fn the_watermark_is_what_was_consumed_and_counts_after_it_are_the_residual() {
        // Counts recorded: 10 then 15 more; the camera took the first 10.
        let mut t = PoseTracker::new();
        t.push_mouse(100, 10, 0);
        t.consume_mouse(101);
        t.push_mouse(102, 25, -4);
        assert_eq!((t.consumed.mouse_x, t.consumed.mouse_y), (10, 0));
        assert_eq!(t.live_mouse, (25, -4));
        // The newest sample an aim at 105 reads is the packet at 102.
        assert_eq!(t.sampled_at(105, 0), 102);
        // With 4 ns of input delay it is the packet at 100.
        assert_eq!(t.sampled_at(105, 4), 100);
        // A pad poll after them is newer.
        t.record_stick_at(104, 0.0, 0.0);
        assert_eq!(t.sampled_at(105, 0), 104);
    }

    #[test]
    fn newer_view_consumes_its_input_once_and_cuts_clear_prediction() {
        let mut tracker = PoseTracker::new();
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput {
            first: true,
            frame_ns: 10_000_000,
            mouse_ts: 9_000_000,
            scale: [0.001, -0.001],
            ..Default::default()
        };
        tracker.predict(&v, c, c.frame_ns, 0, false);
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_ts: 29_000_000, mouse_x: 10, ..c };
        let c3 = ConsumedInput { frame_ns: 50_000_000, mouse_ts: 49_000_000, mouse_x: 20, ..c };
        tracker.latest = Some((orbit_view(&v, 0.02, 0.0, 0.0), c3));
        tracker.push_mouse(48_000_000, 20, 0);
        let pred = tracker.predict(&orbit_view(&v, 0.01, 0.0, 0.0), c2, 51_000_000, 0, false);
        assert!(pred.newer && (pred.raw[0] - 0.01).abs() < 1e-8);
        assert!(pred.turn[0] > 0.0 && pred.radius == 0.0);
        assert_eq!(tracker.predict(&v, c3, 52_000_000, 0, true).turn, [0.0; 2]);
    }

    /// A stick calibrator trusted at `per_unit` radians per stick-second.
    fn trusted_stick(per_unit: f64) -> AxisCalibrator {
        let mut a = AxisCalibrator::new(0.004, 1.0, 0.25);
        for _ in 0..20 {
            a.measure(0.02, 0.02 * per_unit);
        }
        assert!(a.is_trusted() && (a.weighted_scale() - per_unit).abs() < 1e-12);
        a
    }

    #[test]
    fn a_scripted_right_stick_step_changes_the_aim() {
        // The input script's `stick r 1 0` reaches here as the right stick
        // of the pad state the title reads (`larp_hle`'s `gameinput` test
        // `a_scripted_right_stick_is_the_look_input_frame_warp_reads`).
        let run = |stick_x: f32| {
            let mut t = PoseTracker::new();
            t.stick_yaw = trusted_stick(2.0);
            let v = test_view([0.0; 3], 0.0, 0.0);
            let ms = 1_000_000u64;
            // Frame 0's camera, its input taken with the stick at rest.
            t.record_stick_at(100 * ms, 0.0, 0.0);
            let c0 = ConsumedInput { first: true, frame_ns: 100 * ms, ..t.consumed };
            t.predict(&v, c0, 100 * ms, 0, false);
            // Frame 1's camera 20 ms later, still from a stick at rest.
            let c1 = ConsumedInput { frame_ns: 120 * ms, ..c0 };
            // Then the script's step: polls 8 ms apart.
            t.record_stick_at(128 * ms, stick_x, 0.0);
            t.record_stick_at(136 * ms, stick_x, 0.0);
            t.predict(&v, c1, 136 * ms, 0, false).turn
        };
        assert_eq!(run(0.0), [0.0; 2], "no step, no turn");
        // By hand: the stick held at 1 (shaped to 1) for the 8 ms between
        // the two polls is 0.008 stick-seconds, 0.016 radians at 2 radians
        // a stick-second; under the knee of the limit (1.9 degrees times
        // the budget 0.7 + (0.0167 / 0.020 - 0.7) * 0.2 = 0.727, 0.02411
        // radians; knee 0.01808), so taken whole, and moved toward by the
        // first person response over the 20 ms frame: 1 - exp(-0.020 / 0.006).
        let want = 0.016 * (1.0 - (-0.020f64 / 0.006).exp());
        let [yaw, pitch] = run(1.0);
        assert!((yaw - want).abs() < 1e-9, "yaw {yaw}, want {want}");
        assert_eq!(pitch, 0.0);
    }

    #[test]
    fn the_interpolated_camera_runs_from_one_frame_to_the_next() {
        let a = test_view([1.0, 2.0, 3.0], 0.3, -0.2);
        let b = orbit_view(&a, 0.04, 0.02, 0.0);
        let mut b = b;
        b.to_world[3] = [5.0, 2.0, 1.0, 1.0];
        b = with_axes(&b, axis(&b, 0), axis(&b, 1), axis(&b, 2), [5.0, 2.0, 1.0]);
        for (t, want) in [(0.0, &a), (1.0, &b)] {
            let v = interp_view(&a, &b, t);
            for r in 0..4 {
                for k in 0..4 {
                    assert!((v.to_world[r][k] - want.to_world[r][k]).abs() < 1e-12, "t {t} row {r}");
                    assert!((v.from_world[r][k] - want.from_world[r][k]).abs() < 1e-12, "t {t} row {r}");
                }
            }
        }
        // A pure yaw of 0.04 about world Z, a third of the way: 0.04 / 3;
        // the position a third of the way from (1, 2, 3) to (5, 2, 1).
        let c = orbit_view(&a, 0.04, 0.0, 0.0);
        let third = interp_view(&a, &c, 1.0 / 3.0);
        let (yaw, pitch, _) = observed_camera_delta(&a, &third);
        assert!((yaw - 0.04 / 3.0).abs() < 1e-12 && pitch.abs() < 1e-12, "{yaw} {pitch}");
        let moved = interp_view(&a, &b, 0.25);
        assert_eq!(axis(&moved, 3), [2.0, 2.0, 2.5]);
    }

    #[test]
    fn a_generated_picture_takes_the_input_between_its_two_frames() {
        let a = ConsumedInput { mouse_x: 10, mouse_y: -6, stick_x: 0, stick_y: 3_000_000, ..Default::default() };
        let b = ConsumedInput { mouse_x: 40, mouse_y: 0, stick_x: 600_000, stick_y: 0, ..Default::default() };
        // A third of the way: 10 + 30 / 3 = 20, -6 + 6 / 3 = -4; sticks
        // 0.6 / 3 = 0.2 and 3 - 3 / 3 = 2 stick-seconds.
        let m = Mark::between(a, b, 1.0 / 3.0);
        assert!((m.mouse[0] - 20.0).abs() < 1e-12 && (m.mouse[1] + 4.0).abs() < 1e-12, "{m:?}");
        assert!((m.stick[0] - 0.2).abs() < 1e-12 && (m.stick[1] - 2.0).abs() < 1e-12, "{m:?}");
        assert_eq!(Mark::between(a, b, 1.0), Mark::of(b));
        // Shown with no input after frame b, picture 0 of 2 (t = 1/3) is
        // turned by what came between its mark and b's: 20 counts at a
        // trusted 0.0005 radians a count, 0.01 radians, under the knee of
        // the first person limit (1.9 degrees times the starting budget 0.7:
        // 0.02321 radians, knee 0.01741); the title's picture not at all.
        let mut t = PoseTracker::new();
        for _ in 0..20 {
            t.mouse_yaw.measure(20.0, 20.0 * 0.0005);
        }
        let ms = 1_000_000u64;
        t.push_mouse(5 * ms, 40, 0);
        t.consume_mouse(6 * ms);
        let c = ConsumedInput { first: true, frame_ns: 7 * ms, ..t.consumed };
        let v = test_view([0.0; 3], 0.0, 0.0);
        let (_, deg, look, _, asked) = t.aim_at(&v, Mark::between(a, c, 1.0 / 3.0), c, 20 * ms, 0);
        // Under the budget: asked for as much as applied.
        assert!((asked - deg).abs() < 1e-9, "{asked} {deg}");
        assert!((deg - 0.01f64.to_degrees()).abs() < 1e-9, "{deg}");
        assert!(look.mouse && !look.pad);
        let (_, deg, look, _, _) = t.aim_at(&v, Mark::of(c), c, 20 * ms, 0);
        assert_eq!((deg, look), (0.0, Look::default()));
    }

    #[test]
    fn a_scripted_right_stick_step_turns_the_picture_at_its_show() {
        // The pacer's aim (`frame_warp_fg` real or all): the frame's camera
        // took its input with the stick at rest; the script's step comes
        // after, before the show.
        let ms = 1_000_000u64;
        let run = |stick_x: f32| {
            let mut t = PoseTracker::new();
            t.stick_yaw = trusted_stick(2.0);
            t.record_stick_at(100 * ms, 0.0, 0.0);
            let c = ConsumedInput { first: true, frame_ns: 100 * ms, ..t.consumed };
            t.record_stick_at(108 * ms, stick_x, 0.0);
            t.record_stick_at(116 * ms, stick_x, 0.0);
            let v = test_view([0.0; 3], 0.0, 0.0);
            let (target, deg, look, age, _) = t.aim_at(&v, Mark::of(c), c, 116 * ms, 0);
            (observed_camera_delta(&v, &target).0, deg, look, age)
        };
        let (yaw, _, look, age) = run(0.0);
        assert_eq!((yaw, look), (0.0, Look::default()));
        assert_eq!(age, Some(0.0));
        // By hand: 8 ms at 1 (shaped to 1) is 0.008 stick-seconds, at 2
        // radians a stick-second 0.016 radians to the right, under the knee
        // (0.01741): taken whole, no smoothing at a show.
        let (yaw, deg, look, _) = run(1.0);
        assert!((yaw - 0.016).abs() < 1e-9, "{yaw}");
        assert!((deg - 0.016f64.to_degrees()).abs() < 1e-9);
        assert!(look.pad && !look.mouse);
    }

    #[test]
    fn the_turn_age_shown_is_the_aims_for_the_part_the_warp_made_up() {
        // By hand: a 90 ms old camera, an aim 1 ms old. All of a 4 degree
        // turn applied: 1 ms; half of it (2 of 4): 90 - 89 / 2 = 45.5 ms;
        // none: 90 ms; nothing asked: the aim's 1 ms.
        assert!((shown_age_ms(90.0, 1.0, 4.0, 4.0) - 1.0).abs() < 1e-9);
        assert!((shown_age_ms(90.0, 1.0, 2.0, 4.0) - 45.5).abs() < 1e-9);
        assert!((shown_age_ms(90.0, 1.0, 0.0, 4.0) - 90.0).abs() < 1e-9);
        assert!((shown_age_ms(90.0, 1.0, 0.0, 0.0) - 1.0).abs() < 1e-9);
        // An aim older than the camera never makes the turn older.
        assert!((shown_age_ms(10.0, 30.0, 1.0, 1.0) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn without_the_orbit_an_aim_turns_about_the_lens() {
        assert_eq!(radius_if(true, 3.0), 3.0);
        assert_eq!(radius_if(false, 3.0), 0.0);
        // About the lens the camera does not move: a pure rotation.
        let v = test_view([1.0, 2.0, 3.0], 0.0, 0.0);
        let turned = orbit_view(&v, 0.05, 0.0, radius_if(false, 3.0));
        assert_eq!(turned.to_world[3][..3], v.to_world[3][..3]);
    }

    #[test]
    fn confidence_and_zoom_recalibrate_without_an_on_off_threshold() {
        let mut a = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        a.observe_mouse(10.0, 0.01, 0.001, 0.0);
        assert!(a.weighted_scale() > 0.0 && a.weighted_scale() < 0.001);
        a.observe_mouse(10.0, -0.005, -0.0005, 0.001);
        assert!(a.weighted_scale() < 0.0 && a.weighted_scale() > -0.0005);
    }

    #[test]
    fn soft_clamp_stays_below_gather_threshold() {
        let lim = 1.9_f64.to_radians();
        assert!((soft_clamp(0.01, lim) - 0.01).abs() < 1e-9);
        assert!(soft_clamp(0.5, lim) < lim);
        assert!(soft_clamp(-0.5, lim) > -lim);
    }

    #[test]
    fn the_third_person_budget_at_twenty_frames_a_second() {
        // By hand: at 20 fps a frame is 50 ms, so the time gain is
        // 0.0167 / 0.050 = 0.334, held at its floor 0.45; the budget settles
        // there. Third person (0.68) at a field of view of 0.95 radians or
        // wider (zoom 1): 1.9 * 0.68 * 0.45 = 0.5814 degrees.
        let mut t = PoseTracker::new();
        t.budget = 0.45;
        let mut v = test_view([0.0; 3], 0.0, 0.0);
        v.fov = 1.0;
        let c = ConsumedInput::default();
        assert!((t.limit(&v, c).to_degrees() - 1.9 * 0.68 * 0.45).abs() < 1e-5);
        // First person: 1.9 * 0.45 = 0.855.
        let first = ConsumedInput { first: true, ..c };
        assert!((t.limit(&v, first).to_degrees() - 0.855).abs() < 1e-5);
    }

    #[test]
    fn mean_and_95th_percentile_by_nearest_rank() {
        // 1..=20: mean 10.5; rank round(19 * 0.95) = round(18.05) = 18, the
        // 19th smallest: 19.
        let mut v: Vec<f32> = (1..=20).rev().map(|i| i as f32).collect();
        assert_eq!(mean_p95(&mut v), Some((10.5, 19.0)));
        assert_eq!(mean_p95(&mut [4.0]), Some((4.0, 4.0)));
        assert_eq!(mean_p95(&mut []), None);
    }

    #[test]
    fn the_ten_second_line_names_the_aim_source_and_the_look_counts() {
        let mut c = Counts::default();
        c.look(Look { mouse: true, pad: false });
        c.look(Look { mouse: false, pad: true });
        c.look(Look { mouse: true, pad: true });
        c.look(Look::default());
        c.warped = 3;
        c.unwarped(Unwarped::Interface, 2);
        c.unwarped(Unwarped::Interface, 1);
        let line = kind_line("title pictures", &mut c, 10.0, "mouse trusted");
        assert!(line.contains("input script merged in"), "{line}");
        // Three aims had look input: one mouse, one pad, one both.
        assert!(line.contains("3 with look input (mouse 2, pad 2), 1 without"), "{line}");
        assert!(line.contains("interface drawn into the picture (no plane over it) 3"), "{line}");
    }

    /// NGX feature 15 made and evaluated once on this machine's card, without
    /// the game: `LARP_LATEWARP_PATH` names the runtime, and
    /// `cargo test --release -p larp-gpu --lib framewarp::tests::ngx_feature_15_is_made -- --ignored --exact --nocapture`.
    /// Flips the module's mode on: run it alone.
    #[test]
    #[ignore = "needs an NVIDIA card, the driver's NGX and nvngx_latewarp.dll (LARP_LATEWARP_PATH)"]
    fn ngx_feature_15_is_made() {
        MODE.store(true, Release);
        let dll = latewarp_dll_path().expect("LARP_LATEWARP_PATH names the runtime");
        println!("runtime: {}", dll.display());
        let host = crate::host::host().expect("a D3D12 device");
        println!("NGX: {:?}", crate::dlss::prepare());
        println!("NGX search folder added: {:?}", latewarp_search_dir());
        let mut ngx = NgxLatewarp::new().expect("an NGX parameter map");
        let size = [1920, 1080];
        let depth_size = [1280, 720];
        let format = DXGI_FORMAT_R10G10B10A2_UNORM;
        let color = ensure(&mut None, size, format, false).expect("a picture");
        let out = ensure(&mut None, size, format, true).expect("an output");
        let depth = ensure(&mut None, depth_size, DXGI_FORMAT_R32_FLOAT, false).expect("a depth");
        let view = test_view([1.0, 2.0, 3.0], 0.2, 0.0);
        let target = orbit_view(&view, 0.01, 0.0, 0.0);
        // SAFETY: plain object creation and a list of ours, run and waited for.
        unsafe {
            let allocator: ID3D12CommandAllocator =
                host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .expect("a list");
            list.ResourceBarrier(&[transition(&out, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            let result = ngx.evaluate(&list, &color, &depth, &out, size, depth_size, true, &target, &view);
            list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST)]);
            println!(
                "feature 15: creation {}, evaluation {}, outcome {result:?}",
                ngx.created.map_or("not tried".to_owned(), crate::dlss::result_text),
                ngx.evaluated.map_or("not tried".to_owned(), crate::dlss::result_text),
            );
            list.Close().expect("closed");
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
            host.run_own(&list, &fence, 1, None).expect("run");
            let until = Instant::now() + Duration::from_secs(5);
            while fence.GetCompletedValue() < 1 && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            println!("list ran: {}", fence.GetCompletedValue() >= 1);
            assert!(result.is_ok(), "feature 15 was not made and evaluated");
        }
    }
}
