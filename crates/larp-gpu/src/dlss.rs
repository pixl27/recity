//! NVIDIA DLSS or AMD FSR in place of the title's FidelityFX upscaler
//! (on by default; `LARP_UPSCALER=off` leaves the title as it is).
//!
//! The title calls FidelityFX through four imports of
//! `amd_fidelityfx_loader_xbox.dll`; `apps/larp` puts [`create_context`],
//! [`destroy_context`], [`query`] and [`dispatch`] in their slots, so the
//! console's FidelityFX code never runs. The descriptions are FidelityFX's
//! public API (`ffx_api.h`, `ffx_upscale.h`): a context is an object of
//! ours, made for DLSS or for FSR ([`crate::fsr`]) as the upscaler taken
//! when the title makes it. On a DLSS context the jitter queries are
//! answered as FSR answers them, and a dispatch is a DLSS evaluation
//! recorded into the title's host list where the dispatch stands; on an
//! FSR context both are AMD's runtime's. The title picks the FidelityFX path
//! only on a Series S; `apps/larp` detours its pick, after [`prepare`]
//! or [`crate::fsr::prepare`] said one of the two is ready.
//!
//! DittoSR ([`DITTO`]) is a third answer, on the FSR path with its own
//! FidelityFX runtime ([`crate::ffx::Library::Ditto`]).
//!
//! Which upscaler answers (the title's own, DLSS or FSR), and at what part
//! of the output size the title renders for DLSS or FSR, is asked for at any
//! time ([`ask_upscaler`], [`ask_scale`]: the layer's settings) and taken up
//! where the title takes up its own
//! settings: at its start and at its frame reset, which makes the
//! render-size targets, the upscaler and its context again from sizes it
//! asks for anew: every reset
//! destroys the title's FidelityFX context and makes it again (its callback
//! 18, "FidelityFX upscaler (FSR)"), so a change between DLSS and FSR is
//! a context of the other kind. The reset's
//! callback that sets those sizes is detoured ([`resetting`]) and what is
//! asked is taken there, so every size the reset reads is the new one and
//! none read before it is; outside a reset the title is answered as it was
//! at the last. A change asks the title for the reset by the request its
//! own settings raise, on the title's render thread as it begins a frame
//! ([`render_frame_begins`]). The thread matters: the render thread tests
//! the request twice at a frame's end, before and after it lets the update
//! thread go on. A reset found at the first test runs while the update
//! thread waits; one found only at the second runs while the update thread
//! builds the next frame, which is then recorded with pointers the reset
//! freed (the cascade shadows' shader instance, for one). Raised on the
//! render thread at its frame's begin, the request is there at the first test.
//!
//! NGX is called by function pointer from the driver's core library
//! (`_nvngx.dll`), not linked: nothing of NVIDIA's is part of this program.
//! Its parameter maps are a C++ interface, called through its table of
//! virtual functions, whose layout is checked at start ([`Layout`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, ID3D12Resource};
use windows::core::Interface;

use crate::object::This;

/// The title's upscaler is answered by DLSS or FSR where the host has one
/// (checked when the title loads; with neither, the title keeps its own).
/// `LARP_UPSCALER=off` (or `0`, its number) leaves the title's own, unhooked.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted_for(std::env::var("LARP_UPSCALER").ok().as_deref()))
}

/// [`wanted`] for the variable's value: every value but `off` or `0`, the
/// settings' off by its text or its number (`larp_hle::settings`).
fn wanted_for(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        let v = v.trim();
        !(v.eq_ignore_ascii_case("off") || v == "0")
    })
}

#[cfg(test)]
mod wanted_tests {
    use super::wanted_for;

    #[test]
    fn upscaler_off_by_text_or_number_is_unhooked() {
        assert!(wanted_for(None));
        for off in ["off", " OFF ", "0", " 0 "] {
            assert!(!wanted_for(Some(off)), "{off:?}");
        }
        for on in ["dlss", "fsr", "dittosr", "1", "2", "3", ""] {
            assert!(wanted_for(Some(on)), "{on:?}");
        }
    }
}

/// The upscalers: the title's own (TAA2), DLSS, FSR.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const DITTO: u32 = 3;
/// Asked for: the default ([`ask_upscaler`]).
const DEFAULT: u32 = u32::MAX;

/// What is asked for: the upscaler, and the render size as a part of the
/// output size (an `f32`'s bits).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;

/// Why DLSS and FSR, by their number less one, cannot answer in this run.
static MISSING: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// Why neither DLSS nor FSR answers in this run, where neither can.
static NOT_USED: OnceLock<String> = OnceLock::new();

/// Both sides of the title's render size are multiples of this: it makes
/// targets of a half, a quarter and a sixteenth of the size rounding down
/// and counts the 16-pixel tiles they hold rounding up.
const GRID: i32 = 16;

/// Whether `upscaler` can answer in this run.
fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => NGX.get().is_some(),
        FSR => crate::fsr::ready(crate::ffx::Library::Amd),
        DITTO => crate::fsr::ready(crate::ffx::Library::Ditto),
        _ => true,
    }
}

fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        FSR => "FSR",
        DITTO => "DittoSR",
        _ => "the title's own",
    }
}

/// The upscaler of what is asked or taken.
fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

/// The upscaler asked for, as it can answer: the default is DLSS where it
/// is ready, else FSR where it is, else the title's own; one asked that is
/// not ready leaves the title's own ([`status`] says why).
fn asked_upscaler() -> u32 {
    match ASKED_UPSCALER.load(Relaxed) {
        DEFAULT => [DLSS, FSR].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        u if ready(u) => u,
        _ => OWN,
    }
}

fn asked_for() -> u64 {
    u64::from(ASKED_SCALE.load(Relaxed)) | u64::from(asked_upscaler()) << UPSCALER_SHIFT
}

/// Asks for an upscaler: [`OWN`], [`DLSS`] or [`FSR`]; `None` (or any other
/// number) for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | DITTO)).unwrap_or(DEFAULT);
    ASKED_UPSCALER.store(which, Relaxed);
}

/// Whether the next frame reset hands the title's upscaling to DLSS, FSR or
/// DittoSR, which need the title's jitter: what is asked now, as it can
/// answer, not what the last reset took (`larp_hle::settings` keeps the
/// title's TAA on for them).
pub fn external_requested() -> bool {
    wanted() && NOT_USED.get().is_none() && asked_upscaler() != OWN
}

/// `upscaler` ([`DLSS`] or [`FSR`]) cannot answer in this run: why, for
/// [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Why `upscaler` cannot answer in this run, where [`missing`] was told.
pub(crate) fn why_missing(upscaler: u32) -> Option<&'static str> {
    MISSING.get(upscaler.checked_sub(1)? as usize)?.get().map(String::as_str)
}

/// Asks for a render size of `scale` of the output size (to the title's
/// grid: [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    ASKED_SCALE.store((scale as f32).to_bits(), Relaxed);
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
    // Both upscaler hooks are installed and the title has not started.
    if wanted()
        && NOT_USED.get().is_none()
        && let Some(scale) = dlss_mip_scale(selection(), None)
    {
        crate::mip_bias::set_scale(Some(scale));
    }
}

/// The title's global sampler mip bias (an f32 its upscaler code sets) is
/// at `at`, an address in its mapped image: said with the render scale a
/// minute after the first upscaler dispatch (`crate::mip_bias`).
pub fn title_mip_bias_at(at: usize) {
    crate::mip_bias::title_bias_at(at);
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// Neither DLSS nor FSR can answer in this run: why, for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    NOT_USED.get().is_none() && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

/// For the settings menu: how the upscaler stands against what was asked
/// for: which answers (and FSR's version), why one asked is not there, or
/// when what is asked is taken; empty with nothing to say.
pub fn status() -> String {
    if let Some(why) = NOT_USED.get() {
        return larp_core::i18n::format("status.not_there", &[why]);
    }
    let mut said = Vec::new();
    let asked = ASKED_UPSCALER.load(Relaxed);
    if matches!(asked, DLSS | FSR | DITTO) && !ready(asked) {
        let why = MISSING[asked as usize - 1]
            .get()
            .map(String::as_str)
            .unwrap_or_else(|| larp_core::i18n::text("status.not_readied"));
        said.push(larp_core::i18n::format("status.upscaler_missing", &[&name(asked), &why]));
    }
    match TAKEN.load(Relaxed) {
        taken if taken != NOT_TAKEN && taken != asked_for() => {
            let key = if live() { "status.waits_frame_reset" } else { "status.taken_next_start" };
            said.push(larp_core::i18n::text(key).to_owned());
        }
        taken => match upscaler_of(if taken == NOT_TAKEN { asked_for() } else { taken }) {
            DLSS => said.push(larp_core::i18n::text("status.dlss_answers").to_owned()),
            DITTO => said.push(match crate::fsr::version(crate::ffx::Library::Ditto) {
                Some(v) => larp_core::i18n::format("status.ditto_version_answers", &[&v]),
                None => larp_core::i18n::text("status.ditto_answers").to_owned(),
            }),
            FSR => said.push(match crate::fsr::version(crate::ffx::Library::Amd) {
                Some(v) => larp_core::i18n::format("status.fsr_version_answers", &[&v]),
                None => larp_core::i18n::text("status.fsr_answers").to_owned(),
            }),
            _ => {}
        },
    }
    said.join(" ")
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it.
pub fn render_frame_begins() {
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    if request != 0 && taken != NOT_TAKEN && taken != asked_for() {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The upscaler that answers as the title was last told, or as asked
/// before it was told anything (for the settings menu): [`OWN`], [`DLSS`]
/// or [`FSR`].
pub(crate) fn upscaler() -> u32 {
    upscaler_of(selection())
}

/// What the title was last told, or what is asked before it was told
/// anything.
fn selection() -> u64 {
    match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    }
}

// Tequila 94e3ef8: the first samplers can precede the first dispatch.
// Use only the selected, available DLSS backend and replace the provisional
// scale as soon as the title sizes its targets (including tile rounding).
fn dlss_mip_scale(selected: u64, measured: Option<f32>) -> Option<f32> {
    (upscaler_of(selected) == DLSS)
        .then(|| measured.unwrap_or_else(|| f32::from_bits(selected as u32)))
        .filter(|ratio| ratio.is_finite() && *ratio > 0.0)
}

/// DLSS or FSR answers as the title was last told, or as asked before it
/// was told anything (for the settings menu).
pub(crate) fn on() -> bool {
    upscaler() != OWN
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    crate::slotfree::frame_reset();
    // The G-buffer and camera seen so far are of the targets about to go.
    crate::rr::reset_guides(None);
    let asked = asked_for();
    let active = wanted() && NOT_USED.get().is_none() && upscaler_of(asked) != OWN;
    crate::mip_bias::set_scale(active.then(|| f32::from_bits(asked as u32)));
    let was = TAKEN.swap(asked, Relaxed);
    if upscaler_of(asked) != DLSS {
        // Only a DLSS dispatch would let them go, and none comes now.
        crate::rr::release_idle_guides();
    }
    if was != asked {
        tracing::info!(
            upscaler = name(upscaler_of(asked)),
            scale = f32::from_bits(asked as u32),
            "upscaler: the settings' choice taken at the title's frame reset"
        );
    }
}

/// DLSS or FSR answers in place of the title's own upscaler (for the
/// detour of its pick): the layer answers the title's FidelityFX path.
pub fn answers() -> bool {
    wanted() && NOT_USED.get().is_none() && upscaler_of(taken()) != OWN
}

/// The render size on the path DLSS or FSR answers for an output of `width` x
/// `height`: each side the scale taken of the output's, to the nearest
/// line of the title's grid ([`GRID`]) that is not past the output's.
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let selected = taken();
    // Under the overscan (`crate::output_mode::overscan`), the output is
    // wider by its margins: the scale is lowered on both sides so as many
    // pixels are rendered as for the output chosen.
    let same_pixels = match (u32::try_from(width), u32::try_from(height)) {
        (Ok(w), Ok(h)) => crate::output_mode::same_pixels_scale((w, h)),
        _ => 1.0,
    };
    let scale = f64::from(f32::from_bits(selected as u32)) * same_pixels;
    let side = |output: i32| {
        let lines = (f64::from(output) * scale / f64::from(GRID) + 0.5).floor() as i32;
        lines.min(output / GRID).max(1) * GRID
    };
    let render = (side(width), side(height));
    // The size hook can be installed even if the mode hook failed.
    if width > 0
        && render.0 > 0
        && NOT_USED.get().is_none()
        && let Some(scale) = dlss_mip_scale(selected, Some(render.0 as f32 / width as f32))
    {
        crate::mip_bias::set_scale(Some(scale));
    }
    render
}

// FidelityFX API constants (`ffx_api.h`, `ffx_upscale.h`).
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
pub(crate) const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

// NGX constants (`nvsdk_ngx_defs.h`).
const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
/// Ray Reconstruction (`NVSDK_NGX_Feature_SuperSamplingDenoising`, `crate::rr`).
const NGX_FEATURE_SUPER_SAMPLING_DENOISING: i32 = 13;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_M`: the preset requested by default
/// from Ada on ([`card_preset`]).
const PRESET_M: u32 = 13;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K` (DLSS 4's transformer): the
/// preset requested by default on Turing and Ampere ([`card_preset`]).
const PRESET_K: u32 = 11;

/// `NVSDK_NGX_SUCCEED`.
pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

/// What NGX's header says of a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResultName {
    /// The header's name for it, without the `NVSDK_NGX_Result_` or
    /// `NVSDK_NGX_Result_FAIL_` before it.
    pub name: &'static str,
    /// The header's comment on it, in short.
    pub meaning: &'static str,
}

/// The name and meaning NGX's header gives a failure (`NVSDK_NGX_Result`).
/// None: a success, or a failure the header has no name for.
///
/// From `include/nvsdk_ngx_defs.h` of NVIDIA/DLSS (commit 9981c63), lines
/// 96 to 178; each arm names the line of its value.
pub(crate) fn result_name(result: u32) -> Option<ResultName> {
    let (name, meaning) = match result {
        // Line 102.
        0xBAD0_0000 => ("Fail", "a failure of no named kind"),
        // Line 106.
        0xBAD0_0001 => (
            "FeatureNotSupported",
            "not supported by this system, card or graphics API",
        ),
        // Line 113.
        0xBAD0_0002 => (
            "PlatformError",
            "an error in the graphics API, the operating system or a library NGX uses, such as NvAPI",
        ),
        // Line 118.
        0xBAD0_0003 => (
            "FeatureAlreadyExists",
            "a feature with the same parameters exists already",
        ),
        // Line 121.
        0xBAD0_0004 => ("FeatureNotFound", "no feature of this handle was found"),
        // Line 125.
        0xBAD0_0005 => (
            "InvalidParameter",
            "a parameter had the wrong value or type, or a required one was missing",
        ),
        // Line 130.
        0xBAD0_0006 => (
            "ScratchBufferTooSmall",
            "a scratch buffer was needed, and none or too small a one was given",
        ),
        // Line 134.
        0xBAD0_0007 => ("NotInitialized", "NGX was not initialised"),
        // Line 138.
        0xBAD0_0008 => (
            "UnsupportedInputFormat",
            "an input buffer has a format that is not supported",
        ),
        // Line 143.
        0xBAD0_0009 => (
            "RWFlagMissing",
            "an output buffer does not allow unordered access",
        ),
        // Line 146.
        0xBAD0_000A => ("MissingInput", "a required input was not given"),
        // Line 150.
        0xBAD0_000B => (
            "UnableToInitializeFeature",
            "the feature could not be initialised, likely because its library was not found",
        ),
        // Line 154.
        0xBAD0_000C => ("OutOfDate", "a newer driver or feature library is needed"),
        // Line 158.
        0xBAD0_000D => ("OutOfGPUMemory", "not enough GPU memory"),
        // Line 161.
        0xBAD0_000E => (
            "UnsupportedFormat",
            "a buffer has a format that is not supported",
        ),
        // Line 165.
        0xBAD0_000F => (
            "UnableToWriteToAppDataPath",
            "NGX has no permission to write to its data folder",
        ),
        // Line 169.
        0xBAD0_0010 => (
            "UnsupportedParameter",
            "a parameter or its value is not supported by this version",
        ),
        // Line 173.
        0xBAD0_0011 => (
            "Denied",
            "NVIDIA has restricted the feature for this application",
        ),
        // Line 177.
        0xBAD0_0012 => (
            "NotImplemented",
            "not implemented in this version of NGX, the driver or the feature library",
        ),
        _ => return None,
    };
    Some(ResultName { name, meaning })
}

/// A result code as a message shows it: the number, and where the header
/// names it ([`result_name`]) the name and meaning, as in
/// `0xbad00005 (InvalidParameter: a parameter had the wrong value ...)`.
pub(crate) fn result_text(result: u32) -> String {
    match result_name(result) {
        Some(ResultName { name, meaning }) => format!("{result:#x} ({name}: {meaning})"),
        None => format!("{result:#x}"),
    }
}

/// A feature's `FeatureInitResult` capability parameter as a message shows
/// it: a result code ([`result_text`]) NGX gives as a signed integer, or
/// that NGX gave none.
pub(crate) fn init_result_text(init_result: Option<i32>) -> String {
    init_result.map_or("not given".to_owned(), |result| result_text(result as u32))
}

#[cfg(test)]
mod result_tests {
    use super::{init_result_text, result_name, result_text, succeeded};

    /// Every failure of the header's `NVSDK_NGX_Result`, in its order.
    const NAMES: [(u32, &str); 19] = [
        (0xBAD0_0000, "Fail"),
        (0xBAD0_0001, "FeatureNotSupported"),
        (0xBAD0_0002, "PlatformError"),
        (0xBAD0_0003, "FeatureAlreadyExists"),
        (0xBAD0_0004, "FeatureNotFound"),
        (0xBAD0_0005, "InvalidParameter"),
        (0xBAD0_0006, "ScratchBufferTooSmall"),
        (0xBAD0_0007, "NotInitialized"),
        (0xBAD0_0008, "UnsupportedInputFormat"),
        (0xBAD0_0009, "RWFlagMissing"),
        (0xBAD0_000A, "MissingInput"),
        (0xBAD0_000B, "UnableToInitializeFeature"),
        (0xBAD0_000C, "OutOfDate"),
        (0xBAD0_000D, "OutOfGPUMemory"),
        (0xBAD0_000E, "UnsupportedFormat"),
        (0xBAD0_000F, "UnableToWriteToAppDataPath"),
        (0xBAD0_0010, "UnsupportedParameter"),
        (0xBAD0_0011, "Denied"),
        (0xBAD0_0012, "NotImplemented"),
    ];

    #[test]
    fn every_failure_of_the_header_has_its_name() {
        for (at, (result, name)) in NAMES.into_iter().enumerate() {
            assert_eq!(result, 0xBAD0_0000 + at as u32, "{name}");
            assert!(!succeeded(result), "{name}");
            assert_eq!(
                result_name(result).map(|named| named.name),
                Some(name),
                "{result:#x}"
            );
        }
    }

    #[test]
    fn every_name_has_a_meaning_of_its_own() {
        let meanings: std::collections::BTreeSet<&str> = NAMES
            .iter()
            .filter_map(|&(result, _)| result_name(result))
            .map(|named| named.meaning)
            .collect();
        assert_eq!(meanings.len(), NAMES.len(), "{meanings:?}");
        assert!(meanings.iter().all(|meaning| !meaning.is_empty()));
    }

    #[test]
    fn a_result_the_header_names_is_shown_with_its_name_and_meaning() {
        assert_eq!(
            result_text(0xBAD0_0005),
            "0xbad00005 (InvalidParameter: a parameter had the wrong value or type, or a required one was missing)"
        );
        assert_eq!(
            result_text(0xBAD0_0000),
            "0xbad00000 (Fail: a failure of no named kind)"
        );
        assert!(result_text(0xBAD0_0012).starts_with("0xbad00012 (NotImplemented: "));
    }

    #[test]
    fn a_result_the_header_does_not_name_is_shown_as_its_number() {
        // One past the header's last, a success and a number of another library's.
        for (result, shown) in [
            (0xBAD0_0013, "0xbad00013"),
            (1, "0x1"),
            (0x8007_000E, "0x8007000e"),
        ] {
            assert_eq!(result_name(result), None, "{shown}");
            assert_eq!(result_text(result), shown);
        }
    }

    #[test]
    fn a_feature_init_result_is_shown_as_the_result_code_it_is() {
        // 0xBAD0000B as NGX gives it, in a signed integer.
        let shown = init_result_text(Some(0xBAD0_000B_u32 as i32));
        assert!(
            shown.starts_with("0xbad0000b (UnableToInitializeFeature: "),
            "{shown}"
        );
        assert_eq!(init_result_text(Some(1)), "0x1");
        assert_eq!(init_result_text(None), "not given");
    }
}

// The core's exports (`nvsdk_ngx.h`; `__cdecl`, the Win64 convention).
type InitProjectId = unsafe extern "C" fn(
    project: *const u8,
    engine: i32,
    engine_version: *const u8,
    data_path: *const u16,
    device: *mut c_void,
    version: u32,
    info: *const CommonInfo,
) -> u32;
pub(crate) type GetParams = unsafe extern "C" fn(out: *mut *mut Params) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(params: *mut Params) -> u32;
pub(crate) type CreateFeature =
    unsafe extern "C" fn(list: *mut c_void, feature: i32, params: *mut Params, handle: *mut *mut c_void) -> u32;
pub(crate) type EvaluateFeature =
    unsafe extern "C" fn(list: *mut c_void, handle: *const c_void, params: *const Params, progress: *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32, feature: i32);

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const u16,
    path_count: u32,
    internal: *mut c_void,
    log: Option<LogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

/// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
#[repr(C)]
pub(crate) struct Params {
    vtable: *const usize,
}

/// Where each `Set` and `Get` overload of `NVSDK_NGX_Parameter` is in its
/// table. Declared: `Set` for u64, f32, f64, u32, i32, D3D11, D3D12,
/// pointer, the same eight `Get`, then `Reset`. MSVC places the overloads
/// of one name in reverse order of declaration; which layout the core has
/// is found at start ([`probe`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_pointer: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    name: &'static str,
}

const LAYOUTS: [Layout; 2] = [
    Layout {
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_d3d12: 1,
        set_pointer: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        name: "overloads in reverse order",
    },
    Layout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_d3d12: 6,
        set_pointer: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        name: "overloads in declared order",
    },
];

/// A parameter map of NGX's and the layout of its table.
#[derive(Clone, Copy)]
pub(crate) struct Map {
    pub(crate) params: *mut Params,
    pub(crate) layout: Layout,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        // SAFETY: a live map from the core; its table has 17 entries and
        // every index here is below that.
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(crate) fn set_u32(&self, name: &std::ffi::CStr, value: u32) {
        // SAFETY: the table's entry for this overload ([`Layout`]).
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        // SAFETY: a live map and a terminated name.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, name: &std::ffi::CStr, value: i32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, name: &std::ffi::CStr, value: f32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, name: &std::ffi::CStr, value: *mut c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_d3d12)) };
        // SAFETY: as `set_u32`; NGX holds no reference to the resource.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A pointer the feature reads at its evaluation (a matrix): it must stay
    /// valid until then.
    pub(crate) fn set_pointer(&self, name: &std::ffi::CStr, value: *const c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_pointer)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A `Get` overload into eight bytes (wider than any of the kinds read).
    fn get(&self, index: usize, name: &std::ffi::CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: the table's entry; every overload takes a pointer to at
        // most eight bytes.
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(index)) };
        // SAFETY: a live map, a terminated name and eight writable bytes.
        let result = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(result).then_some(out)
    }

    pub(crate) fn get_i32(&self, name: &std::ffi::CStr) -> Option<i32> {
        self.get(self.layout.get_i32, name).map(|v| v as u32 as i32)
    }

    pub(crate) fn get_u32(&self, name: &std::ffi::CStr) -> Option<u32> {
        self.get(self.layout.get_u32, name).map(|v| v as u32)
    }
}

/// The core's functions and what init gave.
pub(crate) struct Ngx {
    pub(crate) capability: GetParams,
    pub(crate) allocate: GetParams,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: CreateFeature,
    pub(crate) evaluate: EvaluateFeature,
    pub(crate) release: ReleaseFeature,
    pub(crate) layout: Layout,
    preset: u32,
    negate_jitter: bool,
    /// Ray Reconstruction (`crate::rr`): where its runtime is and its
    /// version, or why it cannot be made in this run.
    rr: Result<String, String>,
}

/// NGX has Ray Reconstruction and its runtime is there (`crate::rr`).
pub(crate) fn rr_available() -> bool {
    NGX.get().is_some_and(|ngx| ngx.rr.is_ok())
}

/// Ray Reconstruction's runtime: the file NGX loads for it.
const RR_RUNTIME: &str = "nvngx_dlssd.dll";

/// [`RR_RUNTIME`]'s file version as NGX's setup read it: none where the
/// file was not found or its version not read.
static RR_RUNTIME_VERSION: OnceLock<Option<[u16; 4]>> = OnceLock::new();

/// [`RR_RUNTIME_VERSION`], for the choice of Ray Reconstruction's preset.
pub(crate) fn rr_runtime_version() -> Option<[u16; 4]> {
    RR_RUNTIME_VERSION.get().copied().flatten()
}

/// Where [`RR_RUNTIME`] is, as NGX looks for it (loaded already, the model
/// folder `model`, beside `larp.exe`, the working folder), and its file's
/// version: none where it is in none of them.
fn rr_runtime(model: Option<&str>) -> Option<(String, Option<[u16; 4]>)> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    let version = |path: &std::path::Path| std::fs::read(path).ok().and_then(|bytes| crate::dlssfg::file_version(&bytes));
    let name = wide(RR_RUNTIME);
    // SAFETY: a terminated name; a lookup only, NGX loads it.
    let module = unsafe { GetModuleHandleW(name.as_ptr()) };
    if !module.is_null() {
        let mut path = [0u16; 1024];
        // SAFETY: a module's handle and a buffer of the length given.
        let length = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        let path = std::path::PathBuf::from(std::ffi::OsString::from_wide(&path[..length.min(path.len())]));
        return Some((format!("loaded from {}", path.display()), version(&path)));
    }
    let beside_exe = std::env::current_exe().ok().map(|exe| exe.with_file_name(RR_RUNTIME));
    let places = [
        model.map(|dir| ("in the model folder", std::path::Path::new(dir).join(RR_RUNTIME))),
        beside_exe.map(|path| ("beside larp.exe", path)),
        Some(("in the working folder", std::path::PathBuf::from(RR_RUNTIME))),
    ];
    places.into_iter().flatten().find(|(_, path)| path.is_file()).map(|(place, path)| {
        let full = std::path::absolute(&path).unwrap_or(path);
        (format!("{place} ({})", full.display()), version(&full))
    })
}

/// What the start's line says of Ray Reconstruction from NGX's capability
/// (`SuperSamplingDenoising.Available` and its `FeatureInitResult`) and
/// [`rr_runtime`]'s answer.
fn rr_status(available: Option<i32>, init_result: Option<i32>, runtime: Option<(String, Option<[u16; 4]>)>) -> Result<String, String> {
    let dotted = |v: [u16; 4]| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
    let place = |runtime: &Option<(String, Option<[u16; 4]>)>| match runtime {
        Some((place, Some(v))) => format!("{RR_RUNTIME} {} {place}", dotted(*v)),
        Some((place, None)) => format!("{RR_RUNTIME} (version not read) {place}"),
        None => format!("no {RR_RUNTIME} beside larp.exe, in the model folder or the working folder"),
    };
    match (available, &runtime) {
        (Some(1), Some(_)) => Ok(place(&runtime)),
        (Some(1), None) => Err(format!("NGX has Ray Reconstruction but {}", place(&runtime))),
        _ => Err(format!(
            "NGX has no Ray Reconstruction (SuperSamplingDenoising.Available {available:?}, FeatureInitResult {}); {}",
            init_result_text(init_result),
            place(&runtime)
        )),
    }
}

// SAFETY: function pointers into the core, and plain values.
unsafe impl Send for Ngx {}
// SAFETY: as above; calls into NGX go under [`LOCK`].
unsafe impl Sync for Ngx {}

static NGX: OnceLock<Ngx> = OnceLock::new();

/// NGX, once [`prepare`] made it ready.
pub(crate) fn ngx() -> Option<&'static Ngx> {
    NGX.get()
}

/// NGX's calls are not thread-safe: every one goes under this.
static LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A UTF-16 string, terminated.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// The folders the registry names for NGX's core, in the order NVIDIA's
/// own loader reads them (`nvsdk_ngx_loader.h`): the driver's keys (a
/// driver installed into the driver store), then the older location, which
/// is the one Wine and Proton set. The loader's first source, a query of
/// the adapter for the same path, is not made.
fn core_folders() -> Vec<String> {
    [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ]
    .into_iter()
    .filter_map(|(key, value)| registry_text(key, value))
    .collect()
}

/// A text value under `HKEY_LOCAL_MACHINE`.
fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(key);
    let value = wide(value);
    let mut buffer = vec![0u16; 1024];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// Loads NGX's core: from the registry's folders, else by name.
fn load_core() -> Result<(usize, String), String> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let mut tried = Vec::new();
    let named = core_folders().into_iter().map(|folder| format!(r"{}\_nvngx.dll", folder.trim_end_matches('\\')));
    for path in named.chain(["_nvngx.dll".to_owned(), "nvngx.dll".to_owned()]) {
        let w = wide(&path);
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(w.as_ptr()) };
        if !module.is_null() {
            return Ok((module as usize, path));
        }
        tried.push(path);
    }
    Err(format!("no NGX core ({})", tried.join(", ")))
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the NGX core has no {}", name.to_string_lossy())),
    }
}

/// The model folder (`LARP_DLSS_PATH`), or `dlss\` beside `larp.exe` if present:
/// NGX looks for its models there after the program's own folder.
pub(crate) fn model_folder() -> Option<String> {
    folder_of(std::env::var("LARP_DLSS_PATH").ok()).or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|d| d.join("dlss")))
            .filter(|d| d.is_dir())
            .map(|d| d.display().to_string())
    })
}

/// The folder a variable of the value `value` names, without the spaces
/// and quotes cmd keeps (`set LARP_DLSS_PATH="D:\My Games\dlss"`): none where
/// it is not set or nothing is left.
fn folder_of(value: Option<String>) -> Option<String> {
    value
        .and_then(|v| larp_core::config::env_path_value(std::ffi::OsStr::new(&v)))
        .map(|p| p.display().to_string())
}

#[cfg(test)]
#[test]
fn a_variable_that_is_unset_empty_or_blank_names_no_folder() {
    for value in [None, Some(""), Some("  "), Some("\t")] {
        assert_eq!(folder_of(value.map(str::to_owned)), None, "{value:?}");
    }
    let named = Some(r"C:\Larp\bin\dlss".to_owned());
    assert_eq!(folder_of(named.clone()), named);
    for value in [r#""C:\Larp\bin\dlss""#, r"C:\Larp\bin\dlss ", r#" "C:\Larp\bin\dlss" "#] {
        assert_eq!(folder_of(Some(value.to_owned())), named, "{value:?}");
    }
    assert_eq!(folder_of(Some(r#""""#.to_owned())), None);
}

/// NGX's own log lines (`LARP_DLSS_LOG=1`).
unsafe extern "C" fn ngx_log(message: *const u8, _level: u32, _feature: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NGX passes a terminated string, valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(message.cast()) };
    // This callback is registered only when LARP_DLSS_LOG=1. Keep it at INFO
    // so an opt-in NGX capture is available in ordinary release builds too;
    // the release logging cap intentionally filters DEBUG events.
    tracing::info!(
        "NGX: the library says: {}",
        text.to_string_lossy().trim_end()
    );
}

/// Which layout the core's parameter maps have: an integer and a float set
/// and read back on a map of its own. None if neither layout reads them.
fn probe(allocate: GetParams, destroy: DestroyParams) -> Option<Layout> {
    for layout in LAYOUTS {
        let mut params = std::ptr::null_mut();
        // SAFETY: the core's export; it writes the map's pointer.
        if !succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = Map { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        let whole = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get(layout.get_f32, c"larp.probe.f32").map(|v| v as u32) == Some(2.5f32.to_bits());
        // SAFETY: a map from `allocate`.
        unsafe { destroy(params) };
        if whole {
            return Some(layout);
        }
    }
    None
}

/// The preset asked (`LARP_DLSS_PRESET`: a letter or the number), else the
/// card's own ([`card_preset`], `ids` the adapter's PCI vendor and device).
/// Read once, at NGX's start: a value it does not know is said once.
fn preset(ids: Option<(u32, u32)>) -> u32 {
    let value = std::env::var("LARP_DLSS_PRESET").ok();
    if value.as_deref().is_none_or(|v| v.trim().is_empty()) {
        return card_preset(ids);
    }
    parse_preset(value.as_deref()).unwrap_or_else(|v| {
        let card = card_preset(ids);
        tracing::warn!(
            "LARP_DLSS_PRESET=\"{v}\" is no preset NGX has (A to O, or 0 to 15): preset {} is asked",
            preset_name(card)
        );
        card
    })
}

/// Whether it rains at the camera ([`set_wet`]).
static WET: AtomicBool = AtomicBool::new(false);
/// A feature made with the rain preset failed: it is not asked again.
static RAIN_REFUSED: AtomicBool = AtomicBool::new(false);

/// Said by the title's weather update (`larp_hle` `weather::rain`, with
/// `LARP_RAIN_FIX` on): whether it rains at the camera, held a few seconds
/// before it is said. While it does, a feature is made with
/// `LARP_DLSS_RAIN_PRESET`'s preset where one is named.
pub fn set_wet(wet: bool) {
    WET.store(wet, Relaxed);
}

/// `LARP_DLSS_RAIN_PRESET`: the preset while it rains at the camera (a
/// letter or the number, as `LARP_DLSS_PRESET`; read once). Measured
/// 15/12/2026 on an RTX 3060 Ti in a tropical storm (DLSS quality,
/// 1280x720 to 1920x1080): K, the card's own, wipes the falling rain's
/// streaks and drops out of the picture, M keeps them; M costs about 1 fps
/// in the walk (2.54 ms of the card a frame against K's 1.13, 07/12), so
/// it is taken only while it rains.
fn rain_preset() -> Option<u32> {
    static PRESET: OnceLock<Option<u32>> = OnceLock::new();
    *PRESET.get_or_init(|| {
        let value = std::env::var("LARP_DLSS_RAIN_PRESET").ok()?;
        if value.trim().is_empty() {
            return None;
        }
        match parse_preset(Some(&value)) {
            Ok(preset) => {
                tracing::info!(
                    preset = preset_name(preset),
                    "DLSS: the rain preset (LARP_DLSS_RAIN_PRESET), taken while it rains at the camera; said only with \
                     LARP_RAIN_FIX on, which reads the rain"
                );
                Some(preset)
            }
            Err(v) => {
                tracing::warn!("LARP_DLSS_RAIN_PRESET=\"{v}\" is no preset NGX has (A to O, or 0 to 15): none is taken");
                None
            }
        }
    })
}

/// The preset a feature is made with now: the rain preset while it rains
/// at the camera, else NGX's.
fn preset_now(ngx: &Ngx) -> u32 {
    if let Some(live) = crate::live::sr_preset() {
        return live;
    }
    match rain_preset() {
        Some(rain) if WET.load(Relaxed) => rain,
        _ => ngx.preset,
    }
}

/// `LARP_DLSS_PRESET`'s value as NGX's preset number: `A`..`O` are 1..15,
/// and a number is taken as it is if NGX has it (0, its default, to 15).
/// Unset or blank is M; anything else is the trimmed value, refused.
fn parse_preset(value: Option<&str>) -> Result<u32, &str> {
    let v = value.unwrap_or("").trim();
    if v.is_empty() {
        return Ok(PRESET_M);
    }
    match v.parse::<u32>() {
        Ok(n @ 0..=15) => Ok(n),
        Ok(_) => Err(v),
        Err(_) => match v.to_ascii_uppercase().as_bytes() {
            [c @ b'A'..=b'O'] => Ok(u32::from(c - b'A') + 1),
            _ => Err(v),
        },
    }
}

/// The preset for the card, by its PCI ids `(vendor, device)`: K on NVIDIA
/// cards before Ada (device ids below 0x2680: Turing and Ampere), whose
/// tensor cores have no FP8, which DLSS 4.5's presets M and L lean on; M on
/// Ada and later. Measured on an RTX 3060 Ti (07/12/2026, balanced, 1120x624
/// to 1920x1080, `LARP_CARD_TIMES`): M 2.54 ms of the card a frame, K 1.13.
fn card_preset(ids: Option<(u32, u32)>) -> u32 {
    match ids {
        Some((0x10de, device)) if device < 0x2680 => PRESET_K,
        _ => PRESET_M,
    }
}

fn preset_name(preset: u32) -> String {
    match preset {
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier, asks whether DLSS is
/// there and checks the parameter maps' layout. Ok: the line to print;
/// Err: why DLSS is not used. Ray Reconstruction's line (`crate::rr`) is
/// said after it, on or off and why.
pub fn prepare() -> Result<String, String> {
    let prepared = prepare_ngx();
    let rr = match (&prepared, NGX.get()) {
        (Ok(_), Some(ngx)) => ngx.rr.clone(),
        (Err(why), _) => Err(format!("DLSS is not there ({why})")),
        (Ok(_), None) => Err("NGX was not made ready".to_owned()),
    };
    tracing::info!("{}", crate::rr::start_line(rr));
    prepared
}

fn prepare_ngx() -> Result<String, String> {
    let _zone = larp_tracy::zone!("upscaler: prepare");
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    let (module, core) = load_core()?;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: the core's exports, of these signatures (`nvsdk_ngx.h`).
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    // The model's folder, searched after the program's own (or `dlss\` beside `larp.exe`).
    let model = model_folder();
    // Frame Warp's runtime (`crate::framewarp`, while it is on), where it is
    // in another folder: NGX finds a feature's library in these.
    let latewarp = crate::framewarp::latewarp_search_dir()
        .filter(|dir| model.as_deref().is_none_or(|m| !m.eq_ignore_ascii_case(dir)));
    // Kept for the run: NGX may look in the folders after init returns.
    let paths: &'static [*const u16] = Box::leak(
        model
            .iter()
            .chain(latewarp.iter())
            .map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr())
            .collect(),
    );
    let log = std::env::var_os("LARP_DLSS_LOG").is_some_and(|v| v == "1");
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: log.then_some(ngx_log as LogCallback),
        log_level: u32::from(log),
        other_sinks_off: false,
    }));
    // NGX writes its own files (logs) under this folder.
    let data = wide(&std::env::temp_dir().to_string_lossy());
    // A project identifier of ours (GUID form), engine "custom".
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: the export, with terminated strings, the live host device and
    // an information block that outlives the call.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        return Err(format!(
            "NGX init refused ({}; core {core})",
            result_text(result)
        ));
    }
    let layout = probe(allocate, destroy).ok_or("NGX's parameter maps have neither known layout")?;
    let mut caps = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { get_capability(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout };
    let available = map.get_i32(c"SuperSampling.Available");
    let old_driver = map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"SuperSampling.FeatureInitResult");
    let rr_available = map.get_i32(c"SuperSamplingDenoising.Available");
    let rr_init_result = map.get_i32(c"SuperSamplingDenoising.FeatureInitResult");
    // SAFETY: a map from `get_capability`, which the caller destroys.
    unsafe { destroy(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err("DLSS needs a newer driver".to_owned());
    }
    if available != Some(1) {
        return Err(format!(
            "DLSS is not available (SuperSampling.Available {available:?}, FeatureInitResult {}; \
             model folder {})",
            init_result_text(init_result),
            model.as_deref().unwrap_or("none: LARP_DLSS_PATH unset")
        ));
    }
    let preset = preset(host.adapter_ids());
    let negate_jitter = parse_negate_jitter(std::env::var("LARP_DLSS_JITTER").ok().as_deref());
    let runtime = rr_runtime(model.as_deref());
    let _ = RR_RUNTIME_VERSION.set(runtime.as_ref().and_then(|(_, version)| *version));
    let _ = NGX.set(Ngx {
        capability: get_capability,
        allocate,
        destroy,
        create,
        evaluate,
        release,
        layout,
        preset,
        negate_jitter,
        rr: rr_status(rr_available, rr_init_result, runtime),
    });
    Ok(format!(
        "NGX core {core}, model folder {}, preset {}, parameter maps with {}{}",
        model.as_deref().unwrap_or("none (the program's own)"),
        preset_name(preset),
        layout.name,
        if negate_jitter { ", jitter negated (LARP_DLSS_JITTER=negate)" } else { "" }
    ))
}

/// `LARP_DLSS_JITTER=negate`, as [`larp_core::switch::word`] reads it.
fn parse_negate_jitter(value: Option<&str>) -> bool {
    let value = value.map(std::ffi::OsStr::new);
    larp_core::switch::word_in("LARP_DLSS_JITTER", value, &["negate"]).is_some()
}

/// The title's mode pick went through the detour: `picked` is what the
/// title's function gave, `answered` what the title is told.
pub fn mode_picked(picked: u32, answered: u32) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

/// A DLSS feature and the parameter map it is evaluated with. Released
/// when the last share goes: the context's, and each host list's that
/// evaluated it ([`crate::host::HostList::hold`]), let go once it has run.
struct Feature {
    handle: usize,
    params: usize,
    history: History,
    /// Render and output size it was made for.
    render: [u32; 2],
    output: [u32; 2],
    /// Made to find the exposure itself (the context's flag, or a dispatch
    /// without an exposure texture).
    auto_exposure: bool,
    /// NGX's preset it was made with ([`preset_now`]).
    preset: u32,
    /// A Ray Reconstruction feature (`crate::rr`), and whether it was made
    /// with the roughness packed in the normals' alpha; none for SR.
    rr_packed: Option<bool>,
}

/// Only the dispatch following a successful evaluation can reproject from
/// this feature's history. The title's motion vectors span one frame.
#[derive(Default)]
struct History {
    /// Context dispatches start at one. Zero means the feature has no history.
    next_dispatch: AtomicU64,
}

impl History {
    /// Called under the NGX lock, together with the evaluation.
    fn needs_reset(&self, dispatch: u64, title_reset: bool) -> bool {
        title_reset || self.next_dispatch.load(Relaxed) != dispatch
    }

    /// Whether the feature has a history that `dispatch` does not follow:
    /// one or more dispatches since its last evaluation never reached NGX.
    fn skipped(&self, dispatch: u64) -> bool {
        let next = self.next_dispatch.load(Relaxed);
        next != 0 && next != dispatch
    }

    fn evaluated(&self, dispatch: u64, result: u32) {
        self.next_dispatch.store(if succeeded(result) { dispatch.wrapping_add(1) } else { 0 }, Relaxed);
    }
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = NGX.get() else { return };
        let _held = lock();
        // SAFETY: a handle and a map from the core, used by nothing that is
        // still to run (every list that evaluated it held a share).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS: a feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
        RELEASED.fetch_add(1, Relaxed);
    }
}

/// Where a context keeps a feature; shared with what is made ahead for it
/// ([`next_ahead`]).
type Slot = Arc<Mutex<Option<Arc<Feature>>>>;

/// What the title's newest context will ask of NGX at its first dispatch,
/// not made yet. Three features and the guides' pass were made one after
/// another inside the frame that shows the world for the first time, half a
/// second of its 0.85 (24/12/2026): Ray Reconstruction's (0.25 s), the frame
/// generation's (0.13 s), and SR's (0.1 to 0.15 s) for the one dispatch that
/// found the guides' pass still being made. The title makes its context a
/// minute before, with the sizes: they are made then, one a frame, behind the
/// loading pictures (`crate::dlssfg::present`). A dispatch that asks for
/// something else makes its own, as before. `LARP_UPSCALER_AHEAD=0`: nothing
/// is made ahead.
struct Ahead {
    flags: u32,
    render: [u32; 2],
    output: [u32; 2],
    rr: Option<Weak<Mutex<Option<Arc<Feature>>>>>,
    sr: Option<Weak<Mutex<Option<Arc<Feature>>>>>,
    generation: bool,
}

static AHEAD: Mutex<Option<Ahead>> = Mutex::new(None);

/// One thing to make ahead.
pub(crate) enum AheadJob {
    Upscaler(UpscalerAhead),
    /// The frame generation's feature, for this render size.
    Generation([u32; 2]),
}

pub(crate) struct UpscalerAhead {
    flags: u32,
    render: [u32; 2],
    output: [u32; 2],
    slot: Slot,
    /// Ray Reconstruction's, with the roughness packed or not; SR's if none.
    rr_packed: Option<bool>,
}

/// A feature made ahead, its context's only once the list it was made on was
/// sent ([`UpscalerAhead::keep`]).
#[derive(Clone)]
pub(crate) struct MadeAhead {
    feature: Arc<Feature>,
    /// What it was run on ([`run_ahead`]): until the list has run.
    _run_on: Arc<Vec<ID3D12Resource>>,
}

impl UpscalerAhead {
    /// Gives it to the context, unless a dispatch made its own meanwhile.
    pub(crate) fn keep(self, made: MadeAhead) {
        self.slot.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(made.feature);
    }

    /// Makes it on `list`, open and ours.
    pub(crate) fn make(&self, list: *mut c_void) -> Option<MadeAhead> {
        let ngx = ngx()?;
        let preset = if self.rr_packed.is_some() { crate::rr::preset() } else { preset_now(ngx) };
        let _held = lock();
        let feature =
            make_feature(ngx, self.flags, list, self.render, self.output, self.flags & FFX_AUTO_EXPOSURE != 0, preset, self.rr_packed)?;
        let run_on = if self.rr_packed.is_some() { run_ahead(ngx, &feature, list, self.render, self.output) } else { Vec::new() };
        Some(MadeAhead { feature: Arc::new(feature), _run_on: Arc::new(run_on) })
    }
}

/// Runs Ray Reconstruction's new feature once on black textures of its
/// sizes, on `list`: part of what it makes, it makes at its first run, not
/// when it is made (0.1 s of the world's first frame: 338 and 341 ms with
/// this, 433 and 446 without, 24/12/2026). Its history says nothing of it,
/// so the first dispatch starts it anew ([`History::needs_reset`]). The
/// textures, for the list to have run before they go.
fn run_ahead(ngx: &Ngx, feature: &Feature, list: *mut c_void, render: [u32; 2], output: [u32; 2]) -> Vec<ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    let Some(host) = crate::host::host() else { return Vec::new() };
    let texture = |[width, height]: [u32; 2], format, written: bool| {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: if written { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let state = if written { D3D12_RESOURCE_STATE_UNORDERED_ACCESS } else { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain texture; the out pointer is ours.
        unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.ok()?;
        made
    };
    let inputs = [
        (c"Color", render, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (c"Output", output, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (c"Depth", render, DXGI_FORMAT_R32_FLOAT),
        (c"MotionVectors", render, DXGI_FORMAT_R16G16_FLOAT),
        (c"DLSS.Input.DiffuseAlbedo", render, DXGI_FORMAT_R8G8B8A8_UNORM),
        (c"DLSS.Input.SpecularAlbedo", render, DXGI_FORMAT_R8G8B8A8_UNORM),
        (c"GBuffer.Normals", render, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (c"DLSSD.SpecularHitDistance", render, DXGI_FORMAT_R16_FLOAT),
        (c"DLSS.Input.Bias.Current.Color.Mask", render, DXGI_FORMAT_R8_UNORM),
    ];
    let textures: Vec<ID3D12Resource> =
        inputs.iter().map_while(|&(name, size, format)| texture(size, format, name == c"Output")).collect();
    if textures.len() != inputs.len() {
        return Vec::new();
    }
    let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
    for ((name, ..), texture) in inputs.iter().zip(&textures) {
        map.set_resource(name, texture.as_raw());
    }
    for none in [c"ExposureTexture", c"GBuffer.Roughness", c"GBuffer.SpecularMvec"] {
        map.set_resource(none, std::ptr::null_mut());
    }
    let same: [f32; 16] = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    let matrices = [c"WorldToViewMatrix", c"ViewToClipMatrix"];
    for name in matrices {
        map.set_pointer(name, same.as_ptr().cast());
    }
    for (name, value) in [
        (c"Jitter.Offset.X", 0.0),
        (c"Jitter.Offset.Y", 0.0),
        (c"MV.Scale.X", 1.0),
        (c"MV.Scale.Y", 1.0),
        (c"Sharpness", 0.0),
        (c"DLSS.Pre.Exposure", 1.0),
        (c"DLSS.Exposure.Scale", 1.0),
        (c"FrameTimeDeltaInMsec", 33.0),
    ] {
        map.set_f32(name, value);
    }
    map.set_i32(c"Reset", 1);
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
    // SAFETY: an open list of ours, a live feature, its map and textures the
    // list's run keeps.
    let result = unsafe { (ngx.evaluate)(list, feature.handle as *const c_void, map.params, std::ptr::null()) };
    // Nothing of ours is pointed at once NGX has returned: a dispatch names
    // its own.
    for name in matrices {
        map.set_pointer(name, std::ptr::null());
    }
    for (name, ..) in inputs {
        map.set_resource(name, std::ptr::null_mut());
    }
    if !succeeded(result) {
        tracing::warn!(result = %result_text(result), "Ray Reconstruction: its run ahead of the world failed; the first dispatch does its part");
    }
    textures
}

fn ahead_asked(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

impl Ahead {
    fn of(ctx: &Context) -> Option<Ahead> {
        (ctx.max_render.iter().chain(&ctx.max_upscale).all(|&n| n > 0)).then(|| Ahead {
            flags: ctx.flags,
            render: ctx.max_render,
            output: ctx.max_upscale,
            rr: Some(Arc::downgrade(&ctx.rr_feature)),
            sr: Some(Arc::downgrade(&ctx.feature)),
            generation: true,
        })
    }

    /// Ray Reconstruction's feature where it runs (`rr_packed`), SR's, then
    /// the frame generation's; not one a dispatch made meanwhile, nor one
    /// whose context the title destroyed.
    fn next(&mut self, rr_packed: Option<bool>) -> Option<AheadJob> {
        let empty = |slot: Weak<Mutex<Option<Arc<Feature>>>>| {
            slot.upgrade().filter(|slot| slot.lock().unwrap_or_else(|e| e.into_inner()).is_none())
        };
        let (flags, render, output) = (self.flags, self.render, self.output);
        if let Some(slot) = self.rr.take().and_then(empty)
            && rr_packed.is_some()
        {
            return Some(AheadJob::Upscaler(UpscalerAhead { flags, render, output, slot, rr_packed }));
        }
        if let Some(slot) = self.sr.take().and_then(empty) {
            return Some(AheadJob::Upscaler(UpscalerAhead { flags, render, output, slot, rr_packed: None }));
        }
        std::mem::take(&mut self.generation).then_some(AheadJob::Generation(render))
    }
}

/// The next thing to make ahead for the title's newest context, if any: one
/// a call, each once.
pub(crate) fn next_ahead(rr_packed: Option<bool>) -> Option<AheadJob> {
    let mut ahead = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    let job = ahead.as_mut()?.next(rr_packed);
    if job.is_none() {
        *ahead = None;
    }
    job
}

/// A context the title made.
struct Context {
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    feature: Slot,
    /// Includes dispatches for which the title's list or inputs were unavailable.
    dispatches: AtomicU64,
    /// What the last feature that could not be made was asked for (render
    /// and output size, auto exposure): not tried again as long as the
    /// title asks the same.
    refused: Mutex<Option<([u32; 2], [u32; 2], bool, u32)>>,
    /// The Ray Reconstruction feature (`crate::rr`), beside SR's, and what
    /// the last one that could not be made was asked for (render and output
    /// size, auto exposure, roughness packed): no rain preset in it.
    rr_feature: Slot,
    rr_refused: Mutex<Option<([u32; 2], [u32; 2], bool, bool)>>,
    /// Made for FSR: the runtime's side ([`crate::fsr`]); none, for DLSS.
    fsr: Option<crate::fsr::Context>,
}

/// Since the start: features made and released, the detour's answers that
/// were not the title's.
static CREATED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The last dispatch's render and output size.
static SIZES: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];

/// Where the title's reactive mask is in `ffxDispatchDescUpscale`: after
/// the colour, depth, motion vectors and exposure (`FfxApiResource` each,
/// from 0x18), before the transparency and composition mask and the output
/// (0x138).
const REACTIVE: usize = 0xD8;
const _: () = {
    assert!(std::mem::size_of::<crate::ffx::Resource>() == 0x30);
    assert!(std::mem::offset_of!(crate::ffx::Resource, state) == 0x28);
    assert!(0x18 + 4 * std::mem::size_of::<crate::ffx::Resource>() == REACTIVE);
    assert!(REACTIVE + 2 * std::mem::size_of::<crate::ffx::Resource>() == 0x138);
};

/// The transparency and composition mask, right after the reactive mask:
/// FidelityFX's mask of where alpha-blended and composited things are drawn
/// (particles, falling rain).
const COMPOSITION: usize = REACTIVE + 0x30;

/// Since the start: DLSS dispatches whose description named a transparency
/// and composition mask, and evaluations that succeeded with it passed in
/// the reactive mask's place.
static COMPOSITION_GIVEN: AtomicU64 = AtomicU64::new(0);
static COMPOSITION_PASSED: AtomicU64 = AtomicU64::new(0);

/// `LARP_DLSS_COMPOSITION`: where the title names no reactive mask, its
/// transparency and composition mask goes to DLSS in its place (on with
/// `1`, `on`, `true` or `yes`; read once).
fn composition_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_DLSS_COMPOSITION")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

/// Since the start: DLSS dispatches that came to an evaluation's inputs,
/// those of them whose description named a reactive mask, and evaluations
/// that succeeded with it passed ([`Mask`]).
static MASK_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static MASK_GIVEN: AtomicU64 = AtomicU64::new(0);
static MASK_PASSED: AtomicU64 = AtomicU64::new(0);
/// An evaluation with the mask failed: it is not passed again in this run.
static MASK_REFUSED: AtomicBool = AtomicBool::new(false);

/// `LARP_DLSS_REACTIVE`: the title's reactive mask goes to DLSS as
/// `DLSS.Input.Bias.Current.Color.Mask` (on unless `0` or `off`; read once).
fn reactive_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::enabled_by_default("LARP_DLSS_REACTIVE"))
}

/// What a DLSS evaluation does with the title's reactive mask (the
/// FidelityFX description's, whose values say where the history is to be
/// trusted less, as DLSS's bias towards the current colour does; vodka
/// v0.7.0, accc12ae).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mask {
    /// `LARP_DLSS_REACTIVE=0`: the parameter is never set.
    Off,
    /// The parameter set to null, and why.
    Null(NoMask),
    /// Passed; `moved`: the title states it in a state no compute shader
    /// reads (its mask pass's), so it is moved to one for the evaluation
    /// and back, as `crate::fsr` does for FSR.
    Pass { moved: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoMask {
    /// The title named none.
    NotGiven,
    /// An evaluation with it failed earlier in the run.
    Refused,
    /// No host copy (a buffer, or a texture the host refused).
    NoHostCopy,
    /// Not a 2D texture.
    NotTexture2D,
    /// Smaller than the render size, which DLSS reads of every input.
    TooSmall,
}

/// [`Mask`] for a dispatch: the switch (`on`), an earlier failure
/// (`refused`), whether the title named a mask (`given`), its host copy's
/// shape (2D, width, height), the render size and the `FfxApiResourceState`
/// the title states the mask in.
fn mask_use(on: bool, refused: bool, given: bool, host: Option<(bool, u64, u32)>, render: [u32; 2], stated: u32) -> Mask {
    if !on {
        return Mask::Off;
    }
    let why = if !given {
        NoMask::NotGiven
    } else if refused {
        NoMask::Refused
    } else {
        match host {
            None => NoMask::NoHostCopy,
            Some((false, ..)) => NoMask::NotTexture2D,
            Some((true, width, height)) if width < u64::from(render[0]) || height < render[1] => NoMask::TooSmall,
            Some(_) => return Mask::Pass { moved: stated & crate::ffx::STATE_COMPUTE_READ == 0 },
        }
    };
    Mask::Null(why)
}

/// The line on the reactive mask, said with the title's mip bias a minute
/// after the first dispatch: how often the title named one and DLSS got it.
fn mask_counts_line() -> Option<String> {
    let dispatches = MASK_DISPATCHES.load(Relaxed);
    (dispatches > 0).then(|| {
        format!(
            "DLSS: the title's reactive mask (LARP_DLSS_REACTIVE {}) named in {} of {dispatches} DLSS dispatches, \
             passed to {} evaluations that succeeded{}; its transparency and composition mask named in {} \
             (LARP_DLSS_COMPOSITION {}), passed in its place to {}",
            if reactive_wanted() { "on" } else { "off" },
            MASK_GIVEN.load(Relaxed),
            MASK_PASSED.load(Relaxed),
            if MASK_REFUSED.load(Relaxed) { "; refused after an evaluation with it failed" } else { "" },
            COMPOSITION_GIVEN.load(Relaxed),
            if composition_wanted() { "on" } else { "off" },
            COMPOSITION_PASSED.load(Relaxed),
        )
    })
}

/// When the first upscaler dispatch came, and whether the line said a
/// minute after it is said.
static FIRST_DISPATCH: OnceLock<std::time::Instant> = OnceLock::new();
static MINUTE_SAID: AtomicBool = AtomicBool::new(false);
const MINUTE: std::time::Duration = std::time::Duration::from_secs(60);

/// True once: at the first dispatch a minute or more after the first.
fn a_minute_after_the_first_dispatch() -> bool {
    if MINUTE_SAID.load(Relaxed) {
        return false;
    }
    let first = *FIRST_DISPATCH.get_or_init(std::time::Instant::now);
    first.elapsed() >= MINUTE && !MINUTE_SAID.swap(true, Relaxed)
}

/// The jitter passed since the last report: x and y, least and most.
static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposure passed since the last report, least and
/// most, and how many were not finite.
#[cfg(feature = "diagnostics")]
static PRE_EXPOSURE: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

/// Diagnostics: what a dispatch asks, as far as it stays the same from
/// frame to frame: the five resources (colour, depth, motion vectors,
/// exposure, output), the render and output sizes, a reset, and whether
/// the pre-exposure and the frame's time are finite and above 0.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Asked {
    resources: [usize; 5],
    sizes: [u32; 4],
    reset: bool,
    sound: [bool; 2],
}

/// Diagnostics: a line at each dispatch that asks something other than the
/// one before it ([`Asked`]), the first 200: the log then has the frame at
/// which the title changed a resource, asked a reset or passed a value no
/// evaluation can use (a picture that goes black and stays so after a
/// change of scene is one of these, or is not the upscaler's).
#[cfg(feature = "diagnostics")]
fn asked(now: Asked, pre_exposure: f32, frame_ms: f32) {
    static LAST: Mutex<Option<Asked>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    {
        let mut p = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner());
        let p = p.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exposure.is_finite() {
            p.0 = [p.0[0].min(pre_exposure), p.0[1].max(pre_exposure)];
        } else {
            p.1 += 1;
        }
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    drop(last);
    if first || SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let [colour, depth, vectors, exposure, output] = now.resources;
    tracing::debug!(
        frame = crate::frame::current(),
        colour = format_args!("{colour:#x}"),
        depth = format_args!("{depth:#x}"),
        motion_vectors = format_args!("{vectors:#x}"),
        exposure = format_args!("{exposure:#x}"),
        output = format_args!("{output:#x}"),
        render = format_args!("{}x{}", now.sizes[0], now.sizes[1]),
        upscale = format_args!("{}x{}", now.sizes[2], now.sizes[3]),
        reset = now.reset,
        pre_exposure,
        frame_ms,
        "upscaler: a dispatch asks other than the one before it"
    );
}

fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description, its type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h`.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxCreateContext(context, description, allocator)`: a context for the
/// upscaler taken ([`upscaler_of`]), fixed for its life; with the title's
/// own taken (the title took the FidelityFX path itself), for the default.
/// A context is written whatever the runtime answered: the title does not
/// test the result (`gctx_ffx_fsr_create_context_q`).
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: create context");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        once_unknown("create", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    let upscaler = match upscaler_of(taken()) {
        OWN => [DLSS, FSR, DITTO].into_iter().find(|&u| ready(u)).unwrap_or(DLSS),
        u => u,
    };
    let (fsr, code) = match upscaler {
        FSR | DITTO => {
            let library = if upscaler == DITTO { crate::ffx::Library::Ditto } else { crate::ffx::Library::Amd };
            let (fsr, code) = crate::fsr::create(library, desc);
            (Some(fsr), code)
        }
        _ => (None, FFX_OK),
    };
    let ctx = Context {
        flags: read(desc, 0x10),
        max_render: [read(desc, 0x14), read(desc, 0x18)],
        max_upscale: [read(desc, 0x1C), read(desc, 0x20)],
        feature: Slot::default(),
        dispatches: AtomicU64::new(0),
        refused: Mutex::new(None),
        rr_feature: Slot::default(),
        rr_refused: Mutex::new(None),
        fsr,
    };
    tracing::info!(
        upscaler = name(upscaler),
        flags = format_args!("{:#x}", ctx.flags),
        hdr = ctx.flags & FFX_HDR != 0,
        depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0,
        auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0,
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        "upscaler: the title made its FidelityFX context"
    );
    if upscaler == DLSS && ahead_asked(std::env::var("LARP_UPSCALER_AHEAD").ok().as_deref()) {
        *AHEAD.lock().unwrap_or_else(|e| e.into_inner()) = Ahead::of(&ctx);
        crate::rr::prepare();
        crate::host::compile_ahead();
    }
    // SAFETY: the title's slot for the context.
    unsafe { context.write(Box::into_raw(Box::new(ctx)).cast()) };
    code
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`; the title destroys it once.
    drop(unsafe { Box::from_raw(ctx.cast::<Context>()) });
    // SAFETY: the title's slot.
    unsafe { context.write(std::ptr::null_mut()) };
    tracing::debug!("upscaler: the title destroyed its FidelityFX context");
    FFX_OK
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)`: on an FSR context the runtime's
/// answer ([`crate::fsr::query`]), else answered here.
pub extern "system" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = if context.is_null() { std::ptr::null_mut() } else { unsafe { context.read() } };
    if !ctx.is_null() {
        // SAFETY: made by `create_context`, alive until the title destroys
        // it.
        let ctx = unsafe { &*ctx.cast::<Context>() };
        if let Some(fsr) = &ctx.fsr
            && let Some(code) = crate::fsr::query(fsr, desc)
        {
            let i = match header_type(desc) {
                QUERY_PHASE_COUNT => 0,
                QUERY_JITTER_OFFSET => 1,
                _ => 2,
            };
            QUERIES[i].fetch_add(1, Relaxed);
            return code;
        }
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            QUERIES[0].fetch_add(1, Relaxed);
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            // As FSR: 8 times the ratio of pixel areas.
            let count = (8.0f32 * (display as f32 / render as f32).powf(2.0)) as i32;
            // SAFETY: the title's out pointer.
            unsafe { out.write(count) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            QUERIES[1].fetch_add(1, Relaxed);
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: the title's out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            QUERIES[2].fetch_add(1, Relaxed);
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage`: total, aliasable.
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        other => {
            QUERIES[3].fetch_add(1, Relaxed);
            once_unknown("query", other);
            FFX_UNKNOWN_DESCTYPE
        }
    }
}

fn once_unknown(call: &str, kind: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(call, kind = format_args!("{kind:#x}"), "DLSS: a FidelityFX description of a kind not answered (said once)");
    }
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = %result_text(result),
            "DLSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// The perf-quality value for a render-to-output ratio. A size on the
/// title's grid ([`GRID`]) lies a little to either side of its mode's
/// ratio.
fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= 0.98 => 5,  // DLAA
        r if r >= 0.65 => 2,  // MaxQuality (0.667)
        r if r >= 0.57 => 1,  // Balanced (0.58)
        r if r >= 0.49 => 0,  // MaxPerf (0.5)
        _ => 3,               // UltraPerformance (0.333)
    }
}

/// Makes a feature on `list` for a render size up to `render` and an output
/// of `output`: SR, or with `rr_packed` Ray Reconstruction (`crate::rr`,
/// the roughness packed in the normals' alpha or not), with its own preset.
#[allow(clippy::too_many_arguments)]
fn make_feature(
    ngx: &Ngx,
    context_flags: u32,
    list: *mut c_void,
    render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
    preset: u32,
    rr_packed: Option<bool>,
) -> Option<Feature> {
    let _zone = larp_tracy::zone!("upscaler: make the feature");
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        once_failed("allocating a parameter map", result);
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    let quality = perf_quality(render[0] as f32 / output[0].max(1) as f32);
    let mut flags = 0;
    if context_flags & FFX_HDR != 0 {
        flags |= DLSS_IS_HDR;
    }
    if context_flags & FFX_DISPLAY_RESOLUTION_MV == 0 {
        flags |= DLSS_MV_LOW_RES;
    }
    if context_flags & FFX_MV_JITTERED != 0 {
        flags |= DLSS_MV_JITTERED;
    }
    if context_flags & FFX_DEPTH_INVERTED != 0 {
        flags |= DLSS_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_AUTO_EXPOSURE;
    }
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", quality);
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    let hints = match rr_packed {
        None => [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ],
        Some(packed) => {
            // Denoising on, the roughness where the guides put it, and the
            // depth as the hardware wrote it (vodka v0.9.0-rc.3).
            map.set_i32(c"DLSS.Denoise.Mode", 1);
            map.set_i32(c"DLSS.Roughness.Mode", i32::from(packed));
            map.set_i32(c"DLSS.Use.HW.Depth", 1);
            [
                c"RayReconstruction.Hint.Render.Preset.DLAA",
                c"RayReconstruction.Hint.Render.Preset.Quality",
                c"RayReconstruction.Hint.Render.Preset.Balanced",
                c"RayReconstruction.Hint.Render.Preset.Performance",
                c"RayReconstruction.Hint.Render.Preset.UltraPerformance",
                c"RayReconstruction.Hint.Render.Preset.UltraQuality",
            ]
        }
    };
    for hint in hints {
        map.set_u32(hint, preset);
    }
    let (feature_id, what) = match rr_packed {
        None => (NGX_FEATURE_SUPER_SAMPLING, "DLSS"),
        Some(_) => (NGX_FEATURE_SUPER_SAMPLING_DENOISING, "DLSS Ray Reconstruction"),
    };
    let mut handle = std::ptr::null_mut();
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when: &str| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(&format!("right {when} the {what} feature is made"));
        }
    };
    memory("before");
    // SAFETY: an open host list, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list, feature_id, params, &mut handle) };
    memory("after");
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        once_failed(if rr_packed.is_some() { "creating the Ray Reconstruction feature" } else { "creating the feature" }, result);
        return None;
    }
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        perf_quality = quality,
        preset = if rr_packed.is_some() { crate::rr::preset_name(preset) } else { preset_name(preset) },
        wet = rr_packed.is_none() && preset != ngx.preset,
        ray_reconstruction = rr_packed.is_some(),
        roughness_packed = rr_packed.unwrap_or(false),
        flags = format_args!("{flags:#x}"),
        "DLSS: feature made"
    );
    Some(Feature {
        handle: handle as usize,
        params: params as usize,
        history: History::default(),
        render,
        output,
        auto_exposure,
        preset,
        rr_packed,
    })
}

/// The camera's view-to-clip matrix (row vectors) from the title's planes
/// and vertical field of view, for Ray Reconstruction: none where they
/// make no projection (vodka v0.9.0-rc.3).
fn view_to_clip(planes: [f32; 2], fov: f32, aspect: f32, depth_inverted: bool) -> Option<[[f32; 4]; 4]> {
    let near = planes[0].min(planes[1]);
    let far = planes[0].max(planes[1]);
    if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
        return None;
    }
    let sx = 1.0 / ((fov / 2.0).tan() * aspect);
    let sy = 1.0 / (fov / 2.0).tan();
    let (a, b) = if depth_inverted {
        (near / (far - near), near * far / (far - near))
    } else {
        (far / (near - far), near * far / (near - far))
    };
    Some([[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]])
}

/// The title's reactive or composition mask as the guides' conversion
/// reads it (`crate::rr::RrMasks`): a plain 2D texture of the render size
/// or more, of one channel, with the view's format; none otherwise.
fn rr_mask_format(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    render: [u32; 2],
) -> Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        || desc.Width < u64::from(render[0])
        || desc.Height < render[1]
    {
        return None;
    }
    match desc.Format {
        DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UNORM => Some(DXGI_FORMAT_R8_UNORM),
        DXGI_FORMAT_R16_UNORM | DXGI_FORMAT_R16_FLOAT | DXGI_FORMAT_R32_FLOAT => Some(desc.Format),
        _ => None,
    }
}

/// A title resource's host copy, made readable as a draw's shader view is
/// (`draw.rs` `readable`): the title hands its upscaler inputs in a layout
/// shaders read them in.
fn input(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    input_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`input`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn input_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    if resource.is_null() {
        return None;
    }
    let aliased = crate::resource::alias_of(resource).is_some_and(|source| crate::texture::alias(list, resource, source));
    #[cfg(feature = "diagnostics")]
    if !aliased
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = aliased;
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
    crate::resource::host_resource(resource)
}

/// The output's host copy: the title hands its upscaler an output in the
/// unordered access layout.
fn output(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    output_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`output`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn output_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

/// What the card's time in the feature's making and evaluation goes under
/// (`crate::cardzones`).
pub(crate) const CARD_UPSCALING: &str = "layer: DLSS upscaling";

/// A title mask moved to the compute read state for Ray Reconstruction and
/// the SR evaluation after it, moved back to the state the title stated it
/// in when this goes: no way out of the dispatch skips the move back.
struct Moved<'a> {
    list: &'a crate::host::HostList,
    title: usize,
    from: u32,
    to: u32,
}

impl<'a> Moved<'a> {
    /// `title`, stated by the title in the FidelityFX state `stated`, moved
    /// where compute shaders read it; none where it is there already.
    fn readable(list: &'a crate::host::HostList, title: usize, stated: u32) -> Option<Moved<'a>> {
        (stated & crate::ffx::STATE_COMPUTE_READ == 0).then(|| {
            let from = crate::fsr::legacy_state(stated);
            let to = crate::fsr::legacy_state(crate::ffx::STATE_COMPUTE_READ);
            crate::barriers::title_transition(list, title, u32::MAX, from, to);
            Moved { list, title, from, to }
        })
    }
}

impl Drop for Moved<'_> {
    fn drop(&mut self) {
        crate::barriers::title_transition(self.list, self.title, u32::MAX, self.to, self.from);
    }
}

/// Whether a title texture stated in the FidelityFX `state` can be moved to
/// a read state and back: the reads (shader, copy source) together, or one
/// other state alone; its legacy state then (vodka v0.9.0-rc.3
/// `ffx::texture_legacy_state`).
fn known_texture_state(state: u32) -> Option<u32> {
    const COPY_SOURCE: u32 = 1 << 4;
    const READS: u32 = crate::ffx::STATE_PIXEL_COMPUTE_READ | COPY_SOURCE;
    const SINGLE: u32 = (1 << 0) | crate::ffx::STATE_UNORDERED_ACCESS | (1 << 5) | (1 << 8) | (1 << 9);
    let readable = state != 0 && state & !READS == 0;
    (readable || (state.is_power_of_two() && state & SINGLE != 0)).then(|| crate::fsr::legacy_state(state))
}

/// `LARP_DLSS_MASK_COMBINE`: Ray Reconstruction's reactive mask takes the
/// title's transparency and composition mask (its glass) with its reactive
/// mask, combined by the guides' conversion (vodka v0.9.0-rc.3; on unless
/// `0` or `off`; read once).
fn combine_rr_masks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::enabled_by_default("LARP_DLSS_MASK_COMBINE"))
}

/// The masks the conversion combines, as views made by `view`: the title's
/// reactive mask where it names one, and its glass. None (the conversion
/// then reads the colour's highlights alone) where there is no readable
/// glass, or the reactive mask named cannot be read: NGX then gets the
/// title's reactive mask as it is.
fn rr_mask_pair<T, U>(reactive: Option<T>, glass: Option<T>, view: impl Fn(T) -> Option<U>) -> Option<[Option<U>; 2]> {
    let glass = view(glass?)?;
    let title = match reactive {
        Some(texture) => Some(view(texture)?),
        None => None,
    };
    Some([title, Some(glass)])
}

/// The reactive mask NGX's Ray Reconstruction is given: the conversion's
/// where it combined the title's masks, else the title's own, else the
/// conversion's from the colour's highlights (vodka v0.9.0-rc.3).
fn rr_reactive<T>(combined: bool, title: Option<T>, converted: Option<T>) -> Option<T> {
    if combined { converted.or(title) } else { title.or(converted) }
}

/// `ffxDispatch(context, description)`: on an FSR context the runtime's
/// dispatch ([`crate::fsr::dispatch`]), else DLSS evaluated where the
/// title's list stands.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    let title_list = read::<usize>(desc, 0x10) as This;
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    // The title's reactive mask, with its description and the state the
    // title states it in ([`Mask`]).
    let reactive: crate::ffx::Resource = read(desc, REACTIVE);
    let composition: crate::ffx::Resource = read(desc, COMPOSITION);
    let mut jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    if ctx.fsr.is_none() && NGX.get().is_some_and(|ngx| ngx.negate_jitter) {
        jitter = [-jitter[0], -jitter[1]];
    }
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let frame_ms: f32 = read(desc, 0x190);
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once)");
        }
    }
    for (i, v) in render.iter().chain(&upscale).enumerate() {
        SIZES[i].store(*v, Relaxed);
    }
    if upscale[0] > 0 && render[0] > 0 {
        crate::mip_bias::set_scale(Some(render[0] as f32 / upscale[0] as f32));
    }
    // Whether the title already biases its samplers for the render scale
    // (`crate::mip_bias`), and how often it named a reactive mask.
    if a_minute_after_the_first_dispatch() {
        tracing::info!("{}", crate::mip_bias::title_bias_line(render[0], upscale[0]));
        crate::mip_bias::summarise_now();
        crate::aniso::summarise_now();
        if let Some(line) = mask_counts_line() {
            tracing::info!("{line}");
        }
    }
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                render = format_args!("{}x{}", render[0], render[1]),
                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                jitter = format_args!("{} {}", jitter[0], jitter[1]),
                motion_scale = format_args!("{} {}", scale[0], scale[1]),
                frame_ms,
                pre_exposure,
                reset,
                exposure_given = !exposure.is_null(),
                upscaler = if ctx.fsr.is_some() { "FSR" } else { "DLSS" },
                "upscaler: the title's first upscaler dispatch"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [pre_exposure.is_finite() && pre_exposure > 0.0, frame_ms.is_finite() && frame_ms > 0.0],
        },
        pre_exposure,
        frame_ms,
    );
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list);
    }
    let Some(ngx) = NGX.get() else { return FFX_ERROR };
    crate::live::poll();
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    let mut code = FFX_ERROR;
    let mut ran = false;
    let (title_color, title_depth, title_vectors) = (color, depth, vectors);
    let camera_record = crate::dlssfg::camera_record();
    // (The view constants it is told apart by are noted for Ray Reconstruction.)
    let picture_camera =
        if crate::rr::ready() { crate::framecamera::of_dispatch(camera_record, jitter, render) } else { None };
    if crate::rr::asked() {
        // A camera cut: the G-buffer, hit distance and camera of the frames
        // before it are not this picture's.
        if reset {
            crate::rr::gbuffer::camera_cut(crate::queue::presented() + 1);
        }
        if crate::rr::report_now() {
            tracing::info!("{}", crate::rr::counts_line());
        }
        // Given up: its feature and guides go (each list that used them
        // holds its own share until it has run).
        if !crate::rr::ready() {
            let feature = ctx.rr_feature.lock().unwrap_or_else(|e| e.into_inner()).take();
            drop(feature);
            crate::rr::release_guides();
        }
    }
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let found = (input(list, color), input(list, depth), input(list, vectors), output(list, out));
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = input(list, exposure);
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        // The title's transparency and composition mask, counted, and said
        // once with its shape and state at the first dispatch that names one.
        let composition_given = !composition.resource.is_null();
        COMPOSITION_GIVEN.fetch_add(u64::from(composition_given), Relaxed);
        if composition_given {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                let d = composition.description;
                let host = crate::resource::host_resource(composition.resource as This)
                    // SAFETY: a live host texture.
                    .map(|r| unsafe { r.GetDesc() });
                tracing::info!(
                    title_format = d.format,
                    title_size = format_args!("{}x{}", d.width, d.height),
                    title_state = format_args!("{:#x}", composition.state),
                    host = %host.map_or("none".to_owned(), |h| format!("{:?} {}x{}", h.Format, h.Width, h.Height)),
                    reactive_given = !reactive.resource.is_null(),
                    passed = reactive.resource.is_null() && composition_wanted(),
                    "DLSS: the title's transparency and composition mask (FidelityFX dispatch +0x108) at the first \
                     dispatch that names one; LARP_DLSS_COMPOSITION=1 passes it where no reactive mask is named (said once)"
                );
            }
        }
        MASK_GIVEN.fetch_add(u64::from(!reactive.resource.is_null()), Relaxed);
        // The mask DLSS is handed: the reactive mask, or where the title
        // names none and `LARP_DLSS_COMPOSITION` asks, the transparency and
        // composition mask in its place (the same moves and checks).
        let from_composition = reactive.resource.is_null() && composition_given && composition_wanted();
        let reactive = if from_composition { composition } else { reactive };
        // The title's reactive mask: its host copy is looked at (made, if it
        // is not there) only with the switch on.
        let mask_title = reactive.resource as This;
        let mask_host = (reactive_wanted() && !mask_title.is_null())
            .then(|| crate::resource::host_resource(mask_title))
            .flatten()
            // SAFETY: a live host texture.
            .map(|r| unsafe { r.GetDesc() });
        let mask = mask_use(
            reactive_wanted(),
            MASK_REFUSED.load(Relaxed),
            !mask_title.is_null(),
            mask_host.map(|d| (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D, d.Width, d.Height)),
            render,
            reactive.state,
        );
        MASK_DISPATCHES.fetch_add(1, Relaxed);
        {
            // Said at the first DLSS dispatch and, where that one named no
            // mask (a menu's), again at the first that names one: 1 said
            // without a mask, 2 with.
            static SAID: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
            let step = if mask_title.is_null() { 1 } else { 2 };
            if SAID.fetch_max(step, Relaxed) < step {
                let d = reactive.description;
                tracing::info!(
                    given = !mask_title.is_null(),
                    title_format = d.format,
                    title_size = format_args!("{}x{}", d.width, d.height),
                    title_state = format_args!("{:#x}", reactive.state),
                    host = %mask_host.map_or("none looked at".to_owned(), |h| format!("{:?} {}x{}", h.Format, h.Width, h.Height)),
                    render = format_args!("{}x{}", render[0], render[1]),
                    decision = ?mask,
                    "DLSS: the title's reactive mask (FidelityFX dispatch +0xD8) at the first DLSS dispatch, or the \
                     first that names one, for DLSS.Input.Bias.Current.Color.Mask (LARP_DLSS_REACTIVE=0 leaves it \
                     out; said at most twice)"
                );
            }
        }
        let raw = list.list.as_raw();
        let wanted_render = [ctx.max_render[0].max(render[0]), ctx.max_render[1].max(render[1])];
        // Ray Reconstruction first, where it is asked and can take this
        // dispatch (`crate::rr`); SR below otherwise, as without it. The
        // title's reactive mask is made readable once for both and moved
        // back when the dispatch is done (`Moved`).
        let mut mask_moved = None;
        let rr_auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
        // A feature NGX refused for this very ask is not asked again, and
        // the guides are not converted for nothing.
        let rr_ready = crate::rr::ready();
        let rr_refused = rr_ready
            && crate::rr::packed_guides().is_some_and(|packed| {
                *ctx.rr_refused.lock().unwrap_or_else(|e| e.into_inner())
                    == Some((wanted_render, upscale, rr_auto_exposure, packed))
            });
        if rr_refused {
            crate::rr::creation_failed();
        }
        if rr_ready && !rr_refused {
            if let Mask::Pass { moved: true } = mask {
                mask_moved = Moved::readable(list, mask_title as usize, reactive.state);
            }
            let auto_exposure = rr_auto_exposure;
            let title_mask = match mask {
                Mask::Pass { .. } => input_resource(list, mask_title),
                _ => None,
            };
            // The colour feeds the conversion's own reactive mask, where the
            // title's masks go to DLSS at all.
            let color_res = (mask != Mask::Off).then(|| crate::resource::host_resource(title_color)).flatten();
            // The title's glass, combined with its reactive mask where both
            // are readable: made readable for the conversion only. Not where
            // it is a format alias (its host copy is the alias's copy, in no
            // state the title states) or in a state the move back could not
            // restore.
            let glass_title = composition.resource as This;
            let glass_wanted = mask != Mask::Off
                && combine_rr_masks()
                && !glass_title.is_null()
                && glass_title != mask_title
                && known_texture_state(composition.state).is_some()
                && crate::resource::alias_of(glass_title).is_none()
                && crate::resource::host_resource(glass_title).is_some();
            let glass_moved = glass_wanted.then(|| Moved::readable(list, glass_title as usize, composition.state)).flatten();
            let glass = glass_wanted.then(|| input_resource(list, glass_title)).flatten();
            let masks = rr_mask_pair(title_mask, glass, |texture| {
                // SAFETY: a live host texture.
                let format = rr_mask_format(&unsafe { texture.GetDesc() }, render)?;
                Some((texture.clone(), format))
            });
            let combined = masks.is_some();
            // The scene's depth, for the water: made readable above. A compute queue's
            // list could meet the graphics queue's water on the card.
            let depth_res = crate::list::on_graphics(title_list).then(|| crate::resource::host_resource(title_depth)).flatten();
            let view = picture_camera
                .filter(|camera| {
                    let planes = [read(desc, 0x19C), read(desc, 0x1A0)];
                    crate::dlssfg::is_of_dispatch(camera, planes, read(desc, 0x1A4), ctx.flags & FFX_DEPTH_INVERTED != 0)
                })
                .map(|camera| crate::rr::View::of_camera(&camera));
            let guides =
                crate::rr::gather(list, render, ctx.flags, color_res, &masks.unwrap_or_default(), depth_res, view);
            // Only the conversion reads the glass.
            drop(glass_moved);
            if let Some(guides) = guides {
                let asked = (wanted_render, upscale, auto_exposure, guides.packed);
                let mut made_here = false;
                let (feature, old) = {
                    let mut slot = ctx.rr_feature.lock().unwrap_or_else(|e| e.into_inner());
                    let fits = slot.as_ref().is_some_and(|f| {
                        f.output == upscale
                            && render[0] <= f.render[0]
                            && render[1] <= f.render[1]
                            && (f.auto_exposure || !auto_exposure)
                            && f.rr_packed == Some(guides.packed)
                            && f.preset == crate::rr::preset()
                    });
                    let mut refused = ctx.rr_refused.lock().unwrap_or_else(|e| e.into_inner());
                    if fits {
                        (slot.clone(), None)
                    } else if *refused == Some(asked) {
                        (None, slot.take())
                    } else {
                        made_here = true;
                        crate::cardzones::own(list, CARD_UPSCALING);
                        let made = {
                            let _held = lock();
                            make_feature(
                                ngx,
                                ctx.flags,
                                raw,
                                wanted_render,
                                upscale,
                                auto_exposure,
                                crate::rr::preset(),
                                Some(guides.packed),
                            )
                        };
                        *refused = made.is_none().then_some(asked);
                        let feature = made.map(Arc::new);
                        let old = std::mem::replace(&mut *slot, feature.clone());
                        (feature, old)
                    }
                };
                // The context's share of a feature replaced goes outside the lock.
                drop(old);
                match feature {
                    None => {
                        if made_here || guides.converted {
                            // The conversion's or NGX's heaps, root signature
                            // and pipeline: the title's next draw sets its own.
                            state.after_foreign(list);
                        }
                        crate::rr::creation_failed();
                    }
                    Some(feature) => {
                        crate::cardzones::own(list, "layer: upscaler (DLSS Ray Reconstruction)");
                        let sharpened = crate::sharpen::prepare(out, ctx.flags & FFX_HDR != 0);
                        let dlss_out = match &sharpened {
                            Some(p) => {
                                list.keep(p.target());
                                p.target().as_raw()
                            }
                            None => out,
                        };
                        let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
                        let planes = [read(desc, 0x19C), read(desc, 0x1A0)];
                        let fov: f32 = read(desc, 0x1A4);
                        let world_to_view = guides.view.map(|v| v.world_to_view);
                        let view_to_clip = view_to_clip(
                            planes,
                            fov,
                            render[0] as f32 / render[1].max(1) as f32,
                            ctx.flags & FFX_DEPTH_INVERTED != 0,
                        );
                        let reactive_in = rr_reactive(
                            combined,
                            title_mask.map(ID3D12Resource::as_raw),
                            guides.reactive.as_ref().map(ID3D12Resource::as_raw),
                        );
                        let raw_of = |r: &Option<ID3D12Resource>| r.as_ref().map_or(std::ptr::null_mut(), ID3D12Resource::as_raw);
                        crate::cardzones::own(list, CARD_UPSCALING);
                        let (result, rr_reset) = {
                            let _held = lock();
                            let reset = feature.history.needs_reset(dispatch, reset);
                            map.set_resource(c"Color", color);
                            map.set_resource(c"Output", dlss_out);
                            map.set_resource(c"Depth", depth);
                            map.set_resource(c"MotionVectors", vectors);
                            map.set_resource(c"ExposureTexture", exposure.unwrap_or(std::ptr::null_mut()));
                            map.set_resource(c"DLSS.Input.DiffuseAlbedo", guides.albedo.as_raw());
                            map.set_resource(c"DLSS.Input.SpecularAlbedo", guides.specular.as_raw());
                            map.set_resource(c"GBuffer.Normals", guides.normals.as_raw());
                            map.set_resource(c"GBuffer.Roughness", raw_of(&guides.roughness));
                            map.set_resource(c"DLSSD.SpecularHitDistance", raw_of(&guides.hit));
                            map.set_resource(c"GBuffer.SpecularMvec", raw_of(&guides.specular_mv));
                            if mask != Mask::Off {
                                map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", reactive_in.unwrap_or(std::ptr::null_mut()));
                            }
                            // The map keeps the pointers; both matrices live until NGX returns.
                            map.set_pointer(
                                c"WorldToViewMatrix",
                                world_to_view.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()),
                            );
                            map.set_pointer(
                                c"ViewToClipMatrix",
                                view_to_clip.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()),
                            );
                            map.set_f32(c"Jitter.Offset.X", jitter[0]);
                            map.set_f32(c"Jitter.Offset.Y", jitter[1]);
                            map.set_f32(c"MV.Scale.X", if scale[0] == 0.0 { 1.0 } else { scale[0] });
                            map.set_f32(c"MV.Scale.Y", if scale[1] == 0.0 { 1.0 } else { scale[1] });
                            map.set_i32(c"Reset", i32::from(reset));
                            map.set_f32(c"Sharpness", 0.0);
                            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
                            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
                            map.set_f32(
                                c"DLSS.Pre.Exposure",
                                if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 },
                            );
                            map.set_f32(c"DLSS.Exposure.Scale", 1.0);
                            map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
                            // SAFETY: an open host list, a live feature, its map and guides the list keeps.
                            let result =
                                unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) };
                            feature.history.evaluated(dispatch, result);
                            // Nothing of ours is pointed at once NGX has returned.
                            map.set_pointer(c"WorldToViewMatrix", std::ptr::null());
                            map.set_pointer(c"ViewToClipMatrix", std::ptr::null());
                            (result, reset)
                        };
                        // NGX left the list in a state of its own.
                        state.after_foreign(list);
                        // The list's run needs the feature and the guides.
                        list.hold(Box::new(feature));
                        if succeeded(result) {
                            drop(mask_moved);
                            crate::rr::took(true);
                            crate::rr::eval_succeeded();
                            EVALUATED.fetch_add(1, Relaxed);
                            RESETS.fetch_add(u64::from(rr_reset), Relaxed);
                            code = FFX_OK;
                            if let Some(prepared) = sharpened {
                                crate::sharpen::record(list, state, prepared);
                            }
                            crate::dlssfg::dispatched(
                                list,
                                title_list,
                                &crate::dlssfg::Dispatched {
                                    depth: title_depth,
                                    vectors: title_vectors,
                                    render,
                                    upscale,
                                    vectors_scale: scale,
                                    jitter,
                                    reset: rr_reset,
                                    planes,
                                    fov,
                                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                                    camera: picture_camera.or(camera_record),
                                },
                            );
                            crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
                            return;
                        }
                        crate::rr::eval_failed(result);
                    }
                }
            }
        }
        // The feature for these sizes, made on this list if it is not yet.
        // NGX's creation records into the list (`make_feature`), failed or
        // not: the list's state is NGX's from then on.
        let mut made_here = false;
        let (feature, old) = {
            let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
            // With no exposure texture the feature finds the exposure.
            let auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
            // The rain preset while it rains, until a feature made with it
            // fails: NGX's own from then on in the run.
            let preset = if RAIN_REFUSED.load(Relaxed) { ngx.preset } else { preset_now(ngx) };
            let fits = slot.as_ref().is_some_and(|f| {
                f.output == upscale
                    && render[0] <= f.render[0]
                    && render[1] <= f.render[1]
                    && (f.auto_exposure || !auto_exposure)
                    && f.preset == preset
            });
            let asked = (wanted_render, upscale, auto_exposure, preset);
            let mut refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
            if fits {
                (slot.clone(), None)
            } else if *refused == Some(asked) {
                (None, slot.take())
            } else {
                made_here = true;
                crate::cardzones::own(list, CARD_UPSCALING);
                let made = {
                    let _held = lock();
                    make_feature(ngx, ctx.flags, raw, wanted_render, upscale, auto_exposure, preset, None)
                };
                if made.is_none() && preset != ngx.preset && !RAIN_REFUSED.swap(true, Relaxed) {
                    tracing::warn!(
                        preset = preset_name(preset),
                        "DLSS: a feature with the rain preset was refused; NGX's own preset is taken for the rest of the run"
                    );
                }
                *refused = made.is_none().then_some(asked);
                let feature = made.map(Arc::new);
                let old = std::mem::replace(&mut *slot, feature.clone());
                (feature, old)
            }
        };
        // The context's share of a feature replaced goes outside the lock.
        drop(old);
        let Some(feature) = feature else {
            if made_here {
                // A failed creation may have set heaps, a root signature or
                // a pipeline of NGX's: the title's next draw sets its own.
                state.after_foreign(list);
                crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
            }
            return;
        };
        crate::cardzones::own(list, "layer: upscaler (DLSS)");
        // Where the picture is sharpened, DLSS writes a texture of ours and
        // NIS writes from it into the output, with no copy (`crate::sharpen`).
        let sharpened = crate::sharpen::prepare(out, ctx.flags & FFX_HDR != 0);
        let dlss_out = match &sharpened {
            Some(p) => {
                // Written by this list's evaluation, whatever comes of it.
                list.keep(p.target());
                p.target().as_raw()
            }
            None => out,
        };
        // The mask readable for the evaluation where the title states it
        // otherwise, as `crate::fsr` moves it, and back right after: no
        // return between the two (moved already, where Ray Reconstruction
        // was tried: `mask_moved` moves it back).
        let moved = match mask {
            Mask::Pass { moved: true } if mask_moved.is_none() => {
                let from = crate::fsr::legacy_state(reactive.state);
                let to = crate::fsr::legacy_state(crate::ffx::STATE_COMPUTE_READ);
                crate::barriers::title_transition(list, mask_title as usize, u32::MAX, from, to);
                Some((from, to))
            }
            _ => None,
        };
        let mask_input = match mask {
            Mask::Pass { .. } => input(list, mask_title),
            _ => None,
        };
        let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
        crate::cardzones::own(list, CARD_UPSCALING);
        let (result, reset) = {
            let _held = lock();
            if feature.history.skipped(dispatch) && !reset {
                // Said for the first few: a release build counts resets nowhere else.
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Relaxed) < 3 {
                    tracing::info!(
                        dispatch,
                        "DLSS: history restarted, the upscaler did not get the dispatch before this one (said 3 times at most)"
                    );
                }
            }
            let reset = feature.history.needs_reset(dispatch, reset);
            map.set_resource(c"Color", color);
            map.set_resource(c"Output", dlss_out);
            map.set_resource(c"Depth", depth);
            map.set_resource(c"MotionVectors", vectors);
            map.set_resource(c"ExposureTexture", exposure.unwrap_or(std::ptr::null_mut()));
            // Set at every evaluation while the switch is on, null included:
            // the feature's map keeps what it was last given.
            if mask != Mask::Off {
                map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", mask_input.unwrap_or(std::ptr::null_mut()));
            }
            map.set_f32(c"Jitter.Offset.X", jitter[0]);
            map.set_f32(c"Jitter.Offset.Y", jitter[1]);
            map.set_f32(c"MV.Scale.X", if scale[0] == 0.0 { 1.0 } else { scale[0] });
            map.set_f32(c"MV.Scale.Y", if scale[1] == 0.0 { 1.0 } else { scale[1] });
            map.set_i32(c"Reset", i32::from(reset));
            map.set_f32(c"Sharpness", 0.0);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
            map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
            // (not finite or not above 0, never seen in a log: 1, as for the 0 the title gives
            // when it has none, so DLSS is not handed a value it cannot divide by; vodka PR #151)
            map.set_f32(
                c"DLSS.Pre.Exposure",
                if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 },
            );
            map.set_f32(c"DLSS.Exposure.Scale", 1.0);
            map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
            // SAFETY: an open host list, a live feature and its map.
            let result = unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) };
            feature.history.evaluated(dispatch, result);
            (result, reset)
        };
        if let Some((from, to)) = moved {
            crate::barriers::title_transition(list, mask_title as usize, u32::MAX, to, from);
        }
        drop(mask_moved);
        if mask_input.is_some() {
            if succeeded(result) {
                MASK_PASSED.fetch_add(1, Relaxed);
                COMPOSITION_PASSED.fetch_add(u64::from(from_composition), Relaxed);
            } else if !MASK_REFUSED.swap(true, Relaxed) {
                tracing::warn!(
                    result = %result_text(result),
                    "DLSS: an evaluation with the title's reactive mask failed; the mask is not passed again in this run"
                );
            }
        }
        // NGX left the list in a state of its own.
        state.after_foreign(list);
        // The list's run needs the feature: released only after it.
        list.hold(Box::new(feature));
        if succeeded(result) {
            if crate::rr::asked() {
                crate::rr::took(false);
            }
            EVALUATED.fetch_add(1, Relaxed);
            RESETS.fetch_add(u64::from(reset), Relaxed);
            code = FFX_OK;
            if let Some(prepared) = sharpened {
                crate::sharpen::record(list, state, prepared);
            }
            // The frame's depth, motion vectors and camera, for the frame
            // generated at its present.
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth: title_depth,
                    vectors: title_vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                    camera: picture_camera.or(camera_record),
                },
            );
        } else {
            once_failed("evaluating", result);
        }
        crate::cardzones::own(list, crate::cardzones::AFTER_UPSCALER);
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::{Ahead, AheadJob, History, Slot, ahead_asked, parse_negate_jitter, parse_preset};

    #[test]
    fn what_the_world_asks_for_is_made_ahead_one_at_a_time() {
        let (rr, sr) = (Slot::default(), Slot::default());
        let ahead = || Ahead {
            flags: 0x29,
            render: [1280, 720],
            output: [1920, 1080],
            rr: Some(std::sync::Arc::downgrade(&rr)),
            sr: Some(std::sync::Arc::downgrade(&sr)),
            generation: true,
        };
        let what = |job: Option<AheadJob>| match job {
            Some(AheadJob::Upscaler(u)) => match u.rr_packed {
                Some(true) => "ray reconstruction, packed",
                Some(false) => "ray reconstruction",
                None => "super resolution",
            },
            Some(AheadJob::Generation([1280, 720])) => "generation",
            Some(AheadJob::Generation(_)) => "generation, another size",
            None => "nothing",
        };
        let all = |mut a: Ahead, packed| -> Vec<&str> { (0..5).map(|_| what(a.next(packed))).collect() };
        assert_eq!(all(ahead(), Some(true)), ["ray reconstruction, packed", "super resolution", "generation", "nothing", "nothing"]);
        assert_eq!(all(ahead(), None), ["super resolution", "generation", "nothing", "nothing", "nothing"]);
        // The title destroyed the context: only what is not the context's.
        let gone = ahead();
        drop((rr, sr));
        assert_eq!(all(gone, Some(true)), ["generation", "nothing", "nothing", "nothing", "nothing"]);
    }

    #[test]
    fn it_is_made_ahead_unless_told() {
        assert!(ahead_asked(None));
        assert!(ahead_asked(Some("1")));
        assert!(!ahead_asked(Some(" 0 ")));
    }

    const NGX_SUCCESS: u32 = 1;
    const NGX_FAIL: u32 = 0xBAD0_0000;

    #[test]
    fn negate_jitter_flag_trims_environment_whitespace() {
        assert!(parse_negate_jitter(Some("negate")));
        assert!(parse_negate_jitter(Some(" negate \r\n")));
        assert!(!parse_negate_jitter(None));
        assert!(!parse_negate_jitter(Some("")));
        assert!(!parse_negate_jitter(Some("on")));
        assert!(!parse_negate_jitter(Some("negated")));
    }

    #[test]
    fn negate_jitter_word_ignores_case() {
        assert!(parse_negate_jitter(Some("NEGATE")));
        assert!(parse_negate_jitter(Some(" Negate\r")));
    }

    #[test]
    fn a_missed_dispatch_resets_history_once() {
        let history = History::default();
        assert!(history.needs_reset(1, false));
        history.evaluated(1, NGX_SUCCESS);
        assert!(!history.needs_reset(2, false));
        // Dispatch 2 has no host list or input, so NGX never sees it.
        assert!(history.needs_reset(3, false));
        history.evaluated(3, NGX_SUCCESS);
        assert!(!history.needs_reset(4, false));
    }

    #[test]
    fn a_failed_camera_cut_is_retried_on_the_next_evaluation() {
        let history = History::default();
        history.evaluated(1, NGX_SUCCESS);
        assert!(history.needs_reset(2, true));
        history.evaluated(2, NGX_FAIL);
        assert!(history.needs_reset(3, false));
        history.evaluated(3, NGX_FAIL);
        assert!(history.needs_reset(4, false));
        history.evaluated(4, NGX_SUCCESS);
        assert!(!history.needs_reset(5, false));
        assert!(History::default().needs_reset(5, false));
    }

    #[test]
    fn only_a_history_a_dispatch_does_not_follow_counts_as_skipped() {
        let history = History::default();
        // A new feature and one whose evaluation failed have no history to skip from.
        assert!(!history.skipped(1));
        history.evaluated(1, NGX_SUCCESS);
        assert!(!history.skipped(2));
        assert!(history.skipped(3));
        history.evaluated(3, NGX_FAIL);
        assert!(!history.skipped(4));
    }

    #[test]
    fn the_dlss_preset_is_a_letter_or_a_number_ngx_knows_else_refused() {
        // Unset or blank: M, nothing to say.
        for value in [None, Some(""), Some("  "), Some("\t")] {
            assert_eq!(parse_preset(value), Ok(13), "{value:?}");
        }
        assert_eq!(parse_preset(Some("L")), Ok(12));
        assert_eq!(parse_preset(Some(" k ")), Ok(11));
        assert_eq!(parse_preset(Some("13")), Ok(13));
        assert_eq!(parse_preset(Some("0")), Ok(0));
        assert_eq!(parse_preset(Some("15")), Ok(15));
        // Refused, with the trimmed value for the warning: the caller asks M.
        assert_eq!(parse_preset(Some("Z")), Err("Z"));
        assert_eq!(parse_preset(Some(" z ")), Err("z"));
        assert_eq!(parse_preset(Some("KL")), Err("KL"));
        assert_eq!(parse_preset(Some("16")), Err("16"));
        assert_eq!(parse_preset(Some("99")), Err("99"));
        assert_eq!(parse_preset(Some("-1")), Err("-1"));
        assert_eq!(parse_preset(Some("1.5")), Err("1.5"));
    }

    /// The ratio `LARP_MIP_BIAS=auto` starts from before the first dispatch:
    /// DLSS's only, the scale asked (provisional) or the one measured on
    /// the title's grid.
    #[test]
    fn the_mip_scale_before_the_first_dispatch_is_dlsss() {
        use super::{DLSS, FSR, OWN, UPSCALER_SHIFT, dlss_mip_scale};
        let selected = |upscaler: u32, scale: f32| u64::from(scale.to_bits()) | u64::from(upscaler) << UPSCALER_SHIFT;
        assert_eq!(dlss_mip_scale(selected(DLSS, 2.0 / 3.0), None), Some(2.0 / 3.0));
        // 1920 at 0.58 is 1113.6, 70 lines of 16 = 1120 on the grid.
        assert_eq!(dlss_mip_scale(selected(DLSS, 0.58), Some(1120.0 / 1920.0)), Some(1120.0 / 1920.0));
        assert_eq!(dlss_mip_scale(selected(FSR, 0.5), None), None);
        assert_eq!(dlss_mip_scale(selected(OWN, 0.5), Some(0.5)), None);
        assert_eq!(dlss_mip_scale(selected(DLSS, 0.0), None), None);
        assert_eq!(dlss_mip_scale(selected(DLSS, f32::NAN), None), None);
        assert_eq!(dlss_mip_scale(selected(DLSS, 0.5), Some(-1.0)), None);
    }

    /// What an evaluation does with the title's reactive mask.
    #[test]
    fn the_reactive_mask_is_passed_readable_or_left_out() {
        use super::{Mask, NoMask, mask_use};
        const COMMON: u32 = 1 << 0;
        const UNORDERED: u32 = 1 << 1;
        const COMPUTE_READ: u32 = 1 << 2;
        const PIXEL_COMPUTE_READ: u32 = (1 << 3) | (1 << 2);
        const RENDER_TARGET: u32 = 1 << 8;
        let render = [1280, 720];
        let at = Some((true, 1280, 720));
        // The switch off: never set, whatever the title gave.
        for host in [None, at] {
            for given in [false, true] {
                assert_eq!(mask_use(false, false, given, host, render, RENDER_TARGET), Mask::Off);
            }
        }
        assert_eq!(mask_use(true, false, false, None, render, 0), Mask::Null(NoMask::NotGiven));
        assert_eq!(mask_use(true, true, false, at, render, 0), Mask::Null(NoMask::NotGiven));
        assert_eq!(mask_use(true, true, true, at, render, COMPUTE_READ), Mask::Null(NoMask::Refused));
        assert_eq!(mask_use(true, false, true, None, render, COMPUTE_READ), Mask::Null(NoMask::NoHostCopy));
        assert_eq!(
            mask_use(true, false, true, Some((false, 1280, 720)), render, COMPUTE_READ),
            Mask::Null(NoMask::NotTexture2D)
        );
        // Smaller than the render size on either side.
        for host in [(true, 1279, 720), (true, 1280, 719), (true, 640, 360)] {
            assert_eq!(mask_use(true, false, true, Some(host), render, COMPUTE_READ), Mask::Null(NoMask::TooSmall));
        }
        // As large or larger: passed; moved unless stated readable by compute.
        for host in [(true, 1280, 720), (true, 1920, 1080)] {
            let pass = |stated| mask_use(true, false, true, Some(host), render, stated);
            assert_eq!(pass(COMPUTE_READ), Mask::Pass { moved: false });
            assert_eq!(pass(PIXEL_COMPUTE_READ), Mask::Pass { moved: false });
            assert_eq!(pass(UNORDERED | COMPUTE_READ), Mask::Pass { moved: false });
            assert_eq!(pass(RENDER_TARGET), Mask::Pass { moved: true });
            assert_eq!(pass(UNORDERED), Mask::Pass { moved: true });
            assert_eq!(pass(COMMON), Mask::Pass { moved: true });
            assert_eq!(pass(0), Mask::Pass { moved: true });
        }
        // The legacy states of the move (d3d12.h): render target 0x4,
        // unordered access 0x8, non-pixel shader resource 0x40, common 0.
        let legacy = crate::fsr::legacy_state;
        assert_eq!(
            [legacy(RENDER_TARGET), legacy(UNORDERED), legacy(COMPUTE_READ), legacy(COMMON)],
            [0x4, 0x8, 0x40, 0]
        );
    }
}

/// The report's line (diagnostics builds): what was counted since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if NGX.get().is_none() && !crate::fsr::ready(crate::ffx::Library::Amd) && !crate::fsr::ready(crate::ffx::Library::Ditto) {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let jitter = JITTER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let jitter = jitter.map_or("none".to_owned(), |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]));
    let s: Vec<u32> = SIZES.iter().map(|v| v.load(Relaxed)).collect();
    let pre = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let pre = pre.map_or("none".to_owned(), |(p, bad)| format!("{}..{}, {bad} not finite", p[0], p[1]));
    let fsr = crate::fsr::report(frames);
    tracing::debug!(
        "  upscaler (LARP_UPSCALER) per frame: DLSS {:.2} evaluated, {:.2} failed, {:.2} resets, {:.2} dispatches \
         with nothing recorded (no host list or resource), {:.2} without an exposure texture; {fsr}; queries {:.2} \
         phase counts, {:.2} jitters, {:.2} memory, {:.2} other; jitter passed {jitter}; pre-exposure passed {pre}; \
         last render {}x{}, output {}x{}; since the start {} DLSS features made, {} released, {} mode picks answered \
         with FidelityFX",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&NO_EXPOSURE),
        per(&QUERIES[0]),
        per(&QUERIES[1]),
        per(&QUERIES[2]),
        per(&QUERIES[3]),
        s[0],
        s[1],
        s[2],
        s[3],
        CREATED.load(Relaxed),
        RELEASED.load(Relaxed),
        FORCED.load(Relaxed),
    );
}

#[cfg(test)]
mod rr_tests {
    use super::{known_texture_state, rr_mask_format, rr_mask_pair, rr_reactive, rr_status, view_to_clip};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    /// `[x, y, z, 1] * m` (row vectors), then divided by w.
    fn project(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
        let v = [p[0], p[1], p[2], 1.0];
        let c: [f32; 4] = std::array::from_fn(|j| (0..4).map(|i| v[i] * m[i][j]).sum());
        [c[0] / c[3], c[1] / c[3], c[2] / c[3]]
    }

    #[test]
    fn view_to_clip_puts_near_and_far_at_the_depths_of_each_convention() {
        let (near, far) = (0.5f32, 2000.0f32);
        let fov = std::f32::consts::FRAC_PI_2;
        // The camera looks down -z: a point on its axis at the near plane, at the far one.
        let at_near = [0.0, 0.0, -near];
        let at_far = [0.0, 0.0, -far];
        let plain = view_to_clip([near, far], fov, 1.0, false).unwrap();
        assert!(project(&plain, at_near)[2].abs() < 1e-5);
        assert!((project(&plain, at_far)[2] - 1.0).abs() < 1e-4);
        let inverted = view_to_clip([near, far], fov, 1.0, true).unwrap();
        assert!((project(&inverted, at_near)[2] - 1.0).abs() < 1e-5);
        assert!(project(&inverted, at_far)[2].abs() < 1e-4);
        // The planes in either order.
        assert_eq!(view_to_clip([far, near], fov, 1.0, true), Some(inverted));
    }

    #[test]
    fn view_to_clip_spans_the_field_of_view() {
        // 90 degrees: a point 45 degrees off the axis is at the edge; the
        // width spans `aspect` times as much.
        let m = view_to_clip([0.1, 100.0], std::f32::consts::FRAC_PI_2, 2.0, true).unwrap();
        let edge = project(&m, [2.0, 1.0, -1.0]);
        assert!((edge[0] - 1.0).abs() < 1e-5 && (edge[1] - 1.0).abs() < 1e-5, "{edge:?}");
        assert!((m[1][1] - 1.0).abs() < 1e-6 && (m[0][0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn view_to_clip_refuses_what_makes_no_projection() {
        let fov = 1.0;
        for (planes, fov, aspect) in [
            ([0.0, 100.0], fov, 1.7),
            ([-1.0, 100.0], fov, 1.7),
            ([5.0, 5.0], fov, 1.7),
            ([0.1, f32::INFINITY], fov, 1.7),
            ([0.1, f32::NAN], fov, 1.7),
            ([0.1, 100.0], 0.0, 1.7),
            ([0.1, 100.0], 3.2, 1.7),
            ([0.1, 100.0], fov, 0.05),
            ([0.1, 100.0], fov, 11.0),
        ] {
            assert_eq!(view_to_clip(planes, fov, aspect, false), None, "{planes:?} {fov} {aspect}");
        }
    }

    #[test]
    fn rr_status_says_where_the_runtime_is_or_why_not() {
        let found = || Some(("beside larp.exe (E:\\x\\nvngx_dlssd.dll)".to_owned(), Some([310, 5, 2, 0])));
        assert_eq!(
            rr_status(Some(1), Some(1), found()).unwrap(),
            "nvngx_dlssd.dll 310.5.2.0 beside larp.exe (E:\\x\\nvngx_dlssd.dll)"
        );
        let unread = rr_status(Some(1), None, Some(("in the working folder (x)".to_owned(), None))).unwrap();
        assert!(unread.contains("version not read"), "{unread}");
        let missing = rr_status(Some(1), None, None).unwrap_err();
        assert!(missing.starts_with("NGX has Ray Reconstruction but no nvngx_dlssd.dll"), "{missing}");
        let refused = rr_status(Some(0), Some(0xBAD0_0004u32 as i32), found()).unwrap_err();
        assert!(refused.contains("SuperSamplingDenoising.Available Some(0)") && refused.contains("FeatureNotFound"), "{refused}");
        let unknown = rr_status(None, None, None).unwrap_err();
        assert!(unknown.contains("Available None") && unknown.contains("not given"), "{unknown}");
    }

    fn texture(format: DXGI_FORMAT, width: u64, height: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    #[test]
    fn a_mask_is_read_through_a_one_channel_view_of_the_render_size() {
        let render = [1280, 720];
        assert_eq!(rr_mask_format(&texture(DXGI_FORMAT_R8_TYPELESS, 1280, 720), render), Some(DXGI_FORMAT_R8_UNORM));
        assert_eq!(rr_mask_format(&texture(DXGI_FORMAT_R8_UNORM, 1920, 1080), render), Some(DXGI_FORMAT_R8_UNORM));
        for format in [DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R16_FLOAT, DXGI_FORMAT_R32_FLOAT] {
            assert_eq!(rr_mask_format(&texture(format, 1280, 720), render), Some(format));
        }
        assert_eq!(rr_mask_format(&texture(DXGI_FORMAT_R8_UINT, 1280, 720), render), None);
        assert_eq!(rr_mask_format(&texture(DXGI_FORMAT_R8G8B8A8_UNORM, 1280, 720), render), None);
        assert_eq!(rr_mask_format(&texture(DXGI_FORMAT_R8_UNORM, 1279, 720), render), None);
        assert_eq!(rr_mask_format(&texture(DXGI_FORMAT_R8_UNORM, 1280, 719), render), None);
        let array = D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..texture(DXGI_FORMAT_R8_UNORM, 1280, 720) };
        assert_eq!(rr_mask_format(&array, render), None);
        let hidden = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
            ..texture(DXGI_FORMAT_R8_UNORM, 1280, 720)
        };
        assert_eq!(rr_mask_format(&hidden, render), None);
    }

    #[test]
    fn the_masks_are_combined_only_with_readable_glass_and_a_readable_reactive_mask() {
        let view = |format: Option<DXGI_FORMAT>| format.and_then(|f| rr_mask_format(&texture(f, 1280, 720), [1280, 720]));
        let (title, glass, unreadable) =
            (Some(Some(DXGI_FORMAT_R16_FLOAT)), Some(Some(DXGI_FORMAT_R8_UNORM)), Some(Some(DXGI_FORMAT_R8_UINT)));
        assert_eq!(rr_mask_pair(title, glass, view), Some([Some(DXGI_FORMAT_R16_FLOAT), Some(DXGI_FORMAT_R8_UNORM)]));
        assert_eq!(rr_mask_pair(None, glass, view), Some([None, Some(DXGI_FORMAT_R8_UNORM)]));
        assert_eq!(rr_mask_pair(title, None, view), None, "no glass: nothing to combine");
        assert_eq!(rr_mask_pair(title, unreadable, view), None);
        assert_eq!(rr_mask_pair(unreadable, glass, view), None, "a reactive mask named is never dropped for glass");
    }

    #[test]
    fn ngx_gets_the_combined_mask_else_the_titles_else_the_highlights() {
        assert_eq!(rr_reactive(true, Some("title"), Some("converted")), Some("converted"));
        assert_eq!(rr_reactive(true, Some("title"), None), Some("title"));
        assert_eq!(rr_reactive(false, Some("title"), Some("converted")), Some("title"));
        assert_eq!(rr_reactive(false, None, Some("converted")), Some("converted"));
        assert_eq!(rr_reactive::<&str>(false, None, None), None);
    }

    #[test]
    fn only_states_the_move_back_can_restore_are_moved() {
        // D3D12's legacy states: NON_PIXEL_SHADER_RESOURCE 0x40, PIXEL_SHADER_RESOURCE 0x80,
        // COPY_SOURCE 0x800, UNORDERED_ACCESS 0x8, RENDER_TARGET 0x4, COMMON 0.
        let (common, unordered, compute, pixel, copy_source, render_target, indirect) =
            (1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 8, 1 << 6);
        assert_eq!(known_texture_state(compute), Some(0x40));
        assert_eq!(known_texture_state(compute | pixel), Some(0xC0));
        assert_eq!(known_texture_state(compute | copy_source), Some(0x840));
        assert_eq!(known_texture_state(unordered), Some(0x8));
        assert_eq!(known_texture_state(render_target), Some(0x4));
        assert_eq!(known_texture_state(common), Some(0));
        assert_eq!(known_texture_state(0), None);
        assert_eq!(known_texture_state(indirect), None);
        assert_eq!(known_texture_state(unordered | render_target), None);
        assert_eq!(known_texture_state(compute | unordered), None);
    }
}
