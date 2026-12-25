//! `LARP_LIVE_FILE=<path>`: a text file read again a few times a second while the title runs, so two settings can be
//! compared in one run, at one place (off unless the variable names a file; nothing is read without it). One
//! `key=value` a line; a key left out is as the run started:
//!
//! - `rr=0|1`: Ray Reconstruction left for DLSS Super Resolution and back (`crate::rr`; `LARP_RR=1` at the start);
//! - `rr_preset=<letter>`, `sr_preset=<letter>`: the preset of the next feature, made at the change;
//! - `sharpen=<0 to 1>`: the sharpening of DLSS's picture (`crate::sharpen`);
//! - `fg=0|1|2|3|auto`: pictures generated to each frame (`crate::dlssfg::ask`);
//! - `gen=1|2|3|4`: what generates them, DLSS, FSR, MVFG or DittoSR (`crate::dlssfg::ask_generator`);
//! - `clock=0|1`: its pictures at the game's own pace (`crate::gameclock`); `pprio=<n>`: the pacer's thread priority;
//! - `plan=0|1`: the copy queue's sends planned in one pass (`crate::host`);
//! - `lanes=0|1`: the fed heap's announcements by thread (`crate::heapfeed`); `pump=<microseconds>|0`: its copies sent
//!   between submissions too (`crate::host`, `LARP_COPY_PUMP`);
//! - `dump=<frames>@<folder>`: the generator's pictures of that many frames (`crate::fgdump`).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Not given in the file.
const UNSET: u32 = u32::MAX;
static RR: AtomicU32 = AtomicU32::new(UNSET);
static RR_PRESET: AtomicU32 = AtomicU32::new(UNSET);
static SR_PRESET: AtomicU32 = AtomicU32::new(UNSET);

fn given(value: &AtomicU32) -> Option<u32> {
    Some(value.load(Relaxed)).filter(|&v| v != UNSET)
}

pub(crate) fn rr() -> bool {
    given(&RR) != Some(0)
}

pub(crate) fn rr_preset() -> Option<u32> {
    given(&RR_PRESET)
}

pub(crate) fn sr_preset() -> Option<u32> {
    given(&SR_PRESET)
}

/// `A` to `O` as NGX numbers them, 1 to 15.
fn letter(value: &str) -> Option<u32> {
    match value.as_bytes() {
        [c] if c.to_ascii_uppercase().is_ascii_uppercase() && c.to_ascii_uppercase() <= b'O' => {
            Some(u32::from(c.to_ascii_uppercase() - b'A') + 1)
        }
        _ => None,
    }
}

/// At each upscaling: the file, if it changed since it was last read.
pub(crate) fn poll() {
    static FILE: OnceLock<Option<String>> = OnceLock::new();
    let Some(path) = FILE.get_or_init(|| std::env::var("LARP_LIVE_FILE").ok().filter(|p| !p.trim().is_empty())) else {
        return;
    };
    static LAST: Mutex<Option<(Instant, String)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.as_ref().is_some_and(|(at, _)| at.elapsed() < Duration::from_millis(250)) {
        return;
    }
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let before = last.replace((Instant::now(), text.clone())).map(|(_, before)| before);
    if before.as_deref().unwrap_or("") == text {
        return;
    }
    let value = |key: &str| {
        text.lines().filter_map(|l| l.split_once('=')).find(|(k, _)| k.trim() == key).map(|(_, v)| v.trim().to_owned())
    };
    let number = |key: &str| value(key).and_then(|v| v.parse::<u32>().ok()).unwrap_or(UNSET);
    RR.store(number("rr"), Relaxed);
    RR_PRESET.store(value("rr_preset").and_then(|v| letter(&v)).unwrap_or(UNSET), Relaxed);
    SR_PRESET.store(value("sr_preset").and_then(|v| letter(&v)).unwrap_or(UNSET), Relaxed);
    if let Some(strength) = value("sharpen").and_then(|v| v.parse::<f64>().ok()) {
        crate::sharpen::ask(strength);
    }
    if let Some(which) = value("gen").and_then(|v| v.parse().ok()) {
        crate::dlssfg::ask_generator(Some(which));
    }
    if let Some(on) = value("lanes") {
        crate::heapfeed::live_lanes(on != "0");
    }
    if let Some(on) = value("clock") {
        crate::gameclock::live(on != "0");
    }
    if let Some(priority) = value("pprio").and_then(|v| v.parse().ok()) {
        crate::gameclock::live_priority(priority);
    }
    // A build that counts for profile-guided optimization (`--cfg larp_pgo`
    // with `-Cprofile-generate`) writes its counts at this: the title's end
    // skips the exit routine that would.
    #[allow(unexpected_cfgs)]
    #[cfg(larp_pgo)]
    if value("profile").is_some() {
        unsafe extern "C" {
            fn __llvm_profile_write_file() -> i32;
        }
        // SAFETY: the profiling runtime's own entry, linked in such a build.
        let failed = unsafe { __llvm_profile_write_file() };
        tracing::info!(failed, "profile written");
    }
    if let Some(on) = value("async") {
        crate::dlssfg::live_compute(on != "0");
    }
    if let Some(on) = value("plan") {
        crate::host::live_plan(on != "0");
    }
    if let Some(us) = value("pump").and_then(|v| v.parse().ok()) {
        crate::host::live_pump(us);
    }
    if let Some(dump) = value("dump") {
        crate::fgdump::ask(&dump);
    }
    match value("fg").as_deref() {
        Some("auto") => {
            crate::dlssfg::ask(crate::dlssfg::COUNT_AUTO);
        }
        Some(count) => {
            if let Ok(count) = count.parse() {
                crate::dlssfg::ask(count);
            }
        }
        None => {}
    }
    tracing::info!("live settings (LARP_LIVE_FILE): {}", text.split_whitespace().collect::<Vec<_>>().join(" "));
}
