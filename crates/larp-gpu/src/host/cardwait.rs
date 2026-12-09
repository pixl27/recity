//! Waits for the card in one-second slices (vodka b7669275, `LARP_CARD_WAIT`):
//! between slices a removed host device ends the run at once, and a wait
//! past the bound (`LARP_CARD_WAIT_BOUND_S`) ends it with what every thread
//! was doing ([`crate::stall::say`]), where a plain wait would hang.
//!
//! Every wait that comes here is for work already sent to a host queue
//! (each queue's `Wait` is on another host queue's fence at a value whose
//! signal was sent first, [`super::Host::behind_copies`]): nothing the CPU
//! does later, such as making a pipeline, holds it. The bound is still
//! generous (120 s, vodka's is 30 s): a suspended machine, a paused process
//! or a card paging under memory pressure can stretch one wait well past
//! what the card needs, and ending the run there would lose the game.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};

/// The bound when `LARP_CARD_WAIT_BOUND_S` is not set.
const DEFAULT_BOUND_S: u64 = 120;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    /// The waits as they were before (`LARP_CARD_WAIT=0` or `off`).
    Off,
    /// One wait without a bound; a wait of a second or more is said (`report`).
    Report,
    /// One-second slices, removal check and bound (the default).
    Watchdog,
}

fn mode_of(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("0" | "off") => Mode::Off,
        Some("report") => Mode::Report,
        _ => Mode::Watchdog,
    }
}

/// `None` for 0 (no bound); the default for a value that is not a number.
fn bound_of(value: Option<&str>) -> Option<Duration> {
    let seconds = value.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_BOUND_S);
    (seconds != 0).then(|| Duration::from_secs(seconds))
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("LARP_CARD_WAIT").ok().as_deref()))
}

fn bound() -> Option<Duration> {
    static BOUND: OnceLock<Option<Duration>> = OnceLock::new();
    *BOUND.get_or_init(|| bound_of(std::env::var("LARP_CARD_WAIT_BOUND_S").ok().as_deref()))
}

/// Waits for `event`, which the card sets at a fence value; `on_slow` runs
/// once when the wait has taken 5 s (in watchdog mode).
pub(super) fn wait(event: HANDLE, what: &str, on_slow: impl FnOnce()) {
    let mode = mode();
    let start = Instant::now();
    let bound = bound();
    let mut on_slow = Some(on_slow);
    let slice = if mode == Mode::Watchdog { 1000 } else { INFINITE };
    loop {
        // SAFETY: the caller's event, live for the wait.
        let result = unsafe { WaitForSingleObject(event, slice) };
        if result == WAIT_OBJECT_0 {
            let elapsed = start.elapsed();
            if elapsed >= Duration::from_secs(1) {
                tracing::warn!(what, ms = elapsed.as_millis() as u64, "card wait ended");
            }
            return;
        }
        if result != WAIT_TIMEOUT {
            super::fail(format_args!("card wait for {what} failed ({:#x})", result.0));
        }
        // SAFETY: a plain query.
        if let Some(host) = super::host()
            && unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        {
            super::fail(format_args!("host GPU device removed while waiting for {what}"));
        }
        let elapsed = start.elapsed();
        if bound.is_some_and(|bound| elapsed >= bound) {
            let context = format!(
                "card wait for {what} exceeded LARP_CARD_WAIT_BOUND_S after {} s, submissions started {}, finished {}",
                elapsed.as_secs(),
                super::started(),
                super::finished(),
            );
            crate::stall::say(&context);
            super::fail(format_args!("{context}"));
        }
        if elapsed >= Duration::from_secs(5)
            && let Some(on_slow) = on_slow.take()
        {
            on_slow();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Threading::{CreateEventW, SetEvent};

    #[test]
    fn switches_read_as_vodka_with_a_longer_default_bound() {
        assert_eq!(mode_of(None), Mode::Watchdog);
        assert_eq!(mode_of(Some(" off ")), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("report")), Mode::Report);
        assert_eq!(mode_of(Some("1")), Mode::Watchdog);
        assert_eq!(bound_of(None), Some(Duration::from_secs(120)));
        assert_eq!(bound_of(Some("30")), Some(Duration::from_secs(30)));
        assert_eq!(bound_of(Some("0")), None);
        assert_eq!(bound_of(Some("soon")), Some(Duration::from_secs(120)));
    }

    #[test]
    fn a_wait_past_a_slice_ends_when_the_event_is_set() {
        // SAFETY: a plain auto-reset event, closed by the process.
        let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
        let raw = event.0 as usize;
        let setter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1200));
            // SAFETY: the event above, alive until the wait returned.
            unsafe { SetEvent(HANDLE(raw as *mut _)) }.unwrap();
        });
        let start = Instant::now();
        let mut slow = false;
        wait(event, "a test event", || slow = true);
        assert!(start.elapsed() >= Duration::from_millis(1000));
        assert!(!slow);
        setter.join().unwrap();
    }
}
