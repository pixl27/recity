//! Frame generation's pictures shown at the game's own pace.
//!
//! A frame's pictures stand for the game's time since the frame before it,
//! from its update thread's coming to the tick, where it reads its clock, to
//! this frame's (`crate::reflex::ticked`), in equal steps. Motion
//! looks even when the time between two pictures on the screen is the
//! step of game time between them. The pacer's older rule
//! (`crate::dlssfg::pace`) shows each frame's first picture as soon as the
//! card has made it and the others at the mean step behind it: whatever a
//! frame took more or less than the one before falls on one gap, and the
//! steps are not the game's. Measured driving (25/12, 2,483 frames at 3x,
//! PresentMon): the gaps missed the game's steps by 3.8 ms on average, 61 %
//! by less than 3 ms.
//!
//! Here a picture is due at its game time plus a delay, the same for all:
//! long enough that most first pictures are made by then ([`Clock::made`]:
//! the [`QUANTILE`] of what the last [`KEPT`] frames needed), so a frame's
//! lateness is taken up by the delay and not by a gap. One that is made
//! later still is shown when made. The delay follows the load by at most
//! [`SLEW_US`] a frame.
//!
//! `LARP_FG_CLOCK=0`: the older rule. `clock=0|1` in `LARP_LIVE_FILE`.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::{
    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateEventW, CreateWaitableTimerExW, GetCurrentThread, INFINITE, SetEvent,
    SetThreadPriority, SetWaitableTimer, THREAD_PRIORITY, TIMER_ALL_ACCESS, WaitForMultipleObjects,
};

/// Of the last frames' needs, the share the delay covers.
const QUANTILE: f64 = 0.85;
/// The frames whose needs are kept.
const KEPT: usize = 24;
/// The delay is at most this much over the middle need.
const MOST_US: i64 = 8_000;
/// The delay moves by at most this much a frame.
const SLEW_US: i64 = 1_500;
/// A longer step of the game is a break (a load, a menu): the clock starts anew.
const BREAK: Duration = Duration::from_millis(200);

static ON: AtomicU8 = AtomicU8::new(0);

/// Whether the pictures follow the game's clock.
pub(crate) fn on() -> bool {
    match ON.load(Relaxed) {
        0 => {
            let on = !std::env::var("LARP_FG_CLOCK").is_ok_and(|v| matches!(v.trim(), "0" | "off"));
            tracing::info!(on, "frame generation: each picture at its moment of the game's time, a steady delay behind (LARP_FG_CLOCK)");
            ON.store(1 + u8::from(on), Relaxed);
            on
        }
        v => v == 2,
    }
}

pub(crate) fn live(on: bool) {
    ON.store(1 + u8::from(on), Relaxed);
}

/// When a frame's pictures are due, less the delay: picture `k` at `start`
/// and `k` steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Due {
    start: Instant,
    pub step: Duration,
}

/// The game's clock and how far the screen is behind it.
#[derive(Default)]
pub(crate) struct Clock {
    /// The tick of the frame taken up last.
    before: Option<Instant>,
    /// What the last frames needed, in microseconds.
    needs: VecDeque<i64>,
    delay_us: i64,
}

impl Clock {
    /// The next frame to show, whose game time is `tick`, with `each`
    /// generated pictures: when they are due, if the frame before's is known
    /// and the game went on between them.
    pub fn take_up(&mut self, tick: Option<Instant>, each: u32) -> Option<Due> {
        let before = std::mem::replace(&mut self.before, tick);
        let game = tick?.checked_duration_since(before?).filter(|d| !d.is_zero() && *d < BREAK);
        let Some(game) = game else {
            self.needs.clear();
            return None;
        };
        let step = game / (each + 1);
        Some(Due { start: before? + step, step })
    }

    /// The first picture of the frame due at `due` could be on the screen
    /// at `at`: what the frame needed of the delay, which follows.
    pub fn made(&mut self, due: Due, at: Instant) {
        let need = at.saturating_duration_since(due.start).as_micros() as i64;
        if self.needs.len() >= KEPT {
            self.needs.pop_front();
        }
        self.needs.push_back(need);
        let mut sorted: Vec<i64> = self.needs.iter().copied().collect();
        sorted.sort_unstable();
        let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
        let want = at(QUANTILE).min(at(0.5) + MOST_US);
        self.delay_us = if self.needs.len() == 1 { want } else { self.delay_us + (want - self.delay_us).clamp(-SLEW_US, SLEW_US) };
    }

    /// When picture `k` of the frame due at `due` is to be on the screen;
    /// none before a frame has been made.
    pub fn at(&self, due: Due, k: u32) -> Option<Instant> {
        (!self.needs.is_empty()).then(|| due.start + due.step * k + Duration::from_micros(self.delay_us.max(0) as u64))
    }

    pub fn delay(&self) -> Duration {
        Duration::from_micros(self.delay_us.max(0) as u64)
    }
}

/// The pacer's sleep: a high-resolution timer (about half a millisecond;
/// a condition variable's wait is whole milliseconds, at the system's tick)
/// and the event that ends it early.
pub(crate) struct Nap {
    timer: HANDLE,
    wake: HANDLE,
}

// SAFETY: handles of a timer and an event, used from any thread.
unsafe impl Send for Nap {}
// SAFETY: as above.
unsafe impl Sync for Nap {}

pub(crate) fn nap() -> Option<&'static Nap> {
    static NAP: OnceLock<Option<Nap>> = OnceLock::new();
    NAP.get_or_init(|| {
        // SAFETY: plain creation of unnamed objects.
        unsafe {
            Some(Nap {
                timer: CreateWaitableTimerExW(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0).ok()?,
                wake: CreateEventW(None, false, false, None).ok()?,
            })
        }
    })
    .as_ref()
}

impl Nap {
    /// Ends the sleep going on, or the next one.
    pub fn wake(&self) {
        // SAFETY: our event.
        unsafe {
            let _ = SetEvent(self.wake);
        }
    }

    /// Sleeps for `time`, or until woken without one.
    pub fn sleep(&self, time: Option<Duration>) {
        // SAFETY: our timer and event; a relative time in 100 ns.
        unsafe {
            let timed = time.is_some_and(|time| {
                let due = -((time.as_nanos() / 100).max(1) as i64);
                SetWaitableTimer(self.timer, &due, 0, None, None, false).is_ok()
            });
            let both = [self.wake, self.timer];
            // (A timer that could not be set: a wait of whole milliseconds.)
            let most = if timed { 1_000 } else { time.map_or(INFINITE, |t| t.as_millis() as u32 + 1) };
            WaitForMultipleObjects(if timed { &both } else { &both[..1] }, false, most);
        }
    }
}

static PRIORITY: AtomicI32 = AtomicI32::new(i32::MIN);

/// The pacer's thread priority: above the title's workers (`pprio=<n>` in
/// `LARP_LIVE_FILE`; `LARP_FG_PACER_PRIORITY`; 15 as it is, -2 to 2 or 15).
/// It computes for a few microseconds a picture, at a moment that is the
/// whole point of it; at the workers' rank it stood in line with them for
/// a processor while driving, where some two threads always do (25/12).
pub(crate) fn live_priority(priority: i32) {
    if (-2..=2).contains(&priority) || priority == 15 {
        PRIORITY.store(priority, Relaxed);
    }
}

/// Called by the pacer at each look.
pub(crate) fn keep_priority() {
    thread_local!(static HAS: std::cell::Cell<i32> = const { std::cell::Cell::new(i32::MIN) });
    if PRIORITY.load(Relaxed) == i32::MIN {
        PRIORITY.store(15, Relaxed);
        if let Some(p) = std::env::var("LARP_FG_PACER_PRIORITY").ok().and_then(|v| v.trim().parse().ok()) {
            live_priority(p);
        }
    }
    let wanted = PRIORITY.load(Relaxed);
    if HAS.replace(wanted) != wanted {
        // SAFETY: the calling thread's own priority.
        let done = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(wanted)) }.is_ok();
        tracing::info!(priority = wanted, done, "frame generation: the pacer's thread priority (LARP_FG_PACER_PRIORITY)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(v: f64) -> Duration {
        Duration::from_secs_f64(v / 1e3)
    }

    #[test]
    fn the_pictures_are_due_at_the_games_steps_a_steady_delay_behind() {
        let t = Instant::now();
        let mut clock = Clock::default();
        assert_eq!(clock.take_up(Some(t), 2), None);
        // 36 ms of game time in three steps of 12.
        let due = clock.take_up(Some(t + ms(36.0)), 2).unwrap();
        assert_eq!(due.step, ms(12.0));
        assert_eq!(clock.at(due, 0), None);
        // Made 100 ms after the tick before: it needed 88.
        clock.made(due, t + ms(100.0));
        assert_eq!(clock.at(due, 0), Some(t + ms(100.0)));
        assert_eq!(clock.at(due, 2), Some(t + ms(124.0)));
        // The next frame took 42 ms: its first step follows the last picture's by 14 ms.
        let next = clock.take_up(Some(t + ms(78.0)), 2).unwrap();
        assert_eq!(clock.at(next, 0), Some(t + ms(138.0)));
    }

    #[test]
    fn uneven_frames_cost_delay_and_not_even_steps() {
        let t = Instant::now();
        let mut clock = Clock::default();
        clock.take_up(Some(t), 2);
        let (mut tick, mut shown, mut late) = (t, None::<(Instant, Instant)>, 0);
        for i in 0..400u32 {
            // 40 ms of game time, 4 ms more or less; made 60 to 72 ms after the tick.
            let game = ms(40.0 + f64::from(i * 7 % 9) - 4.0);
            let before = tick;
            tick += game;
            let due = clock.take_up(Some(tick), 2).unwrap();
            let made = tick + ms(60.0 + f64::from(i * 5 % 13));
            clock.made(due, made);
            for k in 0..3 {
                let content = before + due.step * (k + 1);
                let at = clock.at(due, k).unwrap().max(made);
                if let Some((content_before, at_before)) = shown.filter(|_| i > 40) {
                    let error = (at - at_before).as_secs_f64() - (content - content_before).as_secs_f64();
                    late += u32::from(error.abs() > 2e-3);
                }
                shown = Some((content, at));
            }
        }
        // Most gaps are the game's steps: the 15 % of frames later than the delay miss two each.
        assert!(late < 360 * 3 / 6, "{late}");
        assert!(clock.delay() > ms(80.0) && clock.delay() < ms(105.0), "{:?}", clock.delay());
    }

    #[test]
    fn a_break_of_the_game_starts_the_clock_anew() {
        let t = Instant::now();
        let mut clock = Clock::default();
        clock.take_up(Some(t), 1);
        let due = clock.take_up(Some(t + ms(40.0)), 1).unwrap();
        clock.made(due, t + ms(100.0));
        assert_eq!(clock.take_up(Some(t + ms(900.0)), 1), None);
        assert!(clock.needs.is_empty());
        // A frame with no tick: the one after it has none before.
        assert_eq!(clock.take_up(None, 1), None);
        assert_eq!(clock.take_up(Some(t + ms(980.0)), 1), None);
        assert!(clock.take_up(Some(t + ms(1020.0)), 1).is_some());
    }

    #[test]
    fn the_delay_moves_by_a_step_at_most() {
        let t = Instant::now();
        let mut clock = Clock::default();
        clock.take_up(Some(t), 0);
        let due = clock.take_up(Some(t + ms(40.0)), 0).unwrap();
        clock.made(due, t + ms(100.0));
        let before = clock.delay();
        for _ in 0..30 {
            let was = clock.delay();
            clock.made(due, t + ms(120.0));
            assert!(clock.delay() - was <= Duration::from_micros(SLEW_US as u64));
        }
        assert_eq!(clock.delay(), before + ms(20.0));
    }

    #[test]
    fn a_nap_ends_at_its_time_or_when_woken() {
        let nap = nap().unwrap();
        let at = Instant::now();
        nap.sleep(Some(ms(3.0)));
        assert!(at.elapsed() >= ms(2.4), "{:?}", at.elapsed());
        nap.wake();
        let at = Instant::now();
        nap.sleep(None);
        assert!(at.elapsed() < ms(200.0));
    }
}
