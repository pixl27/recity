//! `LARP_FG_CARD_PACE`: while the layer's frame generation runs
//! (`crate::dlssfg`), the title's update thread sleeps before each game tick
//! (after `LARP_TICK_DELAY`'s sleep, `crate::reflex::tick_begin`) for as long
//! as keeps the card's queue short, so the pads are read that much later.
//!
//! What is steered on: how long the title's next frame's work waits on the
//! card. At each frame's present a mark of ours is signalled on the graphics
//! queue behind the title's work of that frame and ahead of our generation
//! list ([`title_done`]); when the next frame begins (its origin event,
//! `crate::frame::wait`, where the title's submit thread starts sending its
//! work) a thread of ours times how long after that the card passes the
//! mark ([`frame_begins`]): the title's work of the frame before still to
//! run ahead of the new one. Above the target, the sleep grows by
//! [`UP_US`]; at or below, it shrinks by [`DOWN_US`]: so about one frame in
//! nine begins with less than the target queued, the others with more.
//!
//! Without it nothing holds the title's work back under frame generation
//! (the present only queues the frame) and a whole frame of it can wait on
//! a busy card. Bench of 13-14/12 (RTX 3060 Ti, XeSS, the walk, 190-295 s;
//! each run against the control run next to it), pads read to the title's
//! picture on the screen, p50:
//! - target 8 ms: 3x 100.5 ms against 133.9 (runs s7_8, s7_c), 4x 118.3
//!   against 148.9 (s7_84, s7_c4); under the multiplier auto, 3x 105.5 and
//!   104.9 against 134.8 and 138.5, 4x 120.3 and 115.2 against 160.0
//!   (s8_p, s8_pb against s8_c, s8_cb). The title's frame time at equal
//!   draws -0.43 to +0.75 ms on average (s7, s8, s10, s11), but +2.1 to
//!   +4.6 ms in the bins over 8,500 draws in every series: the heaviest
//!   scenes lose about a frame a second. Shown gaps within 3 ms of even
//!   2 to 8 points fewer (fgjudder, fixed 3x).
//! - target 12 ms (series 11, fixed 3x, runs on the walk's route): 117.8
//!   and 119.2 ms p50 (141.0, 140.2 p90) against 139.1 (153.1); frame time
//!   at equal draws -0.27 ms, -1.0 to +1.2 in the bins over 8,500 draws;
//!   gaps within 3 ms 89.5 and 85.7 % against 88.2 and 82.5; the card busy
//!   98.4-99.3 %. Under the multiplier auto (series 12, from the player's
//!   folder): 3x 113.5 and 116.6 ms against 139.2 and 138.9, frame time
//!   +0.54 ms and +1.2 to +1.5 over 8,500 draws, 209 and 579 frames at 4x
//!   against none, gaps within 3 ms at 3x 84.9 and 87.8 % against 90.5 and
//!   91.0: a smaller cost than 8 ms. The launcher's default.
//! - target 4 ms: +2.5 ms a frame (s7_4); a binary first version (the mark
//!   passed or not): +5.7 to +6.3 ms, the card busy 90-92 % (c6_pb, c6_p4).
//! - raising the sleep by a quarter of the excess instead of 0.2 ms (s8_g,
//!   s8_gb): -37 to -40 ms at 3x but +2.1 ms a frame, the card busy
//!   95.7-96.8 %: about half the frames then begin under the target, not one
//!   in nine. Not kept.
//! - the kick ([`kick_divisor`], `LARP_FG_CARD_PACE_KICK=2`: half the excess
//!   slept once by the next tick, the steered sleep untouched), under the
//!   multiplier auto, 3x, the walk's common window 190-235 s. Series 16
//!   (one exe, both rounds, runs d16_*): 12 ms 113.2 / 115.8 ms p50 (132.4
//!   / 130.4 p90), 12 + kick 105.4 / 104.2 (122.7 / 119.7), 8 + kick 99.4 /
//!   95.0 (111.6 / 111.5), kick 1 like kick 2, off 128.4 / 128.7 (148.7 /
//!   144.2). Frame time at equal draws, 190-295 s, runs on the route: 12 +
//!   kick against 12 -0.06 ms, over 8,500 draws +0.2 / -0.1 / 0.0; 8 + kick
//!   against 12 + kick +1.0 ms, +1.3 to +1.8 over 8,000 draws, and about 13 %
//!   of the window's frames at 4x (none for 12 and 12 + kick). Series 13:
//!   12 + kick 107.2 / 110.5 ms against 12 112.6 / 117.5 and off 123.2 /
//!   124.8; +0.36 ms a frame against off. The larp submit path's own wait
//!   for the card: off 4.3-8.8 ms a frame, 12 2.5-4.6, 12 + kick 0.4-1.4.
//!   Shown gaps within 3 ms (PresentMon): 12 + kick 72.0 / 74.7 / 72.0 /
//!   71.4 %, 12 73.6 / 76.6 / 69.6 / 72.0, off 67.0 / 76.0 / 78.1 / 75.4.
//!
//! - what a low target costs (series 17, `LARP_CARD_CLOCK=1`): the card has
//!   nothing of ours to run 0.1-0.6 ms a frame at 12 + kick, 0.4-1.1 at
//!   8 + kick, 1.5-2.6 at 4 + kick, mostly while larp still prepares the next
//!   submission; at 8 that is far less than the frame time the target costs,
//!   so the cause is not established. With 8 + kick, `LARP_SEND_AS_PREPARED=1`
//!   (large title submissions sent in groups as prepared) takes back 2.3 ms a
//!   frame (series 18, 190-295 s): 3x 101.7 / 100.8 ms p50 (112.9 / 112.2
//!   p90), +0.95 ms a frame against 12 + kick (series 19: +2.24, against an
//!   adjacent off 121.6 / 123.8 ms p50 and +1.58 ms a frame); with 12 + kick
//!   it costs 0.4-1.2 ms and 4 ms of latency.
//!
//! Off by default; the launcher's "Latence de la génération d'images" row
//! gives `LARP_FG_CARD_PACE=12` (Réduite, its default) or `8` (Minimale),
//! both with `LARP_FG_CARD_PACE_KICK=2`, Minimale also with
//! `LARP_SEND_AS_PREPARED=1`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

/// The queue aimed at, in microseconds (`LARP_FG_CARD_PACE=<ms>`, 0 to 30;
/// `on`: [`TARGET_DEFAULT_US`]); none: off.
fn target_us() -> Option<u32> {
    static TARGET: OnceLock<Option<u32>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        let target = target_from(std::env::var("LARP_FG_CARD_PACE").ok().as_deref());
        if let Some(us) = target {
            tracing::info!(
                target_ms = f64::from(us) / 1e3,
                "frame generation: the tick sleeps for the card (LARP_FG_CARD_PACE), steered to keep about this much of \
                 the title's work of a frame queued on the card when the next frame begins"
            );
        }
        target
    })
}

const TARGET_DEFAULT_US: u32 = 8_000;

/// The least target: a queue this short is the timing thread's own wake.
const WAKE_US: u32 = 300;

fn target_from(text: Option<&str>) -> Option<u32> {
    let text = text?.trim();
    if text.eq_ignore_ascii_case("on") {
        return Some(TARGET_DEFAULT_US);
    }
    let ms = text.parse::<f64>().ok().filter(|ms| (0.0..=30.0).contains(ms))?;
    Some((ms * 1e3).round() as u32)
}

pub(crate) fn on() -> bool {
    target_us().is_some()
}

/// The sleep before each tick in microseconds, its steps up and down, and
/// its most.
static SLEEP_US: AtomicU32 = AtomicU32::new(0);
const UP_US: u32 = 200;
const DOWN_US: u32 = 1_600;
const MOST_US: u32 = 40_000;

/// `LARP_FG_CARD_PACE_KICK=<k>` (1 to 16; unset or 0: none): when a frame's
/// queue was over the target, the next tick alone sleeps its excess over `k`
/// more ([`KICK_US`]), not kept in [`SLEEP_US`]: the queue's long tail cut
/// without moving where the steered sleep settles. The launcher gives 2 with
/// its targets (see the module's bench).
fn kick_divisor() -> u32 {
    static K: OnceLock<u32> = OnceLock::new();
    *K.get_or_init(|| {
        let k = std::env::var("LARP_FG_CARD_PACE_KICK").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|k| *k <= 16).unwrap_or(0);
        if k != 0 {
            tracing::info!(k, "frame generation: a queue over the target adds its excess over k to the next tick's sleep, once (LARP_FG_CARD_PACE_KICK)");
        }
        k
    })
}

/// The next tick's extra sleep in microseconds (see [`kick_divisor`]).
static KICK_US: AtomicU32 = AtomicU32::new(0);
const KICK_MOST_US: u32 = 20_000;

/// The next sleep, from the one before and whether the title's work of the
/// frame before was queued on the card longer than the target when the next
/// frame began: up by [`UP_US`] if so, down by [`DOWN_US`] if not.
fn steer(sleep_us: u32, over: bool) -> u32 {
    if over { sleep_us.saturating_add(UP_US).min(MOST_US) } else { sleep_us.saturating_sub(DOWN_US) }
}

/// `LARP_FG_CARD_PACE_EASE` (on unless `0`, `off`, `no` or `false`;
/// `alt:<seconds>`: in every other period of that many, to compare within one
/// run): where the card runs out of the title's work ([`Ease`]) the sleep is
/// halved, and for a while neither grows nor gets a kick.
///
/// Why: the target and the kick are for a card that is the frame's limit. In
/// the player's heavy scenes of 23/12 the processor was: that queue read
/// 0.4-4 ms at its p10 with 14-18 at its p50, the card 77-90 % busy, and each
/// kick after a long frame made the next one late by up to half its excess,
/// so frame times swung (change from one to the next, p95: 32 ms against 9-11
/// in the calm quarter at the same draws).
#[derive(Clone, Copy, Debug, PartialEq)]
enum EaseAsked {
    On,
    Off,
    /// On in the odd periods of this many seconds.
    Alternate(u64),
}

fn ease_from(text: Option<&str>) -> EaseAsked {
    let Some(text) = text.map(str::trim) else { return EaseAsked::On };
    if let Some(s) = text.strip_prefix("alt:") {
        return s.trim().parse().ok().filter(|s| (1..=600).contains(s)).map_or(EaseAsked::On, EaseAsked::Alternate);
    }
    match text.to_ascii_lowercase().as_str() {
        "0" | "off" | "no" | "false" => EaseAsked::Off,
        _ => EaseAsked::On,
    }
}

/// Whether the ease is on now.
fn ease_on() -> bool {
    static ASKED: OnceLock<(EaseAsked, Instant)> = OnceLock::new();
    static WAS: AtomicU32 = AtomicU32::new(u32::MAX);
    let &(asked, start) =
        ASKED.get_or_init(|| (ease_from(std::env::var("LARP_FG_CARD_PACE_EASE").ok().as_deref()), Instant::now()));
    let on = match asked {
        EaseAsked::On => true,
        EaseAsked::Off => false,
        EaseAsked::Alternate(s) => (start.elapsed().as_secs() / s) % 2 == 1,
    };
    if WAS.swap(u32::from(on), Relaxed) != u32::from(on) {
        tracing::info!(on, "frame generation: the tick's sleep eases where the card runs out of work (LARP_FG_CARD_PACE_EASE)");
    }
    on
}

/// Frames the sleep stays eased after the card last ran out of work: about
/// two seconds.
const EASE_FRAMES: u32 = 48;

/// Whether the card has run out of the title's work lately: twice within 16
/// frames, a queue under a quarter of the target when the next frame began
/// (one short frame alone moves nothing).
#[derive(Default)]
struct Ease {
    /// The last 16 frames, newest in bit 0: that queue was that short.
    short: u16,
    /// Frames the ease still lasts.
    left: u32,
}

impl Ease {
    /// One more frame's queue: whether the sleep is to be halved now, and
    /// whether it is eased (does not grow, no kick).
    fn step(&mut self, queued_us: u32, target_us: u32) -> (bool, bool) {
        let short = queued_us < target_us / 4;
        self.short = self.short << 1 | u16::from(short);
        let halve = short && self.short.count_ones() >= 2;
        self.left = if halve { EASE_FRAMES } else { self.left.saturating_sub(1) };
        (halve, self.left != 0)
    }
}

/// A mark on the card: our fence and its value behind the title's work of a
/// frame.
struct Mark(ID3D12Fence, u64);

// SAFETY: a fence is free-threaded.
unsafe impl Send for Mark {}

/// The mark of the frame last presented, until the next frame begins.
static LAST: Mutex<Option<Mark>> = Mutex::new(None);

/// At a present under frame generation (`crate::dlssfg::present`): `fence`
/// passes `value` once the card has run the title's work of this frame.
pub(crate) fn title_done(fence: &ID3D12Fence, value: u64) {
    *LAST.lock().unwrap_or_else(PoisonError::into_inner) = Some(Mark(fence.clone(), value));
}

/// What the timing thread is given: when a frame began and the mark of the
/// one before.
struct Begun(Instant, Mark);

fn timer() -> Option<&'static Mutex<Sender<Begun>>> {
    static TIMER: OnceLock<Option<Mutex<Sender<Begun>>>> = OnceLock::new();
    TIMER
        .get_or_init(|| {
            let (send, receive) = channel();
            match std::thread::Builder::new().name("larp: frame generation card pace".into()).spawn(move || time(receive)) {
                Ok(_) => Some(Mutex::new(send)),
                Err(e) => {
                    tracing::warn!(error = %e, "frame generation: no thread to time the card (LARP_FG_CARD_PACE off)");
                    None
                }
            }
        })
        .as_ref()
}

/// The sleep steered by one more frame (see [`steer`]).
fn steer_by(over: bool) {
    let _ = SLEEP_US.fetch_update(Relaxed, Relaxed, |us| Some(steer(us, over)));
}

/// The title's submit thread begins a frame (its origin event): the mark of
/// the frame before goes to the timing thread with this moment.
pub(crate) fn frame_begins() {
    if !on() {
        return;
    }
    if crate::dlssfg::generated_each() == 0 {
        SLEEP_US.store(0, Relaxed);
        return;
    }
    let Some(mark) = LAST.lock().unwrap_or_else(PoisonError::into_inner).take() else {
        // The frame before stepped aside (menus, loading: nothing generated,
        // no mark): the sleep winds down as under the target, so it does not
        // stay where the last generated frame left it.
        UNMEASURED.fetch_add(1, Relaxed);
        steer_by(false);
        return;
    };
    let begun = Begun(Instant::now(), mark);
    if let Some(timer) = timer() {
        let _ = timer.lock().unwrap_or_else(PoisonError::into_inner).send(begun);
    }
}

/// Since the last line: frames whose queue was over the target, at or under
/// it, and not measured (no mark, or not passed within 200 ms), the queues in
/// microseconds, the sleeps and their microseconds.
static OVER: AtomicU64 = AtomicU64::new(0);
static UNDER: AtomicU64 = AtomicU64::new(0);
static UNMEASURED: AtomicU64 = AtomicU64::new(0);
static QUEUES: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
/// Of the frames measured, those eased ([`Ease`]).
static EASED: AtomicU64 = AtomicU64::new(0);

/// The timing thread: for each frame begun, waits (at most 200 ms) for the
/// card to pass the mark of the frame before, and steers the sleep by how
/// long after the frame began that was.
fn time(receive: Receiver<Begun>) {
    // SAFETY: plain event creation (auto-reset).
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("frame generation: no event to time the card (LARP_FG_CARD_PACE off)");
        return;
    };
    let event: HANDLE = event;
    let target = target_us().unwrap_or(TARGET_DEFAULT_US);
    let mut ease = Ease::default();
    while let Ok(Begun(began, Mark(fence, value))) = receive.recv() {
        // SAFETY: our fence and event.
        let passed = unsafe {
            fence.GetCompletedValue() >= value
                || (fence.SetEventOnCompletion(value, event).is_ok() && WaitForSingleObject(event, 200).0 == 0)
        };
        if !passed {
            // A stall (loading) or a lost fence: nothing to steer on; the
            // sleep winds down.
            UNMEASURED.fetch_add(1, Relaxed);
            steer_by(false);
            continue;
        }
        let queued = u32::try_from(began.elapsed().as_micros()).unwrap_or(u32::MAX);
        // (A mark passed before the frame began reads as this thread's wake,
        // some tens of microseconds: under any target.)
        let over = queued > target.max(WAKE_US);
        if over { &OVER } else { &UNDER }.fetch_add(1, Relaxed);
        {
            let mut queues = QUEUES.lock().unwrap_or_else(PoisonError::into_inner);
            if queues.len() < 4096 {
                queues.push(queued);
            }
        }
        let (halve, eased) = if ease_on() {
            ease.step(queued, target)
        } else {
            ease = Ease::default();
            (false, false)
        };
        if halve {
            let _ = SLEEP_US.fetch_update(Relaxed, Relaxed, |us| Some(us / 2));
        } else if !(over && eased) {
            steer_by(over);
        }
        if eased {
            EASED.fetch_add(1, Relaxed);
        }
        let k = kick_divisor();
        if k != 0 {
            let kick = if over && !eased { ((queued - target) / k).min(KICK_MOST_US) } else { 0 };
            KICK_US.store(kick, Relaxed);
        }
    }
}

/// Before a game tick, on the update thread, while frame generation runs:
/// the sleep.
pub(crate) fn sleep() {
    if !on() || crate::dlssfg::generated_each() == 0 {
        return;
    }
    let us = SLEEP_US.load(Relaxed).saturating_add(KICK_US.swap(0, Relaxed)).min(MOST_US);
    if us == 0 {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: the tick's sleep for the card (LARP_FG_CARD_PACE)");
    let before = Instant::now();
    std::thread::sleep(Duration::from_micros(u64::from(us)));
    SLEEPS.fetch_add(1, Relaxed);
    SLEPT_US.fetch_add(before.elapsed().as_micros() as u64, Relaxed);
}

/// The line of the last ten seconds (from `crate::dlssfg`'s pacing line).
pub(crate) fn log_line() {
    if !on() {
        return;
    }
    let mut queues = std::mem::take(&mut *QUEUES.lock().unwrap_or_else(PoisonError::into_inner));
    queues.sort_unstable();
    let q = |p: f64| queues.get(((queues.len() as f64 - 1.0) * p).round() as usize).map_or(f64::NAN, |&us| f64::from(us) / 1e3);
    let sleeps = SLEEPS.swap(0, Relaxed);
    tracing::info!(
        over = OVER.swap(0, Relaxed),
        under = UNDER.swap(0, Relaxed),
        unmeasured = UNMEASURED.swap(0, Relaxed),
        eased = EASED.swap(0, Relaxed),
        queued_ms = %format_args!("{:.1}/{:.1}/{:.1}", q(0.1), q(0.5), q(0.9)),
        sleeps,
        sleep_mean_ms = %format_args!("{:.1}", SLEPT_US.swap(0, Relaxed).checked_div(sleeps).unwrap_or(0) as f64 / 1e3),
        sleep_now_ms = %format_args!("{:.1}", f64::from(SLEEP_US.load(Relaxed)) / 1e3),
        "frame generation: the tick's sleep for the card (LARP_FG_CARD_PACE) since the last line: frames begun with \
         the title's work of the one before queued over and under the target, that queue p10/p50/p90"
    );
}

#[cfg(test)]
mod tests {
    use super::{DOWN_US, EASE_FRAMES, Ease, EaseAsked, MOST_US, UP_US, ease_from, steer, target_from};

    #[test]
    fn the_ease_is_on_unless_told_and_may_alternate() {
        assert_eq!(ease_from(None), EaseAsked::On);
        assert_eq!(ease_from(Some("1")), EaseAsked::On);
        assert_eq!(ease_from(Some(" OFF ")), EaseAsked::Off);
        assert_eq!(ease_from(Some("0")), EaseAsked::Off);
        assert_eq!(ease_from(Some("alt:20")), EaseAsked::Alternate(20));
        assert_eq!(ease_from(Some("alt:0")), EaseAsked::On);
    }

    #[test]
    fn a_card_kept_fed_is_never_eased_and_one_short_queue_moves_nothing() {
        let mut ease = Ease::default();
        for _ in 0..1000 {
            assert_eq!(ease.step(7_700, 8_000), (false, false));
            assert_eq!(ease.step(11_400, 8_000), (false, false));
        }
        assert_eq!(ease.step(400, 8_000), (false, false));
        for _ in 0..16 {
            assert_eq!(ease.step(11_400, 8_000), (false, false));
        }
        // The first short queue is out of the 16 frames looked at.
        assert_eq!(ease.step(400, 8_000), (false, false));
    }

    #[test]
    fn a_card_that_runs_out_twice_eases_the_sleep_for_a_while() {
        let mut ease = Ease::default();
        assert_eq!(ease.step(400, 8_000), (false, false));
        assert_eq!(ease.step(20_000, 8_000), (false, false));
        assert_eq!(ease.step(1_900, 8_000), (true, true));
        for _ in 0..EASE_FRAMES - 1 {
            assert_eq!(ease.step(20_000, 8_000), (false, true));
        }
        assert_eq!(ease.step(20_000, 8_000), (false, false));
    }

    #[test]
    fn the_target_is_read_in_milliseconds() {
        assert_eq!(target_from(None), None);
        assert_eq!(target_from(Some("off")), None);
        assert_eq!(target_from(Some("on")), Some(8_000));
        assert_eq!(target_from(Some("0")), Some(0));
        assert_eq!(target_from(Some(" 2.5 ")), Some(2_500));
        assert_eq!(target_from(Some("31")), None);
    }

    #[test]
    fn the_sleep_grows_slowly_over_the_target_and_shrinks_fast_under_it() {
        assert_eq!(steer(0, true), UP_US);
        assert_eq!(steer(10_000, true), 10_000 + UP_US);
        assert_eq!(steer(10_000, false), 10_000 - DOWN_US);
        assert_eq!(steer(1_000, false), 0);
        assert_eq!(steer(MOST_US, true), MOST_US);
    }
}
