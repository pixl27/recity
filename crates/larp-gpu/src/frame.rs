//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
    /// Per event kind, with `LARP_FLIP_REBASE=1` ([`Pacing::rebase`]): the
    /// phase (`start`, `first`) a late blocking wait for that kind moved its
    /// own ticks to. None: the shared one. A restart drops them.
    rebased: [Option<(Instant, u64)>; 3],
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's frame-rate cap as its settings last had it, in frames a
/// second (0: none seen, or no cap), and the interval the title last asked
/// for. Both are read and written only with the clock locked, so that a
/// change of one is never overwritten by what was computed before it.
static CAP: AtomicU32 = AtomicU32::new(0);
static ASKED_NS: AtomicU64 = AtomicU64::new(SIXTIETH.as_nanos() as u64);

/// The interval to pace by: the cap's where there is one, else `asked`.
/// After a change of the cap in a run, the title goes on asking for the
/// interval it had (#3556).
/// Under a cap above 60 (120, vodka v0.9.0-rc.3 e4c144524) a slower ask
/// than 60 Hz (a 30 FPS cutscene) is the title's own and kept; its 60 Hz
/// display commits and faster asks keep the cap.
fn paced(asked: Duration, cap: u32) -> Duration {
    match cap {
        0 => asked,
        fps if fps > 60 && asked > SIXTIETH => asked,
        fps => Duration::from_nanos(1_000_000_000 / u64::from(fps)),
    }
}

/// [`paced`] with what is kept; the caller holds the clock's lock.
fn current_interval() -> Duration {
    let asked = Duration::from_nanos(ASKED_NS.load(Ordering::Relaxed));
    paced(asked, CAP.load(Ordering::Relaxed))
}

/// The title's settings are about to be applied with this cap.
pub fn set_cap(fps: u32) {
    let mut clock = clock();
    if CAP.swap(fps, Ordering::Relaxed) == fps {
        return;
    }
    if let Some(c) = clock.as_mut() {
        let interval = current_interval();
        tracing::info!(?interval, "frame interval: the title's new cap");
        restart(c, interval);
    }
}

/// A new interval starts from now, after the last tick handed out.
fn restart(c: &mut Clock, interval: Duration) {
    c.first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
    c.start = Instant::now();
    c.interval = interval;
    c.rebased = [None; 3];
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    tracing::info!(?interval, "frame interval: asked by the title");
    let mut clock = clock();
    ASKED_NS.store(interval.as_nanos() as u64, Ordering::Relaxed);
    restart_if_changed(&mut clock, current_interval());
    S_OK
}

/// The clock paced by `interval`: made if there is none, restarted only if
/// its interval changes. The title asks again for the interval it has (at
/// display commits, a cap kept over its own asking): a restart then moved
/// the ticks' phase to now, and the frame due before it waited up to a
/// whole interval more (vodka v0.8.0 25f7ef926, from upstream #3584/#3685's
/// `apply_title_interval`). Whether it restarted.
fn restart_if_changed(clock: &mut Option<Clock>, interval: Duration) -> bool {
    match clock {
        Some(c) if c.interval == interval => false,
        Some(c) => {
            restart(c, interval);
            true
        }
        None => {
            let mut c = Clock { start: Instant::now(), interval, first: 0, rebased: [None; 3] };
            restart(&mut c, interval);
            *clock = Some(c);
            true
        }
    }
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The pacing switches, read once (both off by default; vodka v0.8.0).
#[derive(Clone, Copy, Default)]
struct Pacing {
    /// `LARP_FRAME_CATCH_UP=1` (vodka 218c35430, its #4108 by HombaGay420):
    /// a wait whose time is too short to reach the next tick (the title's
    /// polls) still ends at once on a tick that has passed since the last
    /// wait for its kind ended, the latest one, so a backlog is skipped and
    /// never replayed. Off: such a wait times out, as before.
    catch_up: bool,
    /// `LARP_FLIP_REBASE=1` (vodka d6d5bbf94, after recompdev/tequila
    /// cbae3edd): a blocking wait that ends at once on a passed tick (a late
    /// frame) moves its kind's ticks to start from now, so the next frame
    /// is a whole interval away instead of the shorter time left to the
    /// clock's next tick. Vodka has it on (`=0` turns it off); here it is
    /// off by default: it changes the pacing of every late frame, and a cap
    /// hovered at loses the slack the fixed grid gives back.
    rebase: bool,
}

fn parse_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn pacing() -> Pacing {
    static PACING: std::sync::OnceLock<Pacing> = std::sync::OnceLock::new();
    *PACING.get_or_init(|| {
        let p = Pacing {
            catch_up: parse_on(std::env::var("LARP_FRAME_CATCH_UP").ok().as_deref()),
            rebase: parse_on(std::env::var("LARP_FLIP_REBASE").ok().as_deref()),
        };
        if p.catch_up || p.rebase {
            tracing::info!(
                catch_up = p.catch_up,
                flip_rebase = p.rebase,
                "frame pacing: LARP_FRAME_CATCH_UP / LARP_FLIP_REBASE"
            );
        }
        p
    })
}

/// A wait's plan: the tick it ends on, how long until it (more than the
/// time-out: it times out), and whether it ends at once on a tick that has
/// already passed.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    tick: u64,
    wait: Duration,
    passed: bool,
}

/// The next tick of a clock started `elapsed` ago at tick `first`, after
/// the last one a wait for the kind ended on (an event happens once per
/// tick: a wait woken a little early must not let the next one end on the
/// same tick), and how long until it. A wait for an event that has happened
/// since the last wait for it ended (a frame took longer than a tick) ends
/// at once, on the tick that passed, if its time-out reaches the next tick
/// (sleeping on to the next one cost 17 ms of every 730 ms frame; one run:
/// "2.0 frame waits sleeping 16.8 ms"), or with `catch_up` whatever its
/// time-out; else a poll times out as before.
fn plan(elapsed: Duration, interval: Duration, first: u64, last: u64, limit: Duration, catch_up: bool) -> Plan {
    let interval_ns = interval.as_nanos().max(1);
    let elapsed_ns = elapsed.as_nanos();
    let after = last.saturating_add(1);
    let tick = first.saturating_add((elapsed_ns / interval_ns) as u64).saturating_add(1).max(after);
    let at = u128::from(tick - first) * interval_ns;
    let wait = Duration::from_nanos(at.saturating_sub(elapsed_ns) as u64);
    if tick > after && (catch_up || limit >= wait) {
        Plan { tick: tick - 1, wait: Duration::ZERO, passed: true }
    } else {
        Plan { tick, wait, passed: false }
    }
}

/// The plan of a wait for `kind` from now, by the clock; with
/// [`Pacing::rebase`], a blocking one that ends at once on a passed tick
/// moves the kind's ticks. And the clock's interval.
fn next_tick(kind: u32, limit: Duration, pacing: Pacing) -> (Plan, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: current_interval(),
        first: 0,
        rebased: [None; 3],
    });
    let index = (kind as usize).min(LAST.len() - 1);
    let (start, first) = c.rebased[index].unwrap_or((c.start, c.first));
    let now = Instant::now();
    let last = LAST[index].load(Ordering::Relaxed);
    let p = plan(now.saturating_duration_since(start), c.interval, first, last, limit, pacing.catch_up);
    if rebases(pacing, &p, limit, c.interval) {
        c.rebased[index] = Some((now, p.tick));
    }
    (p, c.interval)
}

/// Whether a wait planned as `p` moves its kind's ticks: with the switch, a
/// blocking wait (not a poll) that ends at once on a passed tick.
fn rebases(pacing: Pacing, p: &Plan, limit: Duration, interval: Duration) -> bool {
    pacing.rebase && p.passed && limit >= interval
}
/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let limit = Duration::from_millis(u64::from(timeout_ms));
    let (Plan { tick, wait, .. }, interval) = next_tick(kind, limit, pacing());
    // A poll: its time is up before the clock's next tick can come.
    let _timed = crate::framewaits::call(if limit < interval {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    crate::framewaits::slept(wait.min(limit).as_micros() as u64);
    // A blocking wait for a flip that sleeps: the frame cap's pacing, where
    // the submission ends for Reflex with LARP_REFLEX_PACE_MARKERS=1.
    if !origin && limit >= interval && !wait.is_zero() {
        crate::reflex::submit_end_before_pace();
    }
    let hr = if wait > limit {
        std::thread::sleep(limit);
        TIMEOUT
    } else {
        std::thread::sleep(wait);
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Frame generation's sleep for the card is steered here.
        crate::cardpace::frame_begins();
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cap_paces_in_place_of_a_stale_interval() {
        let sixtieth = SIXTIETH;
        assert_eq!(paced(sixtieth, 30), Duration::from_nanos(33_333_333));
        assert_eq!(paced(sixtieth, 40), Duration::from_millis(25));
        // No cap seen: the title's own.
        assert_eq!(paced(sixtieth, 0), sixtieth);
    }

    #[test]
    fn a_cap_of_120_keeps_over_60_hz_commits_and_lets_cutscenes_slow_down() {
        let tick = Duration::from_nanos(8_333_333);
        // The title's 60 Hz display commits and faster asks: the cap.
        assert_eq!(paced(SIXTIETH, 120), tick);
        assert_eq!(paced(Duration::from_micros(8_333), 120), tick);
        assert_eq!(paced(Duration::from_micros(4_167), 120), tick);
        // A 30 FPS cutscene: the title's own.
        assert_eq!(paced(Duration::from_micros(33_333), 120), Duration::from_micros(33_333));
        // Caps up to 60 keep pacing slower asks at the cap, as before.
        assert_eq!(paced(Duration::from_micros(33_333), 60), Duration::from_nanos(16_666_666));
        assert_eq!(paced(Duration::from_micros(33_333), 40), Duration::from_millis(25));
    }

    const fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn a_passed_tick_ends_a_blocking_wait_at_once_and_a_poll_times_out() {
        // 10 ms ticks from 0, none taken yet, 19 ms in: tick 1 has passed,
        // tick 2 is 1 ms away.
        let blocking = plan(ms(19), ms(10), 0, 0, ms(10), false);
        assert_eq!(blocking, Plan { tick: 1, wait: ms(0), passed: true });
        let poll = plan(ms(19), ms(10), 0, 0, ms(0), false);
        assert_eq!(poll, Plan { tick: 2, wait: ms(1), passed: false });
        // Tick 1 taken: the next is 2, 1 ms away, whatever the switch.
        for catch_up in [false, true] {
            assert_eq!(plan(ms(19), ms(10), 0, 1, ms(10), catch_up), Plan { tick: 2, wait: ms(1), passed: false });
        }
        // Early: nothing has passed.
        assert_eq!(plan(ms(5), ms(10), 0, 0, ms(10), false), Plan { tick: 1, wait: ms(5), passed: false });
    }

    #[test]
    fn catch_up_lets_a_poll_take_the_latest_passed_tick_once() {
        let poll = plan(ms(19), ms(10), 0, 0, ms(0), true);
        assert_eq!(poll, Plan { tick: 1, wait: ms(0), passed: true });
        // A backlog (ticks 16 to 20 passed, 22 due at 100 ms): only the
        // latest one, then the next on its time.
        let late = plan(ms(97), ms(10), 12, 15, ms(0), true);
        assert_eq!(late, Plan { tick: 21, wait: ms(0), passed: true });
        assert_eq!(plan(ms(97), ms(10), 12, 21, ms(0), true), Plan { tick: 22, wait: ms(3), passed: false });
        // Without the switch the same poll times out on tick 22.
        assert_eq!(plan(ms(97), ms(10), 12, 15, ms(0), false), Plan { tick: 22, wait: ms(3), passed: false });
    }

    #[test]
    fn rebase_moves_only_a_late_blocking_wait_and_then_waits_a_whole_interval() {
        let interval = Duration::from_micros(33_333);
        let on = Pacing { rebase: true, catch_up: false };
        // 77 ms in, nothing taken: tick 2 (66.7 ms) passed, 3 due at 100.
        let late = plan(ms(77), interval, 0, 0, interval, false);
        assert_eq!(late, Plan { tick: 2, wait: ms(0), passed: true });
        assert!(rebases(on, &late, interval, interval));
        // Off, a poll, or a wait on time: no move.
        assert!(!rebases(Pacing::default(), &late, interval, interval));
        assert!(!rebases(on, &late, ms(0), interval));
        assert!(!rebases(on, &plan(ms(5), interval, 0, 0, interval, false), interval, interval));
        // 10 ms later: rebased (from 77 ms at tick 2), tick 3 is a whole
        // interval after the late frame; on the fixed grid it is at 100 ms.
        let rebased = plan(ms(10), interval, 2, 2, interval, false);
        assert_eq!(rebased, Plan { tick: 3, wait: interval - ms(10), passed: false });
        let fixed = plan(ms(87), interval, 0, 2, interval, false);
        assert_eq!(fixed, Plan { tick: 3, wait: interval * 3 - ms(87), passed: false });
    }

    #[test]
    fn the_switches_are_on_only_when_asked() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("no"), Some("2")] {
            assert!(!parse_on(off), "{off:?}");
        }
        for on in ["1", " 1 ", "on", "ON", "true", "yes"] {
            assert!(parse_on(Some(on)), "{on}");
        }
    }

    #[test]
    fn asking_again_for_the_same_interval_keeps_the_phase() {
        let anchored = Instant::now() - Duration::from_secs(1);
        let mut clock = Some(Clock { start: anchored, interval: Duration::from_millis(25), first: 12, rebased: [None; 3] });
        // The same interval again (a display commit, or the cap kept over a
        // 60 Hz request): nothing moves.
        assert!(!restart_if_changed(&mut clock, Duration::from_millis(25)));
        let c = clock.as_ref().unwrap();
        assert_eq!((c.start, c.first, c.interval), (anchored, 12, Duration::from_millis(25)));
        // Another interval: from now.
        assert!(restart_if_changed(&mut clock, Duration::from_micros(33_333)));
        let c = clock.as_ref().unwrap();
        assert!(c.start > anchored);
        assert_eq!(c.interval, Duration::from_micros(33_333));
        // None yet: made.
        let mut none = None;
        assert!(restart_if_changed(&mut none, SIXTIETH));
        assert_eq!(none.map(|c| c.interval), Some(SIXTIETH));
    }

    #[test]
    fn the_clock_keeps_to_the_cap_and_to_the_title_without_one() {
        let interval = || clock().as_ref().map(|c| c.interval);
        // A cap seen before the clock is made by a wait.
        set_cap(40);
        next_tick(ORIGIN, Duration::ZERO, Pacing::default());
        assert_eq!(interval(), Some(Duration::from_millis(25)));
        // The title asking for another interval does not undo it.
        set_interval(std::ptr::null_mut(), std::ptr::null_mut(), 33_333, 0, 0);
        assert_eq!(interval(), Some(Duration::from_millis(25)));
        // The cap taken away: the title's last interval again.
        set_cap(0);
        assert_eq!(interval(), Some(Duration::from_micros(33_333)));
        *clock() = None;
    }
}
