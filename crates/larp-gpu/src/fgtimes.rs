//! `LARP_FG_TIMES=1`: under the layer's frame generation (`crate::dlssfg`),
//! for each of the title's frames, the time from its pads read (its tick's
//! first read, `crate::reflex`, with `LARP_LATENCY_TIMES=1`) and from its
//! present call, to its generation done on the card, to its first picture in
//! the window and to the title's own picture in the window; and how evenly
//! the pictures follow the game's own time: each gap between two pictures
//! in the window against the step of game time between what they show (a
//! frame's pictures stand for its time since the frame before, from pads
//! read to pads read, in equal steps). Every ~10 s one INFO line of each
//! step's p50 / p90, by the count generated to a frame. Off by default.
//!
//! "In the window" is when the list that copies a picture into the swap
//! chain's buffer has run on the present queue (the present is sent right
//! behind it on the same queue; with tearing allowed the flip follows at
//! once; under a sync interval the screen shows it at a refresh after that,
//! which this does not see). A thread of its own waits on the fences with
//! `SetEventOnCompletion`, so each moment is the fence's own to within that
//! thread's wake, not the pacer's next look.

use std::collections::{HashMap, VecDeque};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForMultipleObjects};
use windows::core::Interface;

/// Whether the times are kept (`LARP_FG_TIMES=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FG_TIMES").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                "frame generation times on (LARP_FG_TIMES): pads read -> title's present -> generation done on the \
                 card -> first picture in the window -> title's picture in the window, per frame; and each shown gap \
                 against the game's time step"
            );
        }
        on
    })
}

/// A moment of a frame the waiting thread is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum What {
    /// Its generation list has run on the graphics queue.
    Made,
    /// Its picture `k` is in the window (`0..each` generated, `each` the
    /// title's own).
    Shown(u32),
}

/// One frame's moments so far.
struct Times {
    read: Option<Instant>,
    present: Instant,
    each: u32,
    made: Option<Instant>,
    /// By picture: `0..each` generated, `each` the title's.
    shown: Vec<Option<Instant>>,
    /// When the pacer sent each, and the frame's tick (for [`trace`]).
    sent: Vec<Option<Instant>>,
    tick: Option<Instant>,
    /// Its title's picture went by a catch-up (the next frame was there).
    late: bool,
}

/// `LARP_FG_TIMES_FILE=<path>`, with `LARP_FG_TIMES=1`: each frame's moments
/// as they are, a line a frame: its number, how many generated, whether it was
/// late, then microseconds since the first (-1: none) of its pads read, its
/// present, its generation done, each picture shown, each sent, and its tick.
fn trace(number: u64, t: &Times) {
    use std::io::Write;
    let Some((zero, file)) = trace_file() else { return };
    let us = |at: Option<Instant>| at.map_or(-1, |at| at.saturating_duration_since(*zero).as_micros() as i64);
    let mut line = format!("{number} {} {} {} {} {}", t.each, u8::from(t.late), us(t.read), us(Some(t.present)), us(t.made));
    for &at in t.shown.iter().chain(&t.sent).chain([&t.tick]) {
        line.push_str(&format!(" {}", us(at)));
    }
    let mut file = file.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(file, "{line}");
    if number % 64 == 0 {
        let _ = file.flush();
    }
}

fn trace_file() -> Option<&'static (Instant, Mutex<std::io::BufWriter<std::fs::File>>)> {
    static FILE: OnceLock<Option<(Instant, Mutex<std::io::BufWriter<std::fs::File>>)>> = OnceLock::new();
    FILE.get_or_init(|| {
        let file = std::fs::File::create(std::env::var_os("LARP_FG_TIMES_FILE")?).ok()?;
        Some((Instant::now(), Mutex::new(std::io::BufWriter::new(file))))
    })
    .as_ref()
}

/// The same file's lines of the ticks: `#`, then the moments the update
/// thread came to the tick, had slept the driver's sleep and `LARP_TICK_DELAY`'s, and went on.
pub(crate) fn tick(moments: [Instant; 4]) {
    use std::io::Write;
    if !on() {
        return;
    }
    let Some((zero, file)) = trace_file() else { return };
    let [a, b, c, d] = moments.map(|at| at.saturating_duration_since(*zero).as_micros());
    let _ = writeln!(file.lock().unwrap_or_else(|e| e.into_inner()), "# {a} {b} {c} {d}");
}

/// The steps a line gives, in its order.
/// `even_need`: how long after the frame before's pads read plus one step
/// of this frame's game time its first picture was in the window: the
/// least delay from pads read to the title's picture a schedule locked to
/// the game's time could keep this frame on time with (its spread is what
/// such a schedule costs over showing each first picture as soon as made).
const STEPS: [&str; 11] = [
    "read_to_present",
    "present_to_made",
    "made_to_first",
    "first_to_title",
    "present_to_first",
    "present_to_title",
    "read_to_first",
    "read_to_title",
    "gap_error",
    "read_to_made",
    "even_need",
];

/// Steps by the count generated to a frame (0 to 3), in microseconds; gap
/// errors within 3 ms and in all.
#[derive(Default)]
struct Sums {
    steps: [[Vec<u32>; 11]; 4],
    within_3ms: [u64; 4],
    late: [u64; 4],
    /// Frames let go before their title's picture was seen (older than 2 s).
    lost: u64,
}

struct State {
    frames: HashMap<u64, Times>,
    next: u64,
    sums: Sums,
    line: Option<Instant>,
    /// The frame counted last: its pads read and its title's picture shown.
    last: Option<(u64, Option<Instant>, Instant)>,
}

fn state() -> MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            Mutex::new(State { frames: HashMap::new(), next: 1, sums: Sums::default(), line: None, last: None })
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// A fence to wait on, a moment it gives, the frame's number.
struct Watched {
    fence: ID3D12Fence,
    value: u64,
    frame: u64,
    what: What,
}

// SAFETY: a fence is free-threaded.
unsafe impl Send for Watched {}

/// What the waiting thread is given, and the event that wakes it for that.
struct Inbox {
    items: Mutex<Vec<Watched>>,
    wake: HANDLE,
}

// SAFETY: an event handle, used from any thread.
unsafe impl Send for Inbox {}
// SAFETY: as above.
unsafe impl Sync for Inbox {}

fn inbox() -> Option<&'static Inbox> {
    static INBOX: OnceLock<Option<Inbox>> = OnceLock::new();
    INBOX
        .get_or_init(|| {
            // SAFETY: plain event creation (auto-reset, not signalled).
            let wake = unsafe { CreateEventW(None, false, false, None) }.ok()?;
            let started = std::thread::Builder::new().name("larp: frame generation times".into()).spawn(waiter);
            if let Err(e) = started {
                tracing::warn!(error = %e, "frame generation times: no thread; not kept");
                return None;
            }
            Some(Inbox { items: Mutex::new(Vec::new()), wake })
        })
        .as_ref()
}

/// A new frame of the title's, presented at `present` (pads read at
/// `read`), with `each` pictures generated before its own: its number, to
/// give its moments under ([`watch`]); 0 while the times are not kept.
pub(crate) fn frame(present: Instant, read: Option<Instant>, tick: Option<Instant>, each: u32) -> u64 {
    if !on() || inbox().is_none() {
        return 0;
    }
    let mut s = state();
    let number = s.next;
    s.next += 1;
    s.frames.insert(
        number,
        Times { read, present, each, made: None, shown: vec![None; each as usize + 1], sent: vec![None; each as usize + 1], tick, late: false },
    );
    number
}

/// Frame `frame`'s moment `what` comes when `fence` passes `value`.
pub(crate) fn watch(frame: u64, what: What, fence: &ID3D12Fence, value: u64) {
    if frame == 0 {
        return;
    }
    let Some(inbox) = inbox() else { return };
    inbox.items.lock().unwrap_or_else(|e| e.into_inner()).push(Watched { fence: fence.clone(), value, frame, what });
    // SAFETY: our event.
    unsafe {
        let _ = SetEvent(inbox.wake);
    }
}

/// The pacer sends frame `frame`'s picture `k` now.
pub(crate) fn sent(frame: u64, k: u32) {
    if frame == 0 {
        return;
    }
    if let Some(slot) = state().frames.get_mut(&frame).and_then(|t| t.sent.get_mut(k as usize)) {
        *slot = Some(Instant::now());
    }
}

/// Frame `frame`'s own picture went by a catch-up.
pub(crate) fn late(frame: u64) {
    if frame == 0 {
        return;
    }
    if let Some(t) = state().frames.get_mut(&frame) {
        t.late = true;
    }
}

/// One fence's moments to wait for, in the order its values come, and the
/// event it signals for the first.
struct Waiting {
    fence: ID3D12Fence,
    event: HANDLE,
    queue: VecDeque<(u64, u64, What)>,
    armed: u64,
}

/// The waiting thread: wakes for what it is given and for each fence's next
/// value, and notes the moment each value is passed.
fn waiter() {
    // (The inbox is being made by the thread that started this one: this
    // waits until it is.)
    let Some(inbox) = inbox() else { return };
    let mut fences: Vec<Waiting> = Vec::new();
    loop {
        // What was given since.
        let given = std::mem::take(&mut *inbox.items.lock().unwrap_or_else(|e| e.into_inner()));
        for w in given {
            let place = match fences.iter().position(|f| f.fence.as_raw() == w.fence.as_raw()) {
                Some(i) => i,
                None => {
                    // SAFETY: plain event creation.
                    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else { continue };
                    fences.push(Waiting { fence: w.fence.clone(), event, queue: VecDeque::new(), armed: 0 });
                    fences.len() - 1
                }
            };
            fences[place].queue.push_back((w.value, w.frame, w.what));
        }
        // What has passed.
        let now = Instant::now();
        let mut passed: Vec<(u64, What)> = Vec::new();
        for f in &mut fences {
            // SAFETY: the fence.
            let done = unsafe { f.fence.GetCompletedValue() };
            while let Some(&(value, frame, what)) = f.queue.front() {
                if value > done {
                    break;
                }
                f.queue.pop_front();
                passed.push((frame, what));
            }
        }
        if !passed.is_empty() {
            note(&passed, now);
        }
        line_if_due();
        // Wait for the next value of each fence, or for more to be given.
        let mut handles = vec![inbox.wake];
        for f in &mut fences {
            if let Some(&(value, _, _)) = f.queue.front() {
                if f.armed != value {
                    // SAFETY: the fence and our event.
                    if unsafe { f.fence.SetEventOnCompletion(value, f.event) }.is_ok() {
                        f.armed = value;
                    }
                }
                handles.push(f.event);
            }
        }
        // SAFETY: valid event handles.
        unsafe {
            let _ = WaitForMultipleObjects(&handles, false, 100);
        }
    }
}

/// Moments passed at `now`; a frame whose title's picture is in the window
/// is counted (its other moments came before: the generation on the
/// graphics queue before its first show, and its shows in order).
fn note(passed: &[(u64, What)], now: Instant) {
    let mut s = state();
    for &(frame, what) in passed {
        let Some(t) = s.frames.get_mut(&frame) else { continue };
        let title = match what {
            What::Made => {
                t.made.get_or_insert(now);
                false
            }
            What::Shown(k) => {
                if let Some(slot) = t.shown.get_mut(k as usize) {
                    slot.get_or_insert(now);
                }
                k >= t.each
            }
        };
        if title {
            let t = s.frames.remove(&frame).expect("found above");
            trace(frame, &t);
            let last = s.last.filter(|(number, _, _)| *number + 1 == frame);
            count(&mut s.sums, &t, last.map(|(_, read, shown)| (read, shown)));
            if let Some(shown) = t.shown.last().copied().flatten() {
                s.last = Some((frame, t.read, shown));
            }
        }
    }
    // Frames whose title's picture did not come (not shown: let go).
    let before = s.frames.len();
    s.frames.retain(|_, t| now.saturating_duration_since(t.present) < Duration::from_secs(2));
    s.sums.lost += (before - s.frames.len()) as u64;
}

fn us(a: Option<Instant>, b: Option<Instant>) -> Option<u32> {
    match (a, b) {
        (Some(a), Some(b)) if b >= a => Some(b.duration_since(a).as_micros().min(u128::from(u32::MAX)) as u32),
        _ => None,
    }
}

/// Counts frame `t`, with the frame before it (its pads read and its
/// title's picture shown) if that was the one counted last.
fn count(sums: &mut Sums, t: &Times, before: Option<(Option<Instant>, Instant)>) {
    let first = t.shown.first().copied().flatten();
    let title = t.shown.last().copied().flatten();
    let present = Some(t.present);
    let values = [
        us(t.read, present),
        us(present, t.made),
        us(t.made, first),
        us(first, title),
        us(present, first),
        us(present, title),
        us(t.read, first),
        us(t.read, title),
    ];
    let set = t.each.min(3) as usize;
    for (i, v) in values.into_iter().enumerate() {
        if let Some(v) = v {
            sums.steps[set][i].push(v);
        }
    }
    if let Some(v) = us(t.read, t.made) {
        sums.steps[set][9].push(v);
    }
    if t.late {
        sums.late[set] += 1;
    }
    // Gaps against the game's time: the frame's time since the one before
    // (pads read to pads read) in `each + 1` equal steps, from the title's
    // picture before to each of this frame's shown in turn.
    let Some((Some(read_before), shown_before)) = before else { return };
    let Some(read) = t.read else { return };
    let Some(game) = read.checked_duration_since(read_before).filter(|d| *d < Duration::from_millis(200)) else {
        return;
    };
    let step = game.as_secs_f64() / f64::from(t.each + 1);
    if let Some(first) = first {
        let due = read_before + Duration::from_secs_f64(step);
        sums.steps[set][10].push(first.saturating_duration_since(due).as_micros().min(u128::from(u32::MAX)) as u32);
    }
    let mut previous = shown_before;
    for (k, at) in t.shown.iter().enumerate() {
        let Some(at) = *at else { continue };
        // Pictures let go between are steps too.
        let missed = t.shown[..k].iter().rev().take_while(|s| s.is_none()).count();
        let want = step * (missed + 1) as f64;
        let gap = at.saturating_duration_since(previous).as_secs_f64();
        let error = ((gap - want).abs() * 1e6).round() as u32;
        sums.steps[set][8].push(error);
        if error <= 3_000 {
            sums.within_3ms[set] += 1;
        }
        previous = at;
    }
}

/// Every ~10 s: each step's p50 / p90 in ms, by the count generated.
fn line_if_due() {
    let mut s = state();
    let now = Instant::now();
    let Some(last) = s.line else {
        s.line = Some(now);
        return;
    };
    if now.duration_since(last) < Duration::from_secs(10) {
        return;
    }
    s.line = Some(now);
    let sums = std::mem::take(&mut s.sums);
    drop(s);
    let q = |v: &[u32], p: f64| -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        let mut v = v.to_vec();
        v.sort_unstable();
        f64::from(v[((v.len() - 1) as f64 * p) as usize]) / 1e3
    };
    for (each, steps) in sums.steps.iter().enumerate() {
        let frames = steps[5].len();
        if frames == 0 {
            continue;
        }
        let mut text = String::new();
        for (name, v) in STEPS.iter().zip(steps) {
            text.push_str(&format!(" {name}={:.1}/{:.1}", q(v, 0.5), q(v, 0.9)));
        }
        let gaps = steps[8].len() as u64;
        let within = if gaps == 0 { f64::NAN } else { sums.within_3ms[each] as f64 * 100.0 / gaps as f64 };
        tracing::info!(
            "  frame generation times (LARP_FG_TIMES), p50/p90 ms: generated_each={each} frames={frames} late={}{text} \
             gaps={gaps} gaps_within_3ms_pct={within:.1} lost={}",
            sums.late[each],
            sums.lost
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    #[test]
    fn a_frame_is_timed_from_its_read_and_present_to_its_pictures_and_its_gaps_against_game_time() {
        let t0 = Instant::now();
        let mut sums = Sums::default();
        // 3x: two generated and the title's; 30 ms of game time since the
        // frame before, so 10 ms steps; shown 10, 20 and 31 ms after the
        // title's picture before.
        let t = Times {
            read: Some(t0 + ms(30)),
            present: t0 + ms(50),
            each: 2,
            made: Some(t0 + ms(70)),
            shown: vec![Some(t0 + ms(72)), Some(t0 + ms(82)), Some(t0 + ms(93))],
            sent: Vec::new(),
            tick: None,
            late: false,
        };
        count(&mut sums, &t, Some((Some(t0), t0 + ms(62))));
        let steps = &sums.steps[2];
        assert_eq!(steps[0], vec![20_000]);
        assert_eq!(steps[1], vec![20_000]);
        assert_eq!(steps[2], vec![2_000]);
        assert_eq!(steps[3], vec![21_000]);
        assert_eq!(steps[5], vec![43_000]);
        assert_eq!(steps[7], vec![63_000]);
        assert_eq!(steps[8], vec![0, 0, 1_000]);
        assert_eq!(sums.within_3ms[2], 3);
        assert_eq!(steps[9], vec![40_000]);
        // First shown at 72 ms, due at 0 + 10 ms.
        assert_eq!(steps[10], vec![62_000]);
    }

    #[test]
    fn a_picture_let_go_counts_as_a_step_of_the_gap_after_it() {
        let t0 = Instant::now();
        let mut sums = Sums::default();
        let t = Times {
            read: Some(t0 + ms(30)),
            present: t0 + ms(50),
            each: 2,
            made: Some(t0 + ms(70)),
            shown: vec![Some(t0 + ms(72)), None, Some(t0 + ms(92))],
            sent: Vec::new(),
            tick: None,
            late: true,
        };
        count(&mut sums, &t, Some((Some(t0), t0 + ms(62))));
        assert_eq!(sums.steps[2][8], vec![0, 0]);
        assert_eq!(sums.late[2], 1);
    }

    #[test]
    fn without_the_frame_before_no_gap_is_counted() {
        let t0 = Instant::now();
        let mut sums = Sums::default();
        let t = Times {
            read: Some(t0),
            present: t0 + ms(20),
            each: 1,
            made: Some(t0 + ms(40)),
            shown: vec![Some(t0 + ms(41)), Some(t0 + ms(60))],
            sent: Vec::new(),
            tick: None,
            late: false,
        };
        count(&mut sums, &t, None);
        assert!(sums.steps[1][8].is_empty());
        assert_eq!(sums.steps[1][7], vec![60_000]);
    }
}
