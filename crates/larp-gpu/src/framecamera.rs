//! The camera of the picture an upscaler dispatch is for, given to Ray
//! Reconstruction (`crate::rr`) and frame generation (`crate::dlssfg`).
//!
//! Two are at hand where the title records the dispatch: its viewport
//! record in memory, and the view constants of one of its compute programs,
//! last seen by `crate::rr`. The title records its lists on several threads,
//! so the constants last seen can still be the frame's before: with them Ray
//! Reconstruction is told of every turn and move one frame late. Their
//! projection's jitter says whose they are, as each frame has another:
//! this dispatch's, and they are the picture's camera; the dispatch's
//! before, and the title's record is. The periodic line counts both
//! ([`log_line`]), with how the record stood to the constants in turns.
//!
//! `LARP_FRAME_CAMERA=0` (or `off`): Ray Reconstruction takes the constants
//! last seen and frame generation the record, whosever they are; still
//! counted.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::dlssfg::Camera;

type Axes = [[f32; 3]; 3];

/// Below this between two frames (radians, 0.05 of a degree) the camera
/// does not turn enough to tell one frame's from the next.
const TURNING: f32 = 8.7e-4;
/// Above this between two frames (radians, about 20 degrees) it is a cut.
const CUT: f32 = 0.35;
/// The furthest (metres) the record can be from the picture's camera, one
/// frame of the fastest flight apart.
const FAR_OFF: f32 = 50.0;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| from_word(std::env::var("LARP_FRAME_CAMERA").ok().as_deref()))
}

fn from_word(word: Option<&str>) -> bool {
    !word.is_some_and(|w| matches!(w.trim().to_ascii_lowercase().as_str(), "0" | "off" | "no" | "false"))
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The largest distance between the ends of two cameras' axes: near the
/// angle between them in radians, for small ones.
fn apart(a: &Axes, b: &Axes) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt())
        .fold(0.0, f32::max)
}

fn axes_of(matrix: &[[f32; 4]; 4]) -> Axes {
    [0, 1, 2].map(|row: usize| [matrix[row][0], matrix[row][1], matrix[row][2]])
}

/// The record's camera with the axes and position of the picture's view
/// constants; none where they are not plainly one camera (another view's
/// constants): axes or places well apart, or another projection.
fn with_view(record: &Camera, view: &crate::rr::View) -> Option<Camera> {
    let (was, mut now) = (axes_of(&record.matrix), axes_of(&view.view_to_world));
    // The record's third axis points back; the constants' may point ahead.
    if dot(was[2], now[2]) < 0.0 {
        now[2] = now[2].map(|v| -v);
    }
    if !was.iter().zip(&now).all(|(a, b)| dot(*a, *b) > 0.9) {
        return None;
    }
    let sy = 1.0 / (record.fov_degrees.to_radians() / 2.0).tan();
    let near = |a: f32, b: f32| (a - b).abs() <= 0.02 * b.abs();
    if !(near(view.scale[0], sy / record.aspect) && near(view.scale[1], sy)) {
        return None;
    }
    if (0..3).any(|i| (record.matrix[3][i] - view.position[i]).abs() > FAR_OFF) {
        return None;
    }
    let mut camera = *record;
    for (row, axis) in camera.matrix.iter_mut().zip(now) {
        row[..3].copy_from_slice(&axis);
    }
    camera.matrix[3][..3].copy_from_slice(&view.position);
    Some(camera)
}

/// Whose view constants they are.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Whose {
    /// This dispatch's picture's.
    This,
    /// The dispatch's before.
    Before,
    Unknown,
}

/// By the jitter (pixels) of the constants' projection and those the title
/// gave its upscaler in this dispatch and the one before; signs aside, as
/// each axis may be counted either way. Two frames in a row are alike in
/// that once a cycle: then as `last` time.
fn whose(constants: [f32; 2], now: [f32; 2], before: Option<[f32; 2]>, last: Whose) -> Whose {
    let same = |given: [f32; 2]| constants.iter().zip(given).all(|(a, b)| (a.abs() - b.abs()).abs() < 0.015);
    match (same(now), before.is_some_and(same)) {
        (true, true) => last,
        (true, false) => Whose::This,
        (false, true) => Whose::Before,
        (false, false) => Whose::Unknown,
    }
}

/// How the record stood to the picture's constants in a frame of a turn.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stood {
    /// The same camera.
    InStep,
    /// The record was the next frame's already.
    Ahead,
    /// The record was still the frame's before.
    Behind,
    /// None of these.
    Other,
}

/// The two cameras of the frame before.
#[derive(Clone, Copy)]
struct Before {
    record: Axes,
    picture: Axes,
}

/// None while the camera does not turn, or cuts.
fn stood(before: &Before, record: &Axes, picture: &Axes) -> Option<Stood> {
    let step = apart(picture, &before.picture);
    if !(TURNING..CUT).contains(&step) {
        return None;
    }
    let most = 0.15 * step;
    Some(if apart(record, picture) <= most {
        Stood::InStep
    } else if apart(&before.record, picture) <= most {
        Stood::Ahead
    } else if apart(record, &before.picture) <= most {
        Stood::Behind
    } else {
        Stood::Other
    })
}

struct State {
    before: Option<Before>,
    /// The number of the last view constants taken.
    taken: u64,
    /// The jitter of the dispatch before, and whose the constants last were.
    jitter: Option<[f32; 2]>,
    whose: Whose,
}

static STATE: Mutex<State> = Mutex::new(State { before: None, taken: 0, jitter: None, whose: Whose::Unknown });
/// Dispatches by whose the constants last seen were, then those with no new
/// ones and those whose constants were another camera's than the record.
static WHOSE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static WITHOUT: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static STOOD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// How far apart the record and the constants were in the frames of a turn,
/// millionths of a radian, summed.
static APART: AtomicU64 = AtomicU64::new(0);

/// The camera of the picture whose upscaler dispatch is being recorded, on
/// the thread that records it (once a dispatch): from the title's `record`
/// read there, the `jitter` (pixels) and the size of the render it gives.
/// None without a record, or where it is not known to be the picture's
/// (Ray Reconstruction then takes the constants as they are).
pub(crate) fn of_dispatch(record: Option<Camera>, jitter: [f32; 2], render: [u32; 2]) -> Option<Camera> {
    let record = record?;
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let jitter_before = state.jitter.replace(jitter);
    // Constants already taken for an earlier dispatch are older still.
    let Some((view, number)) = crate::rr::view_noted().filter(|&(_, number)| number != state.taken) else {
        state.before = None;
        WITHOUT.fetch_add(1, Relaxed);
        return None;
    };
    state.taken = number;
    state.whose = whose(view.jitter_pixels(render), jitter, jitter_before, state.whose);
    WHOSE[state.whose as usize].fetch_add(1, Relaxed);
    say_first(&record, &view, jitter, jitter_before, render);
    let Some(constants) = with_view(&record, &view) else {
        state.before = None;
        REFUSED.fetch_add(1, Relaxed);
        // (At a cut the frame's before is another camera's.)
        return (on() && state.whose == Whose::Before).then_some(record);
    };
    let now = Before { record: axes_of(&record.matrix), picture: axes_of(&constants.matrix) };
    if let Some(stood) = state.before.replace(now).and_then(|before| stood(&before, &now.record, &now.picture)) {
        STOOD[stood as usize].fetch_add(1, Relaxed);
        APART.fetch_add((apart(&now.record, &now.picture) * 1e6) as u64, Relaxed);
    }
    match state.whose {
        _ if !on() => None,
        Whose::This => Some(constants),
        Whose::Before => Some(record),
        Whose::Unknown => None,
    }
}

/// The first four dispatches with a jitter, as read.
fn say_first(record: &Camera, view: &crate::rr::View, jitter: [f32; 2], before: Option<[f32; 2]>, render: [u32; 2]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if jitter == [0.0; 2] || SAID.load(Relaxed) >= 4 {
        return;
    }
    SAID.fetch_add(1, Relaxed);
    tracing::info!(
        record_at = ?&record.matrix[3][..3],
        constants_at = ?view.position,
        jitter = ?jitter,
        jitter_before = ?before,
        constants_jitter = ?view.jitter_pixels(render),
        "the picture's camera: the title's record and the view constants last seen (said four times)"
    );
}

/// The periodic line, where frame generation says its own.
pub(crate) fn log_line() {
    let take = |of: &AtomicU64| of.swap(0, Relaxed);
    let [this, before, unknown] = [0, 1, 2].map(|i: usize| take(&WHOSE[i]));
    let [in_step, ahead, behind, other] = [0, 1, 2, 3].map(|i: usize| take(&STOOD[i]));
    let (without, refused, apart) = (take(&WITHOUT), take(&REFUSED), take(&APART));
    if this + before + unknown + without == 0 {
        return;
    }
    let turning = in_step + ahead + behind + other;
    tracing::info!(
        this,
        before,
        unknown,
        without,
        refused,
        turning,
        in_step,
        ahead,
        behind,
        other,
        apart_mean_deg = %format_args!("{:.3}", (apart as f64 / turning.max(1) as f64 / 1e6).to_degrees()),
        "the picture's camera (LARP_FRAME_CAMERA) since the last line: dispatches whose view constants last seen were \
         their own, the frame's before, neither's by the jitter, no new ones, another camera's; in turns, how the \
         title's record stood to those constants"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera at `at` turned by `yaw` about the third axis of the world,
    /// looking along the second: rows right, up, back.
    fn record(at: [f32; 3], yaw: f32) -> Camera {
        let (s, c) = yaw.sin_cos();
        Camera {
            matrix: [[c, s, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [s, -c, 0.0, 0.0], [at[0], at[1], at[2], 1.0]],
            near: 0.1,
            far: 5000.0,
            fov_degrees: 50.0,
            aspect: 16.0 / 9.0,
        }
    }

    /// The same camera as view constants whose third axis points ahead.
    fn view(at: [f32; 3], yaw: f32) -> crate::rr::View {
        let of = record(at, yaw);
        let mut view_to_world = of.matrix;
        view_to_world[2] = view_to_world[2].map(|v| -v);
        view_to_world[3] = [0.0, 0.0, 0.0, 1.0];
        let sy = 1.0 / 25f32.to_radians().tan();
        crate::rr::View { world_to_view: [[0.0; 4]; 4], view_to_world, position: at, scale: [sy * 9.0 / 16.0, sy], jitter: [-0.5 / 1280.0, 0.25 / 720.0] }
    }

    #[test]
    fn the_pictures_axes_and_place_replace_the_records_and_its_lens_stays() {
        let got = with_view(&record([10.0, 20.0, 30.0], 0.50), &view([10.5, 20.0, 30.0], 0.52)).expect("one camera");
        let want = record([10.5, 20.0, 30.0], 0.52);
        assert!(apart(&axes_of(&got.matrix), &axes_of(&want.matrix)) < 1e-6);
        assert_eq!(got.matrix[3], want.matrix[3]);
        assert_eq!((got.near, got.far, got.fov_degrees, got.aspect), (0.1, 5000.0, 50.0, 16.0 / 9.0));
    }

    #[test]
    fn another_views_constants_are_not_taken() {
        let of = record([0.0; 3], 0.0);
        assert!(with_view(&of, &view([0.0; 3], 1.0)).is_none(), "turned well away");
        let mut other_lens = view([0.0; 3], 0.0);
        other_lens.scale = [1.0, 1.0];
        assert!(with_view(&of, &other_lens).is_none(), "a square view");
        assert!(with_view(&of, &view([0.0, 400.0, 0.0], 0.0)).is_none(), "far off");
    }

    #[test]
    fn the_jitter_says_whose_the_constants_are() {
        let constants = view([0.0; 3], 0.0).jitter_pixels([1280, 720]);
        assert_eq!(constants, [0.25, 0.125]);
        let (same, turned, another) = ([0.25, 0.125], [-0.25, 0.125], [0.25, 0.375]);
        assert_eq!(whose(constants, same, Some(another), Whose::Unknown), Whose::This);
        assert_eq!(whose(constants, turned, None, Whose::Before), Whose::This);
        assert_eq!(whose(constants, another, Some(same), Whose::This), Whose::Before);
        assert_eq!(whose(constants, another, Some(another), Whose::This), Whose::Unknown);
        assert_eq!(whose(constants, same, Some(turned), Whose::Before), Whose::Before, "alike: as last time");
    }

    #[test]
    fn a_record_one_frame_ahead_or_behind_is_told_from_one_in_step() {
        let axes = |yaw: f32| axes_of(&record([0.0; 3], yaw).matrix);
        // The picture turns by a growing step, as a turn that starts does.
        let turn = [0.0, 0.01, 0.025, 0.045];
        let before = |record: usize, picture: usize| Before { record: axes(turn[record]), picture: axes(turn[picture]) };
        assert_eq!(stood(&before(1, 1), &axes(turn[2]), &axes(turn[2])), Some(Stood::InStep));
        assert_eq!(stood(&before(2, 1), &axes(turn[3]), &axes(turn[2])), Some(Stood::Ahead));
        assert_eq!(stood(&before(0, 1), &axes(turn[1]), &axes(turn[2])), Some(Stood::Behind));
        assert_eq!(stood(&before(0, 1), &axes(0.018), &axes(turn[2])), Some(Stood::Other));
        assert_eq!(stood(&before(1, 1), &axes(turn[1]), &axes(turn[1])), None, "standing still");
        assert_eq!(stood(&before(1, 1), &axes(1.0), &axes(1.0)), None, "a cut");
    }

    #[test]
    fn only_an_off_word_turns_it_off() {
        assert!(from_word(None) && from_word(Some("on")) && from_word(Some("1")));
        assert!(!from_word(Some(" OFF ")) && !from_word(Some("0")));
    }
}
