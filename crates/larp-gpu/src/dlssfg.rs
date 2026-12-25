//! Frame generation between the title's presented frames, by one of two
//! generators: NVIDIA's DLSS frame generation, or AMD's FSR frame
//! generation ([`crate::fsrfg`]). How many frames are generated to each of
//! the title's (none, or one to five: 2x to 6x) and by which
//! generator are asked for at any time ([`ask`], [`ask_generator`], from the
//! layer's settings: at the start and from its menu), within what the
//! generator offers ([`offered`]: DLSS up to five, FSR one); off until
//! asked. Unless one is named, DLSS generates where NGX offers frame
//! generation, else FSR where AMD's runtime does. Either generator works
//! with either of the layer's upscalers: both answer the title's upscaler
//! dispatch, which gives frame generation its inputs.
//!
//! DittoSR's generator ([`Generator::Ditto`]) is the FSR path
//! ([`crate::fsrfg`]) on DittoSR's runtime ([`crate::ffx::Library::Ditto`]),
//! one frame to each of the title's. It is named, never the default.
//!
//! DLSS's feature is NGX's frame generation, made and evaluated through the
//! same core the upscaler uses ([`crate::dlss`]); nothing of NVIDIA's is
//! linked. FSR's context is made and driven through AMD's runtime
//! ([`crate::ffx`]). Both write into the same pictures of ours, and need
//! the same three things of each of the title's frames:
//!
//! - its depth and motion vectors, which the title names in its upscaler
//!   dispatch and may write again before its present: [`dispatched`] copies
//!   them, in the title's list where the dispatch stands, into textures of
//!   ours;
//! - its camera, read from the title's viewport record at the same point
//!   (through what `apps/larp` set with [`set_camera_source`]);
//! - its final picture, which is what the title presents: [`present`].
//!
//! The title records a frame's dispatch, submits its lists and presents on
//! different threads, and it records the next frame while this one is still
//! to be presented; so what [`dispatched`] gathers waits by title list until
//! that list is submitted ([`submitted`], on the thread that also presents).
//!
//! At a present the frames between the last picture and this one are
//! generated on a list of ours and the first is shown at once; the others
//! and the title's own picture, kept in a texture of ours, are shown at
//! even steps of the title's frame time by a thread of ours ([`pacer`]).
//! The title's present call never waits for any of it.
//!
//! Where the title presents more planes than its picture (`crate::planes`:
//! its interface, of another size), frames are generated from the picture
//! alone, at its own size. The other planes are copied into textures of
//! ours at the present, since the title draws into its own again before
//! the last of the frame's pictures is shown, and every picture shown is
//! drawn over the window with those copies blended over it: the generated
//! ones carry the interface of the frame they lead up to, and no interface
//! goes through the generation.
//!
//! A count asked for is taken at the title's next present ([`switch`]),
//! the one point where nothing of ours is between two of its frames but
//! what still waits to be shown of the last, which every present catches
//! up with:
//!
//! - on: the presenting side ([`Presenting`]) is made there and the pacer
//!   started; inputs gathered before are let go, so the first frame
//!   generated to is one whose dispatch was copied after; the feature is
//!   made at the first frame with inputs;
//! - off: what waits of the last frame is caught up with, our lists are
//!   waited for, and the presenting side, the feature, our pictures and
//!   input copies are released; the title's presents go the plain way, as
//!   in a run that never had frame generation;
//! - from one count to another: the feature stays, since the count is
//!   given to it with each evaluation (`DLSSG.MultiFrameCount`), not at its
//!   making; our pictures are made again for the new count and its next
//!   evaluation starts anew;
//! - from one generator to the other: the other's feature is made at the
//!   next frame with inputs, and the one before goes once the lists that
//!   named it have run; the generation starts anew.
//!
//! A generator given up after failures ([`give_up`]) goes off at the next
//! present and stays off: a count asked of it later is not taken, and
//! [`offered`] says why; unless one is named, the other generates if it
//! can. A feature a generator refuses to make is not asked of it again
//! for the same picture, render size and flags; it steps aside meanwhile,
//! and the other does not take over.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Once, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC,
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES, ID3D12CommandAllocator, ID3D12CommandQueue, ID3D12Fence,
    ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use crate::dlss::{Map, Params, init_result_text, result_text, succeeded};
use crate::host::{Host, HostList, transition};
use crate::object::This;

/// `NVSDK_NGX_Feature_FrameGeneration`.
const NGX_FEATURE_FRAME_GENERATION: i32 = 11;

/// The most frames generated to one of the title's (a 6x rate).
const MOST_GENERATED: u32 = 5;

/// The state our input copies are in between the lists that use them.
const INPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The state our pictures (the kept frame and the generated ones) are in
/// between the lists that use them: the one every queue takes a texture in,
/// the graphics, the compute ([`Presenting::run_compute`]) and the present
/// queue, whose lists read them from it without a transition, by a copy or a
/// draw.
const PICTURE_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COMMON;

/// `LARP_FG_ASYNC=1`: larp's own generation ([`crate::mvfg`]) runs on a compute
/// queue of its own, beside the title's next frame, instead of on the
/// graphics queue ahead of it. Off: on an RTX 3060 Ti at 3x it gave 1 % more
/// title frames standing (25.1 to 26.3 against 24.9 to 26.0) and took 2.5 %
/// of them driving (23.1 against 23.7), 25/12.
static ON_COMPUTE: AtomicU32 = AtomicU32::new(u32::MAX);

fn on_compute() -> bool {
    match ON_COMPUTE.load(Relaxed) {
        u32::MAX => {
            let on = std::env::var("LARP_FG_ASYNC").is_ok_and(|v| v.trim() == "1");
            ON_COMPUTE.store(u32::from(on), Relaxed);
            on
        }
        on => on != 0,
    }
}

/// For `crate::live`.
pub(crate) fn live_compute(on: bool) {
    ON_COMPUTE.store(u32::from(on), Relaxed);
}

/// The state our copies of the planes over the picture are in between the
/// lists that use them: the one they are drawn from.
const OVER_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

/// Evaluations that fail in a row before a generator is given up for the
/// run.
const FAILURES_TO_GIVE_UP: u32 = 8;

/// The frames FSR generates to one of the title's: the one between two of
/// them (`frame-interpolation.md`).
const FSR_MOST: u32 = 1;

/// What generates the frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Generator {
    /// NVIDIA's, through NGX.
    Dlss,
    /// AMD's, through its FidelityFX runtime ([`crate::fsrfg`]).
    Fsr,
    /// The layer's own, from the title's motion vectors ([`crate::mvfg`]).
    Mvfg,
    /// DittoSR's, through its runtime, on the same path as AMD's.
    Ditto,
}

impl Generator {
    const ALL: [Generator; 4] = [Generator::Dlss, Generator::Fsr, Generator::Mvfg, Generator::Ditto];

    fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Generator::Dlss => "DLSS",
            Generator::Fsr => "FSR",
            Generator::Mvfg => "MVFG",
            Generator::Ditto => "DittoSR",
        }
    }

    /// What the card's time in its generation goes under
    /// (`crate::cardzones`).
    fn card_name(self) -> &'static str {
        match self {
            Generator::Dlss => "layer: DLSS frame generation",
            Generator::Fsr => "layer: FSR frame generation",
            Generator::Mvfg => "layer: MVFG frame generation",
            Generator::Ditto => "layer: DittoSR frame generation",
        }
    }

    /// The FidelityFX runtime of a generator on the FSR path.
    fn library(self) -> crate::ffx::Library {
        match self {
            Generator::Ditto => crate::ffx::Library::Ditto,
            _ => crate::ffx::Library::Amd,
        }
    }
}

/// The count last given to [`ask`]; under `auto` ([`COUNT_AUTO`]) the count
/// last chosen from the title's rate ([`auto_next`]).
static ASKED: AtomicU32 = AtomicU32::new(0);

/// The `frame_generation` option's value for a count that follows the
/// title's rate: `auto` ([`auto_next`]).
pub const COUNT_AUTO: u32 = 9;

/// The count is chosen from the title's rate ([`ask`] with [`COUNT_AUTO`]),
/// and for how many frames in a row the other count has been wanted.
static AUTO_ASKED: AtomicBool = AtomicBool::new(false);
static AUTO_STREAK: AtomicU32 = AtomicU32::new(0);

/// The generator last given to [`ask_generator`]: 1 DLSS, 2 FSR, 3 MVFG,
/// 4 DittoSR, 0 the default.
static ASKED_GENERATOR: AtomicU32 = AtomicU32::new(0);

/// [`prepare`]'s findings by generator: the raw hardware/driver most frames
/// each generates to one of the title's, or why it is not there.
/// (`crate::mfg::effective_max_generated` is applied dynamically so late
/// `nvngx_dlssg.dll` loads on Ada/Blackwell are never frozen at 2x.)
static OFFERED: [OnceLock<Result<u32, String>>; 4] = [const { OnceLock::new() }; 4];

/// The versions of FSR frame generation AMD's runtime offers on the card,
/// newest first; and the one it runs for the last context made.
static FSR_VERSIONS: OnceLock<Vec<String>> = OnceLock::new();
static FSR_RUNS: Mutex<Option<String>> = Mutex::new(None);

/// Why a generator was given up for the run, once it was.
static GAVE_UP: [OnceLock<String>; 4] = [const { OnceLock::new() }; 4];

/// Frame generation does without [`prepare`] only where the layer does not
/// answer the title's upscaler.
const NO_UPSCALER: &str =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";

const NO_CAMERA_HOOK: &str = "no hook for this build (the title's viewport records): no camera";

/// Why `generator` has no answer of [`prepare`]'s: the layer does not answer
/// the title's upscaler. Where that is because the generator's own runtime
/// is not there (no `fsr\` or `dlss\` folder, as with an UPDATE package
/// extracted alone), that is what is said: it is what the user can mend.
fn not_prepared(generator: Generator) -> String {
    let upscaler = match generator {
        Generator::Dlss => Some(crate::dlss::DLSS),
        Generator::Fsr => Some(crate::dlss::FSR),
        Generator::Ditto => Some(crate::dlss::DITTO),
        Generator::Mvfg => None,
    };
    no_upscaler(upscaler.and_then(crate::dlss::why_missing))
}

/// [`not_prepared`]'s words, by why the generator's runtime is not there.
fn no_upscaler(runtime: Option<&str>) -> String {
    match runtime {
        Some(why) => format!("its runtime is not there ({why}), so the layer does not answer the title's upscaler"),
        None => NO_UPSCALER.to_owned(),
    }
}

/// `generator` can generate in this run.
fn can(generator: Generator) -> bool {
    GAVE_UP[generator.index()].get().is_none() && matches!(OFFERED[generator.index()].get(), Some(Ok(_)))
}

/// The most frames `generator` can generate to one of the title's, or why
/// it cannot in this run.
fn offered_by(generator: Generator) -> Result<u32, String> {
    if let Some(why) = GAVE_UP[generator.index()].get() {
        return Err(format!("given up for the rest of the run: {why}"));
    }
    let raw = OFFERED[generator.index()].get().cloned().unwrap_or_else(|| Err(not_prepared(generator)))?;
    Ok(match generator {
        Generator::Dlss => crate::mfg::effective_max_generated(raw).clamp(1, MOST_GENERATED),
        _ => raw,
    })
}

/// The generator [`ask_generator`] named; unless it named one, DLSS where it
/// can generate, else FSR where it can.
fn chosen() -> Generator {
    match ASKED_GENERATOR.load(Relaxed) {
        1 => Generator::Dlss,
        2 => Generator::Fsr,
        3 => Generator::Mvfg,
        4 => Generator::Ditto,
        _ if !can(Generator::Dlss) && can(Generator::Fsr) => Generator::Fsr,
        _ => Generator::Dlss,
    }
}

/// The generator that generates when frames are asked for, and the most
/// frames it can generate to one of the title's (DLSS 1 to 3, FSR 1); or
/// why there is no frame generation in this run (no upscaler of the
/// layer's, no camera hook, an old driver, no AMD runtime, given up after
/// failures, ...).
pub fn offered() -> Result<(Generator, u32), String> {
    let generator = chosen();
    offered_by(generator).map(|most| (generator, most)).map_err(|why| {
        if ASKED_GENERATOR.load(Relaxed) == 0 {
            let fsr = offered_by(Generator::Fsr).err().unwrap_or_default();
            format!("DLSS: {why}; FSR: {fsr}")
        } else {
            format!("{}: {why}", generator.name())
        }
    })
}

/// Asks for `count` frames generated to each of the title's (0: off), from
/// any thread at any time; taken at the title's next present. What will be
/// generated: `count` within what [`offered`] says, 0 where it offers none.
/// [`COUNT_AUTO`]: 2 (3x) to start with, then the count the title's rate
/// wants ([`auto_next`]).
pub fn ask(count: u32) -> u32 {
    if count == COUNT_AUTO {
        if !AUTO_ASKED.swap(true, Relaxed) {
            ASKED.store(AUTO_FEW, Relaxed);
            AUTO_STREAK.store(0, Relaxed);
            tracing::info!(
                "frame generation: auto, {}x or {}x by the title's rate (LARP_FG_AUTO_FPS)",
                AUTO_FEW + 1,
                AUTO_MANY + 1
            );
        }
    } else {
        AUTO_ASKED.store(false, Relaxed);
        ASKED.store(count.min(MOST_GENERATED), Relaxed);
    }
    wanted().1
}

/// Under `auto` ([`COUNT_AUTO`]): the counts taken, 2 (3x) and 3 (4x).
const AUTO_FEW: u32 = 2;
const AUTO_MANY: u32 = 3;

/// Under `auto`: below `slow` frames a second the title's frames get
/// [`AUTO_MANY`] pictures, above `fast` [`AUTO_FEW`]; between, the count
/// stays. 20 and 24.5 unless `LARP_FG_AUTO_FPS=<slow>,<fast>` says (21 and 23
/// before 24/12: the player's sessions of 22-23/12 changed 27 to 141 times,
/// often back within ten seconds). The layer's own generator makes a third
/// picture for 0.75 ms of the card where the others take over a millisecond
/// (runs co1/co2 of 24/12): there 23.5 and 26, so that a screen of 100 Hz
/// gets close to a new picture at each of its turns up to 26 title frames.
fn auto_bounds() -> (f64, f64) {
    static BOUNDS: OnceLock<[(f64, f64); 2]> = OnceLock::new();
    let bounds = BOUNDS.get_or_init(|| {
        let text = std::env::var("LARP_FG_AUTO_FPS").ok();
        [(20.0, 24.5), (23.5, 26.0)].map(|default| auto_bounds_from(text.as_deref(), default))
    });
    bounds[usize::from(chosen() == Generator::Mvfg)]
}

fn auto_bounds_from(text: Option<&str>, default: (f64, f64)) -> (f64, f64) {
    let Some(text) = text else { return default };
    let mut parts = text.split(',').map(|p| p.trim().parse::<f64>().ok());
    match (parts.next().flatten(), parts.next().flatten(), parts.next()) {
        (Some(slow), Some(fast), None) if (5.0..=120.0).contains(&slow) && (slow..=120.0).contains(&fast) => {
            (slow, fast)
        }
        _ => {
            tracing::warn!(
                text,
                "LARP_FG_AUTO_FPS: not <slow>,<fast> frames a second (5 to 120, the slower first); {},{} kept",
                default.0,
                default.1
            );
            default
        }
    }
}

/// Under `auto`: the count to take and the frames in a row the other count
/// has been wanted, after a frame whose smoothed time between the title's
/// frames ([`frame_mean`], `mean_us`; 0: none yet) wants a count: more
/// pictures after [`AUTO_UP_FRAMES`] such frames in a row, fewer after
/// [`AUTO_DOWN_FRAMES`]; a few slow or fast frames move nothing, and each
/// change starts the generation anew ([`switch`]: a frame with nothing
/// generated from the one before), so it is not made often.
const AUTO_UP_FRAMES: u32 = 60;
const AUTO_DOWN_FRAMES: u32 = 120;

fn auto_next(was: u32, mean_us: u32, streak: u32, (slow, fast): (f64, f64)) -> (u32, u32) {
    if mean_us == 0 {
        return (was, 0);
    }
    let fps = 1e6 / f64::from(mean_us);
    let wanted = if fps < slow {
        AUTO_MANY
    } else if fps > fast {
        AUTO_FEW
    } else {
        was
    };
    if wanted == was {
        return (was, 0);
    }
    let streak = streak + 1;
    let needed = if wanted > was { AUTO_UP_FRAMES } else { AUTO_DOWN_FRAMES };
    if streak >= needed { (wanted, 0) } else { (was, streak) }
}

/// Asks for a generator (1 DLSS, 2 FSR, 3 MVFG, 4 DittoSR; `None`: the
/// default, DLSS where it can generate, else FSR), from any thread at any
/// time; taken at the title's next present.
pub fn ask_generator(which: Option<u32>) {
    ASKED_GENERATOR.store(
        match which {
            Some(n @ (1..=4)) => n,
            _ => 0,
        },
        Relaxed,
    );
}

/// For the settings menu: how frame generation stands against what was
/// asked for, and which generator generates; empty while none is asked for.
pub fn status() -> String {
    let asked = asked();
    if asked == 0 {
        return String::new();
    }
    if let Some(said) = crate::slfg::status() {
        return said;
    }
    let (generator, most) = match offered() {
        Ok(found) => found,
        Err(why) => return larp_core::i18n::format("status.not_there", &[&why]),
    };
    // The layer's upscaler, whose dispatch gives the inputs: as the title
    // was last told, without fixing what it is told first.
    if !crate::dlss::on() {
        return larp_core::i18n::text("status.fg_needs_upscaler").to_owned();
    }
    let count = asked.min(most);
    let mut said = if (running(), generated_each()) != (Some(generator), count) {
        larp_core::i18n::format("status.fg_next_present", &[&generator.name()])
    } else {
        match generator {
            Generator::Dlss => larp_core::i18n::format("status.fg_dlss_active", &[&count, &(count + 1)]),
            Generator::Fsr => larp_core::i18n::format("status.fg_fsr_active", &[&count, &(count + 1), &fsr_version()]),
            Generator::Mvfg => larp_core::i18n::format("status.fg_mvfg_active", &[&count, &(count + 1)]),
            Generator::Ditto => larp_core::i18n::format("status.fg_ditto_active", &[&count, &(count + 1)]),
        }
    };
    if asked > most {
        said.push(' ');
        said.push_str(&larp_core::i18n::format("status.fg_most", &[&(most + 1)]));
    }
    if generator == Generator::Dlss
        && let Some(note) = crate::mfg::status_note()
    {
        said.push(' ');
        said.push_str(&note);
    }
    said
}

/// The version of FSR frame generation that runs: the one AMD's runtime
/// named for the last context made, else the newest it offers, which it
/// makes unless told otherwise.
fn fsr_version() -> String {
    held(&FSR_RUNS).clone().unwrap_or_else(|| {
        FSR_VERSIONS.get().and_then(|v| v.first()).map_or_else(|| "?".to_owned(), |v| format!("{v} (offered)"))
    })
}

/// What was asked for.
fn asked() -> u32 {
    ASKED.load(Relaxed)
}

/// The generator asked for, and the count asked for within what it offers.
fn wanted() -> (Generator, u32) {
    let generator = chosen();
    match offered_by(generator) {
        Ok(most) if can(generator) => (generator, asked().min(most)),
        _ => (generator, 0),
    }
}

/// The frames generated to each of the title's as of its last present (0:
/// off), and the generator (its index and one; 0: off); changed only by
/// [`switch`], under the lock of [`PRESENTING`], which holds a presenting
/// side exactly while they are not 0.
static GENERATED_EACH: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicU32 = AtomicU32::new(0);

/// The frames generated to each of the title's now (0: off).
pub fn generated_each() -> u32 {
    GENERATED_EACH.load(Relaxed)
}

/// The generator that generates now.
pub fn running() -> Option<Generator> {
    Generator::ALL.into_iter().find(|g| g.index() as u32 + 1 == RUNNING.load(Relaxed))
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's camera for the frame it is drawing: its camera matrix (rows
/// right, up, back and position in the world; a point of the camera's
/// space times the matrix is the point in the world) and its projection's
/// near and far distance, vertical field of view in degrees and aspect.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub matrix: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub fov_degrees: f32,
    pub aspect: f32,
}

static CAMERA_SOURCE: OnceLock<fn() -> Option<Camera>> = OnceLock::new();

/// Sets what reads the title's camera on the thread that records its
/// upscaler dispatch. Without one no frame is generated.
pub fn set_camera_source(source: fn() -> Option<Camera>) {
    let _ = CAMERA_SOURCE.set(source);
}

/// The title's camera record as it stands on the calling thread, which
/// records its upscaler dispatch.
pub(crate) fn camera_record() -> Option<Camera> {
    CAMERA_SOURCE.get().and_then(|read| read())
}

/// Whether a camera's lens is the one a dispatch names: its planes, and its
/// vertical field of view in radians.
pub(crate) fn is_of_dispatch(camera: &Camera, planes: [f32; 2], fov: f32, depth_inverted: bool) -> bool {
    View::of_dispatch(camera, planes, fov, depth_inverted).is_some()
}

/// Asks each generator whether it is there, and keeps the answers for
/// [`offered`]: NGX, once [`crate::dlss::prepare`] made it ready, and AMD's
/// runtime, once [`crate::ffx::prepare`] loaded it. The lines to print:
/// each generator's answer, and what frame generation starts with.
pub fn prepare() -> Vec<String> {
    let mut lines = Vec::new();
    for generator in Generator::ALL {
        let _ = OFFERED[generator.index()].get_or_init(|| match generator {
            Generator::Dlss => available_dlss(),
            Generator::Fsr => available_fsr(),
            Generator::Mvfg => available_mvfg(),
            Generator::Ditto => available_ditto(),
        });
        let found = offered_by(generator);
        let name = generator.name();
        lines.push(match found {
            Ok(most) => format!(
                "frame generation by {name} available: at most {most} generated to each frame of the title ({}x){}",
                most + 1,
                match generator {
                    Generator::Dlss | Generator::Mvfg | Generator::Ditto => String::new(),
                    Generator::Fsr => format!("; versions {}", FSR_VERSIONS.get().map_or(String::new(), |v| v.join(", "))),
                }
            ),
            Err(why) => format!("frame generation by {name} not there: {why}"),
        });
    }
    let ((generator, start), asked) = (wanted(), asked());
    let name = generator.name();
    lines.push(format!(
        "frame generation {}; changed in the layer's menu, made at the first present it is on for",
        match start {
            0 => "off at the start".to_owned(),
            n if n < asked => format!("by {name} at the start, {n} generated to each frame ({}x; asked {}x)", n + 1, asked + 1),
            n => format!("by {name} at the start, {n} generated to each frame ({}x)", n + 1),
        },
    ));
    lines
}

/// The most frames NGX's feature generates to one of the title's, or why
/// it is not there.
fn available_dlss() -> Result<u32, String> {
    let ngx = crate::dlss::ngx().ok_or("NGX is not ready (DLSS's line says why)")?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let _held = crate::dlss::lock();
    let mut caps = std::ptr::null_mut();
    // SAFETY: the core's export; it writes the map's pointer.
    let result = unsafe { (ngx.capability)(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!(
            "NGX gave no capability parameters ({})",
            result_text(result)
        ));
    }
    let map = Map { params: caps, layout: ngx.layout };
    let available = map.get_i32(c"FrameGeneration.Available");
    let old_driver = map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"FrameGeneration.FeatureInitResult");
    let driver = (map.get_u32(c"FrameGeneration.MinDriverVersionMajor"), map.get_u32(c"FrameGeneration.MinDriverVersionMinor"));
    let most = map.get_u32(c"DLSSG.MultiFrameCountMax");
    // SAFETY: a map from the capability call, which the caller destroys.
    unsafe { (ngx.destroy)(caps) };
    if old_driver.is_some_and(|v| v != 0) {
        return Err(format!("frame generation needs a newer driver (at least {:?}.{:?})", driver.0, driver.1));
    }
    if available != Some(1) {
        return Err(format!(
            "frame generation is not available (FrameGeneration.Available {available:?}, FeatureInitResult \
             {}; the model nvngx_dlssg.dll is looked for in {})",
            init_result_text(init_result),
            models_place(crate::dlss::model_folder().is_some())
        ));
    }
    if let Some(note) = count_note(most, crate::dlss::model_folder().is_some(), dlssg_version) {
        tracing::info!("{note}");
    }
    crate::mfg::try_unlock_loaded_providers();
    Ok(most.unwrap_or(1).clamp(1, MOST_GENERATED))
}

/// Where NGX looks for the model `nvngx_dlssg.dll`, as a message says it:
/// `folder_named` is whether `LARP_DLSS_PATH` names a model folder
/// (`crate::dlss::model_folder`); without one NGX has the program's own.
fn models_place(folder_named: bool) -> &'static str {
    let named = folder_named;
    if named {
        "the model folder LARP_DLSS_PATH"
    } else {
        "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
    }
}

/// What is said where NGX reports no maximum of generated frames and 1 is
/// taken: `most` is its `DLSSG.MultiFrameCountMax`, none where it has none.
/// Nothing where it reports one. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for a note.
fn count_note(
    most: Option<u32>,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    most.is_none().then(|| {
        format!(
            "frame generation by DLSS: NGX reports no maximum number of generated frames \
             (DLSSG.MultiFrameCountMax), so at most 1 is generated to each frame of the title (2x)\n  3x and 4x may \
             need a newer nvngx_dlssg.dll in {}; {}",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

/// The file version of a program file (a DLL), as its version resource
/// holds it: major, minor, build and revision. Read from the resource's
/// `VS_FIXEDFILEINFO`, found by its signature with the structure version
/// 1.0 behind it (`verrsrc.h`); the signature alone is also in the code of
/// a file that reads version resources itself.
pub(crate) fn file_version(file: &[u8]) -> Option<[u16; 4]> {
    // The signature, then the structure's version where the whole is sought.
    let start = [0xFEEF_04BD_u32.to_le_bytes(), 0x0001_0000_u32.to_le_bytes()].concat();
    let at = file.windows(start.len()).position(|w| w == start)?;
    let u32_at = |at: usize| Some(u32::from_le_bytes(file.get(at..at + 4)?.try_into().ok()?));
    let (most, least) = (u32_at(at + 8)?, u32_at(at + 12)?);
    Some([
        (most >> 16) as u16,
        most as u16,
        (least >> 16) as u16,
        least as u16,
    ])
}

/// What a message says of the version of DLSS frame generation's model,
/// `nvngx_dlssg.dll`: `loaded` is the version of the file the process has
/// loaded by that name, `in_folder` that of the file in the model folder.
/// NGX may load a model from elsewhere (one it downloaded, under a name of
/// its own), so only a loaded file's version is said to be the one in use.
fn dlssg_version_said(loaded: Option<[u16; 4]>, in_folder: Option<[u16; 4]>) -> String {
    let dotted = |v: [u16; 4]| format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3]);
    match (loaded, in_folder) {
        (Some(version), _) => format!("the nvngx_dlssg.dll loaded is version {}", dotted(version)),
        (None, Some(version)) => format!(
            "the nvngx_dlssg.dll in the model folder is version {}; NGX may have loaded another",
            dotted(version)
        ),
        (None, None) => {
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known".to_owned()
        }
    }
}

/// [`dlssg_version_said`] of this process and its model folder; the
/// folder's file is read only where none is loaded.
fn dlssg_version() -> String {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const FILE: &str = "nvngx_dlssg.dll";
    let loaded = || {
        let name: Vec<u16> = FILE.encode_utf16().chain(Some(0)).collect();
        // SAFETY: a terminated name.
        let module = unsafe { GetModuleHandleW(name.as_ptr()) };
        if module.is_null() {
            return None;
        }
        let mut path = [0u16; 1024];
        // SAFETY: a module's handle and a buffer of the length given.
        let length =
            unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        // The whole buffer: a path cut short.
        let path = path
            .get(..length)
            .filter(|p| !p.is_empty() && p.len() < 1024)?;
        file_version(&std::fs::read(std::ffi::OsString::from_wide(path)).ok()?)
    };
    let in_folder = || {
        let folder = crate::dlss::model_folder()?;
        file_version(&std::fs::read(std::path::Path::new(&folder).join(FILE)).ok()?)
    };
    let loaded = loaded();
    let in_folder = if loaded.is_none() { in_folder() } else { None };
    dlssg_version_said(loaded, in_folder)
}

#[cfg(test)]
mod dlssg_version_tests {
    use super::{NO_UPSCALER, count_note, dlssg_version, dlssg_version_said, file_version, models_place, no_upscaler};

    /// A `VS_FIXEDFILEINFO` up to its file version.
    fn fixed(structure: u32, version: [u16; 4]) -> Vec<u8> {
        let [major, minor, build, revision] = version.map(u32::from);
        [
            0xFEEF_04BD,
            structure,
            (major << 16) | minor,
            (build << 16) | revision,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
    }

    /// #4191: with no `fsr\` folder the menu said only that the layer does
    /// not answer the title's upscaler, not that the runtime is missing.
    #[test]
    fn a_generator_not_prepared_says_why_its_runtime_is_not_there() {
        let said = no_upscaler(Some("no fsr/amd_fidelityfx_loader_dx12.dll"));
        assert!(said.starts_with("its runtime is not there (no fsr/amd_fidelityfx_loader_dx12.dll)"), "{said}");
        assert_eq!(no_upscaler(None), NO_UPSCALER);
    }

    #[test]
    fn a_file_version_is_read_from_the_version_resource() {
        let mut file = vec![0x4D, 0x5A, 0x90, 0x00, 0x03];
        file.extend(fixed(0x0001_0000, [310, 2, 1, 0]));
        file.extend([0u8; 16]);
        assert_eq!(file_version(&file), Some([310, 2, 1, 0]));
    }

    /// The driver's `nvngx_dlssg.dll` 310.2.1 has the signature three times
    /// in its code before its resource, each with other bytes behind it.
    #[test]
    fn the_signature_in_code_before_the_resource_is_passed_over() {
        let mut file = fixed(0x00D8_850F, [442, 0, 18432, 0]);
        file.extend([0xCC; 3]);
        file.extend(fixed(0x0001_0000, [310, 9, 16, 0]));
        assert_eq!(file_version(&file), Some([310, 9, 16, 0]));
    }

    #[test]
    fn a_file_without_a_version_resource_has_no_version() {
        assert_eq!(file_version(b"MZ, and nothing of a version"), None);
        assert_eq!(file_version(&fixed(0x00D8_850F, [442, 0, 18432, 0])), None);
        // The resource cut short of its version.
        assert_eq!(
            file_version(&fixed(0x0001_0000, [310, 2, 1, 0])[..12]),
            None
        );
        assert_eq!(file_version(&[]), None);
    }

    #[test]
    fn the_loaded_file_is_the_one_whose_version_is_said_to_be_in_use() {
        let said = dlssg_version_said(Some([310, 2, 1, 0]), Some([310, 9, 16, 0]));
        assert_eq!(said, "the nvngx_dlssg.dll loaded is version 310.2.1.0");
    }

    #[test]
    fn the_folders_file_is_not_said_to_be_the_one_in_use() {
        let said = dlssg_version_said(None, Some([310, 9, 16, 0]));
        assert_eq!(
            said,
            "the nvngx_dlssg.dll in the model folder is version 310.9.16.0; NGX may have loaded another"
        );
    }

    #[test]
    fn no_file_found_is_said_so() {
        let said = dlssg_version_said(None, None);
        assert_eq!(
            said,
            "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known"
        );
    }

    /// Whatever this process and its environment have, one of the three is said.
    #[test]
    fn something_is_said_of_this_process() {
        let said = dlssg_version();
        assert!(said.contains("nvngx_dlssg.dll"), "{said}");
    }

    #[test]
    fn a_missing_most_count_is_noted_with_the_models_version() {
        let note = count_note(None, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("a note");
        assert!(
            note.contains("at most 1 is generated to each frame of the title (2x)"),
            "{note}"
        );
        assert!(note.starts_with("frame generation by DLSS: "), "{note}");
        assert!(note.contains("DLSSG.MultiFrameCountMax"), "{note}");
        assert!(
            note.contains("3x and 4x may need a newer nvngx_dlssg.dll"),
            "{note}"
        );
        assert!(
            note.ends_with(
                "in the model folder LARP_DLSS_PATH; the nvngx_dlssg.dll loaded is version 310.2.1.0"
            ),
            "{note}"
        );
    }

    #[test]
    fn without_a_model_folder_the_note_names_the_programs_own() {
        let note =
            count_note(None, false, || "its version is not known".to_owned()).expect("a note");
        assert!(
            note.ends_with(
                "nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder; its version is not known"
            ),
            "{note}"
        );
        assert!(!note.contains("the model folder LARP_DLSS_PATH"), "{note}");
    }

    #[test]
    fn the_models_place_is_the_folder_named_or_the_programs_own() {
        assert_eq!(models_place(true), "the model folder LARP_DLSS_PATH");
        assert_eq!(
            models_place(false),
            "larp.exe's folder, as LARP_DLSS_PATH names no model folder"
        );
    }

    #[test]
    fn a_most_count_ngx_reports_is_not_noted_and_no_file_is_read() {
        for most in [1, 3] {
            assert_eq!(
                count_note(Some(most), true, || panic!("the version was asked for")),
                None
            );
            assert_eq!(
                count_note(Some(most), false, || panic!("the version was asked for")),
                None
            );
        }
    }
}

/// The most frames FSR generates to one of the title's, or why it is not
/// there: AMD's runtime, and a version of its frame generation for the card.
/// The layer's own generator needs only the frame's inputs, which come with the title's upscaler dispatch.
fn available_mvfg() -> Result<u32, String> {
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(crate::mvfg::MOST)
}

fn available_fsr() -> Result<u32, String> {
    let amd = crate::ffx::Library::Amd;
    crate::ffx::prepare(amd).map_err(|why| format!("AMD's FidelityFX runtime is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    let versions: Vec<String> =
        crate::ffx::versions(amd, crate::ffx::CREATE_FRAMEGENERATION).into_iter().map(|(_, name)| name).collect();
    if versions.is_empty() {
        return Err("AMD's FidelityFX runtime offers no frame generation on this card".to_owned());
    }
    let _ = FSR_VERSIONS.set(versions);
    Ok(FSR_MOST)
}

/// The most frames DittoSR generates to one of the title's, or why it is
/// not there: its runtime. It lists no frame generation versions; whether
/// it makes a context (its ini's `frame_gen=1`) is found when one is made.
fn available_ditto() -> Result<u32, String> {
    crate::ffx::prepare(crate::ffx::Library::Ditto).map_err(|why| format!("DittoSR is not there: {why}"))?;
    if CAMERA_SOURCE.get().is_none() {
        return Err(NO_CAMERA_HOOK.to_owned());
    }
    Ok(FSR_MOST)
}

/// What the layer's answer to the title's upscaler dispatch (DLSS's or
/// FSR's) knows of the frame.
pub(crate) struct Dispatched {
    /// The title's depth and motion vector textures.
    pub depth: This,
    pub vectors: This,
    pub render: [u32; 2],
    pub upscale: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// As passed to the upscaler, in render pixels.
    pub jitter: [f32; 2],
    pub reset: bool,
    /// The two plane distances of the description (the title swaps them
    /// when its depth is inverted) and its vertical field of view, radians.
    pub planes: [f32; 2],
    pub fov: f32,
    pub depth_inverted: bool,
    pub vectors_jittered: bool,
    pub vectors_at_output: bool,
    /// The picture's camera (`crate::framecamera`), else the title's record
    /// as it stood ([`camera_record`]).
    pub camera: Option<Camera>,
}

/// Our copies of a frame's depth and motion vectors. Whoever names them in
/// a list holds a share until the list has run.
struct InputCopies {
    depth: ID3D12Resource,
    vectors: ID3D12Resource,
    /// Width, height and format of the title's two textures.
    made_for: [(u64, u32, i32); 2],
}

/// A frame's inputs, from its dispatch to its present.
struct Inputs {
    copies: Arc<InputCopies>,
    render: [u32; 2],
    /// The part of the motion vector texture the frame uses.
    vectors_size: [u32; 2],
    vectors_scale: [f32; 2],
    jitter: [f32; 2],
    reset: bool,
    planes: [f32; 2],
    fov: f32,
    depth_inverted: bool,
    vectors_jittered: bool,
    vectors_at_output: bool,
    camera: Option<Camera>,
    /// The look input the title had taken when the camera was read
    /// (`crate::framewarp`).
    consumed: crate::framewarp::ConsumedInput,
}

static COPIES: Mutex<Option<Arc<InputCopies>>> = Mutex::new(None);

/// Inputs by the title list their dispatch was recorded into, until that
/// list is submitted; and whether there are any.
static PENDING: Mutex<Vec<(usize, Inputs)>> = Mutex::new(Vec::new());
static PENDING_ANY: AtomicBool = AtomicBool::new(false);

/// The inputs of the dispatch last submitted, until a present takes them.
static SUBMITTED: Mutex<Option<Inputs>> = Mutex::new(None);

// Since the last report.
/// By generator ([`Generator::index`]).
static GENERATED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static PRESENTED: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAMES: AtomicU64 = AtomicU64::new(0);
/// By generator.
static FAILED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NO_CAMERA: AtomicU64 = AtomicU64::new(0);
static STEPPED_ASIDE: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
/// Since the last pacing line ([`log_pacing`]): presents of ours that took
/// over 2 ms in the call and the longest (µs); title frames the brake held,
/// how long in all and the longest (µs).
static PRESENT_SLOW: AtomicU64 = AtomicU64::new(0);
static PRESENT_LONGEST_US: AtomicU64 = AtomicU64::new(0);
static BRAKED: AtomicU64 = AtomicU64::new(0);
static BRAKED_US: AtomicU64 = AtomicU64::new(0);
static BRAKED_LONGEST_US: AtomicU64 = AtomicU64::new(0);
static COPIED: AtomicU64 = AtomicU64::new(0);
static UNSUBMITTED: AtomicU64 = AtomicU64::new(0);
/// Since the start; by generator.
static FEATURES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static COPIES_MADE: AtomicU64 = AtomicU64::new(0);

fn describe(texture: &ID3D12Resource) -> (D3D12_RESOURCE_DESC, (u64, u32, i32)) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    (desc, (desc.Width, desc.Height, desc.Format.0))
}

/// A texture of ours like `desc`, in `state`.
pub(crate) fn texture(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    match unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made.inspect(|t| {
            crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t);
            crate::residency::set_resource(&host.device, t, crate::residency::Priority::Critical);
        }),
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    error = %e,
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    "frame generation: a texture of ours could not be made (said once)"
                );
            }
            None
        }
    }
}

/// Our copies for a depth and a motion vector texture of the title: the
/// ones there are if they fit, else new ones.
fn input_copies(depth: &ID3D12Resource, vectors: &ID3D12Resource) -> Option<Arc<InputCopies>> {
    let (depth_desc, depth_key) = describe(depth);
    let (vectors_desc, vectors_key) = describe(vectors);
    let mut slot = held(&COPIES);
    if let Some(copies) = slot.as_ref().filter(|c| c.made_for == [depth_key, vectors_key]) {
        return Some(copies.clone());
    }
    // As the title's, less what only its own use needs: a copy is written
    // by copies and read by the feature.
    let like = |mut desc: D3D12_RESOURCE_DESC| {
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        desc
    };
    let made = Arc::new(InputCopies {
        depth: texture(&like(depth_desc), INPUT_REST)?,
        vectors: texture(&like(vectors_desc), INPUT_REST)?,
        made_for: [depth_key, vectors_key],
    });
    COPIES_MADE.fetch_add(1, Relaxed);
    tracing::debug!(
        depth = format_args!("{}x{} format {}", depth_key.0, depth_key.1, depth_key.2),
        motion_vectors = format_args!("{}x{} format {}", vectors_key.0, vectors_key.1, vectors_key.2),
        "frame generation: copies of the frame's depth and motion vectors made"
    );
    *slot = Some(made.clone());
    Some(made)
}

/// What the card's time in [`dispatched`]'s copies goes under
/// (`crate::cardzones`).
pub(crate) const CARD_INPUTS: &str = "layer: frame generation's copies of depth and motion vectors";

/// The title's upscaler dispatch was answered on `list`, the host side of
/// `title_list`: the frame's depth and motion vectors are copied where the
/// dispatch stands, and its camera is read.
pub(crate) fn dispatched(list: &HostList, title_list: This, d: &Dispatched) {
    // Streamline's frame generation (`crate::slfg`) tags the same copies;
    // Frame Warp (`crate::framewarp`) reads the depth and the camera.
    if generated_each() == 0 && !(crate::slfg::live() && asked() != 0) && !crate::framewarp::active() {
        return;
    }
    let _zone = larp_tracy::zone!("frame generation: copy the frame's inputs");
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return;
    };
    let Some(copies) = input_copies(depth, vectors) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    crate::cardzones::own(list, CARD_INPUTS);
    // SAFETY: an open host list; the title's two textures in the layouts
    // it hands them to its upscaler in, which shaders read and so a copy
    // may (`crate::barriers`); our two, which every list leaves in their
    // state of rest.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
            transition(&copies.vectors, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyResource(&copies.depth, depth);
        list.list.CopyResource(&copies.vectors, vectors);
        list.list.ResourceBarrier(&[
            transition(&copies.depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
            transition(&copies.vectors, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
        ]);
    }
    list.hold(Box::new(copies.clone()));
    COPIED.fetch_add(1, Relaxed);
    let inputs = Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: d.camera,
        consumed: crate::framewarp::snapshot_consumed(),
    };
    if crate::framewarp::active() {
        let view = inputs.camera.as_ref().filter(|_| !inputs.reset).and_then(|c| View::of(c, &inputs));
        crate::framewarp::publish_view(view, inputs.consumed);
    }
    let key = title_list as usize;
    let mut pending = held(&PENDING);
    // A list may record another upscaler dispatch before it is submitted.
    pending.retain(|(k, _)| *k != key);
    if pending.len() >= 8 {
        pending.remove(0);
        UNSUBMITTED.fetch_add(1, Relaxed);
    }
    pending.push((key, inputs));
    PENDING_ANY.store(true, Relaxed);
}

/// The inputs of the dispatch last submitted, with its camera, for Frame
/// Warp's present without frame generation (`crate::framewarp`); none while
/// frame generation runs (its present takes them).
pub(crate) fn take_for_framewarp() -> Option<crate::framewarp::WarpFrameInputs> {
    if generated_each() != 0 {
        return None;
    }
    let inputs = held(&SUBMITTED).take()?;
    let view = inputs.camera.as_ref().and_then(|c| View::of(c, &inputs))?;
    Some(crate::framewarp::WarpFrameInputs {
        depth: inputs.copies.depth.clone(),
        depth_size: inputs.render,
        depth_inverted: inputs.depth_inverted,
        reset: inputs.reset,
        view,
        consumed: inputs.consumed,
    })
}

fn take_pending<T>(pending: &mut Vec<(usize, T)>, list: usize) -> Option<T> {
    let index = pending.iter().position(|(key, _)| *key == list)?;
    Some(pending.remove(index).1)
}

/// The title discards this recording on list reset or destruction. Inputs
/// already moved to SUBMITTED still belong to the upcoming present.
pub(crate) fn discard_recording(list: This) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    let _ = take_pending(&mut pending, list as usize);
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

/// The title submits `lists`, in this order, on the thread that presents:
/// on the card's queue now, or held by their queue and run by the next
/// present at the latest (`crate::queue::release_held`).
pub(crate) fn submitted(lists: &[This]) {
    if !PENDING_ANY.load(Relaxed) {
        return;
    }
    let mut pending = held(&PENDING);
    for &list in lists {
        if let Some(mut inputs) = take_pending(&mut pending, list as usize) {
            let mut submitted = held(&SUBMITTED);
            // A dispatch no present took: its reset still counts.
            inputs.reset |= submitted.as_ref().is_some_and(|earlier| earlier.reset);
            *submitted = Some(inputs);
        }
    }
    PENDING_ANY.store(!pending.is_empty(), Relaxed);
}

#[cfg(test)]
#[test]
fn a_discarded_recording_has_no_inputs_when_its_list_is_reused() {
    let mut pending = vec![(1, "discarded recording"), (2, "another list")];
    assert_eq!(take_pending(&mut pending, 1), Some("discarded recording"));
    assert_eq!(take_pending(&mut pending, 1), None);
    assert_eq!(take_pending(&mut pending, 2), Some("another list"));
}

pub(crate) type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

fn single(m: &M4) -> [[f32; 4]; 4] {
    m.map(|row| row.map(|v| v as f32))
}

/// A camera as the feature wants it. Vectors are rows and a matrix stands
/// to their right, as in the title: translation in the fourth row.
#[derive(Clone, Copy, Debug)]
pub(crate) struct View {
    /// Camera space to the world, and back.
    pub(crate) to_world: M4,
    pub(crate) from_world: M4,
    /// Camera space to clip space without jitter, and back.
    pub(crate) to_clip: M4,
    pub(crate) from_clip: M4,
    pub(crate) near: f32,
    pub(crate) far: f32,
    /// Radians.
    pub(crate) fov: f32,
    pub(crate) aspect: f32,
}

impl View {
    /// From the title's camera, if it is one: finite, its axes of length
    /// one and at right angles, and its projection the one the dispatch
    /// names.
    fn of(camera: &Camera, inputs: &Inputs) -> Option<View> {
        View::of_dispatch(camera, inputs.planes, inputs.fov, inputs.depth_inverted)
    }

    /// [`View::of`], from what it reads of the dispatch: its two planes, its
    /// field of view in radians and whether its depth is inverted.
    fn of_dispatch(camera: &Camera, planes: [f32; 2], dispatch_fov: f32, depth_inverted: bool) -> Option<View> {
        let m = camera.matrix;
        let axis = |i: usize| [f64::from(m[i][0]), f64::from(m[i][1]), f64::from(m[i][2])];
        let (right, up, back, at) = (axis(0), axis(1), axis(2), axis(3));
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let all = [right, up, back, at];
        if !all.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let unit = |a: [f64; 3]| (dot(a, a) - 1.0).abs() < 0.02;
        let square = |a: [f64; 3], b: [f64; 3]| dot(a, b).abs() < 0.02;
        if !(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right)) {
            return None;
        }
        // Whichever way round the record has them (the title swaps the
        // dispatch's two when its depth is inverted).
        let (near, far) = (f64::from(camera.near.min(camera.far)), f64::from(camera.near.max(camera.far)));
        let fov = f64::from(camera.fov_degrees).to_radians();
        let aspect = f64::from(camera.aspect);
        if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
            return None;
        }
        // The dispatch's planes and field of view come from this record.
        let (least, most) = (f64::from(planes[0].min(planes[1])), f64::from(planes[0].max(planes[1])));
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(b.abs());
        if !(close(near, least) && close(far, most) && close(fov, f64::from(dispatch_fov))) {
            return None;
        }
        let to_world = [
            [right[0], right[1], right[2], 0.0],
            [up[0], up[1], up[2], 0.0],
            [back[0], back[1], back[2], 0.0],
            [at[0], at[1], at[2], 1.0],
        ];
        // The inverse of a rotation and a translation.
        let from_world = [
            [right[0], up[0], back[0], 0.0],
            [right[1], up[1], back[1], 0.0],
            [right[2], up[2], back[2], 0.0],
            [-dot(at, right), -dot(at, up), -dot(at, back), 1.0],
        ];
        // The camera looks down its negative third axis; depth runs from 0
        // at the near plane to 1 at the far one, or the other way round.
        let (sx, sy) = (1.0 / ((fov / 2.0).tan() * aspect), 1.0 / (fov / 2.0).tan());
        let (a, b) = if depth_inverted {
            (near / (far - near), near * far / (far - near))
        } else {
            (far / (near - far), near * far / (near - far))
        };
        let to_clip = [[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]];
        let from_clip = [[1.0 / sx, 0.0, 0.0, 0.0], [0.0, 1.0 / sy, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, -1.0, a / b]];
        Some(View { to_world, from_world, to_clip, from_clip, near: near as f32, far: far as f32, fov: fov as f32, aspect: aspect as f32 })
    }

    /// This camera's clip space to `other`'s.
    fn clip_to_clip_of(&self, other: &View) -> M4 {
        mul(&mul(&mul(&self.from_clip, &self.to_world), &other.from_world), &other.to_clip)
    }

    /// The camera in the world: its right, up and forward axes and its
    /// position.
    fn axes(&self) -> [[f32; 3]; 4] {
        let row = |i: usize, sign: f64| [0, 1, 2].map(|j| (self.to_world[i][j] * sign) as f32);
        [row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)]
    }
}

/// A list of ours and its allocator, our fence's value behind its last
/// run, and that run's marks for the card's time.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
    zones: crate::cardzones::OwnerLanded,
}

/// What the card's time goes under (`crate::cardzones`) in the list that
/// generates, before the generation; and in a list that shows a picture.
const CARD_KEPT: &str = "layer: frame generation's copies of the title's picture";
const CARD_SHOWN: &str = "layer: frame generation's pictures into the window";

/// Of lists whose last runs our fence was signalled `sent` behind (0: never
/// run), the places of those that have run by the fence's value `finished`,
/// in the order they ran.
fn ran_in_order(sent: impl Iterator<Item = u64>, finished: u64) -> Vec<usize> {
    let mut ran: Vec<(u64, usize)> = sent
        .enumerate()
        .filter(|&(_, sent)| sent != 0 && sent <= finished)
        .map(|(place, sent)| (sent, place))
        .collect();
    ran.sort_unstable();
    ran.into_iter().map(|(_, place)| place).collect()
}

/// The pictures of ours a frame goes through: the title's own, kept until
/// it is shown, and the generated ones; and our copies of the planes the
/// title lays over its picture, each with the format it is read in.
struct Pictures {
    kept: ID3D12Resource,
    generated: Vec<ID3D12Resource>,
    over: Vec<(ID3D12Resource, DXGI_FORMAT)>,
    made_for: (u32, u32, i32),
    /// Width, height and format of each of the title's planes over it.
    over_for: Vec<(u64, u32, i32)>,
}

/// What a generator's feature is made for: one is made again when any of
/// it changes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Made {
    generator: Generator,
    /// The pictures' width, height and format.
    picture: (u32, u32, i32),
    render: [u32; 2],
    /// FSR's creation flags ([`crate::fsrfg::flags`]); 0 for DLSS.
    flags: u32,
}

/// A generator's feature: NGX's, or AMD's context.
struct Feature {
    of: Of,
    made_for: Made,
}

enum Of {
    Ngx(NgxFeature),
    Fsr(crate::fsrfg::Context),
    Mvfg(crate::mvfg::Context),
}

/// NGX's feature and the map it is evaluated with.
struct NgxFeature {
    handle: usize,
    params: usize,
}

impl Drop for NgxFeature {
    fn drop(&mut self) {
        let Some(ngx) = crate::dlss::ngx() else { return };
        let _held = crate::dlss::lock();
        // SAFETY: a handle and a map from the core; every list of ours that
        // evaluated the feature has run ([`Presenting::retire`], or waited
        // for when frame generation goes off: [`switch`]).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = %result_text(result), "DLSS frame generation: the feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
    }
}

/// One of our pictures to show.
#[derive(Clone, Copy, PartialEq)]
enum Shown {
    Generated(usize),
    Kept,
}

/// The pacer looks again this often while it waits for the card.
const POLL: Duration = Duration::from_micros(500);

/// What the pacer does next with the frame it shows ([`pacer`]), whose
/// pictures are the generated ones (`0..each`) and then the title's own
/// (`each`): `next` is the one not shown yet; `base` when the card put the
/// first in the window (none until it has); `last` when the picture before
/// was shown; `step` the time between two; `lead` how long a picture takes
/// from being sent to being in the window, by which the others are sent
/// ahead of their steps; `behind` whether the next frame's pictures are
/// made already (or more frames wait): what is left of this one is late.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pace {
    /// Show picture `n` now.
    Show(u32),
    /// Show the title's picture now; the `n` generated ones left are let go.
    CatchUp(u32),
    /// Look again after this long.
    Wait(Duration),
}

#[allow(clippy::too_many_arguments)]
fn pace(
    next: u32,
    each: u32,
    base: Option<Instant>,
    last: Option<Instant>,
    step: Duration,
    lead: Duration,
    behind: bool,
    now: Instant,
) -> Pace {
    if next == 0 {
        // The first goes to the card at once (it waits there for its
        // picture to be made), but not sooner than half a step after the
        // picture before: two would reach the window together.
        return match last.map(|last| last + step / 2) {
            Some(at) if now < at => Pace::Wait(at - now),
            _ => Pace::Show(0),
        };
    }
    let Some(base) = base else { return Pace::Wait(POLL) };
    if behind {
        return Pace::CatchUp(each.saturating_sub(next));
    }
    // (Never ahead of half a step: the pictures stay in their order.)
    let at = base + (step * next).saturating_sub(lead.min(step / 2));
    if now >= at { Pace::Show(next) } else { Pace::Wait((at - now).min(POLL)) }
}

/// [`pace`] by the game's clock (`crate::gameclock`): picture `next` is to
/// be in the window at `due`, and is sent `lead` ahead; `base` when the
/// frame's first was seen there; none of the others goes before that, nor any
/// within half a step of the one before.
#[allow(clippy::too_many_arguments)]
fn pace_clock(
    next: u32,
    each: u32,
    due: Instant,
    base: Option<Instant>,
    last: Option<Instant>,
    step: Duration,
    lead: Duration,
    behind: bool,
    now: Instant,
) -> Pace {
    if next > 0 {
        if behind {
            return Pace::CatchUp(each.saturating_sub(next));
        }
        if base.is_none() {
            return Pace::Wait(POLL);
        }
    }
    let after = if next == 1 { base.max(last) } else { last };
    let at = due.checked_sub(lead.min(step / 2)).unwrap_or(due);
    let at = after.map_or(at, |after| at.max(after + step / 2));
    if now >= at { Pace::Show(next) } else { Pace::Wait(at - now) }
}

/// How long a picture takes from being sent to being in the window,
/// smoothed: three quarters of the one before and a quarter of the last
/// (at most 20 ms).
fn lead_after(lead: Duration, took: Duration) -> Duration {
    (lead * 3 + took.min(Duration::from_millis(20))) / 4
}

/// The time between the card's frames, smoothed: three quarters of the one
/// before and a quarter of the last gap (bounded as [`clamp_step`]).
fn smoothed(interval: Duration, gap: Duration) -> Duration {
    (interval * 3 + clamp_step(gap)) / 4
}

/// The refreshes each picture of frame generation is held on the screen by
/// the swap chain (the `frame_pacing` option, `LARP_FG_SYNC`: 1 to 4; 0 as
/// made, the default; `auto`: [`Even`]). Held, every picture is presented at
/// that sync interval without tearing as soon as its frame is queued
/// ([`Presenting::pace_frame`]), the screen shows it for at least that many
/// refreshes, and the title waits for the screen ([`brake`]): at 100 Hz with
/// 2x, 2 shows each 20 ms, and the title goes at 25 frames a second at most.
static HELD: AtomicU32 = AtomicU32::new(0);

/// The `frame_pacing` option's value for even pacing ([`Even`]): `auto`.
pub const PACING_AUTO: u32 = 5;

/// Even pacing is asked for ([`ask_held`] with [`PACING_AUTO`]); the
/// refreshes a picture stays within a frame, as last chosen, for how many
/// frames in a row another count has been wanted ([`within_next`]), and the
/// title's time between frames it is chosen from, in microseconds
/// ([`frame_mean`]; 0: none yet).
static EVEN_ASKED: AtomicBool = AtomicBool::new(false);
static EVEN_WITHIN: AtomicU32 = AtomicU32::new(1);
static EVEN_STREAK: AtomicU32 = AtomicU32::new(0);
static EVEN_FRAME_US: AtomicU32 = AtomicU32::new(0);

/// Asks for frame generation's pictures held `refreshes` refreshes each,
/// the title waiting for the screen (1 to 4), or for even pacing with the
/// title running free ([`PACING_AUTO`]); anything else: as made. Taken at
/// the next present.
pub fn ask_held(refreshes: u32) {
    let even = refreshes == PACING_AUTO;
    let refreshes = if (1..=4).contains(&refreshes) { refreshes } else { 0 };
    let was_even = EVEN_ASKED.swap(even, Relaxed);
    if HELD.swap(refreshes, Relaxed) != refreshes || was_even != even {
        tracing::info!(
            refreshes,
            even,
            brake_extra_ms = brake_asked().map(|extra| extra.as_millis() as u64),
            "frame generation: each picture held this many refreshes by the swap chain (0: as made), presented as \
             soon as queued, the title braked (LARP_FG_BRAKE=off lets it run; LARP_FG_BRAKE_MS); or even: the \
             screen holds each generated picture, the title's present is timed, the title runs free"
        );
    }
}

/// How the pacing stands, for the menu.
pub fn held_status() -> String {
    if EVEN_ASKED.load(Relaxed) && even().is_none() {
        return "auto: the screen tears, so each generated picture is timed by the pacer; the title runs free".to_owned();
    }
    if let Some(even) = even() {
        return match (generated_each(), REFRESH_HZ.load(Relaxed)) {
            (0, _) => "auto: generated pictures will be held by the screen once frame generation runs".to_owned(),
            (_, 0) => "auto: the screen's refresh rate is not known; each picture goes when its copy has run".to_owned(),
            (_, hz) => format!(
                "auto: each generated picture held {} refreshes of {hz} Hz; the title runs free",
                even.within
            ),
        };
    }
    match (HELD.load(Relaxed), generated_each()) {
        (0, _) => "off: each picture goes when made".to_owned(),
        (n, 0) => format!("each picture will be held {n} refreshes once frame generation runs"),
        (n, _) => format!("each picture held {n} refreshes; the title waits for the screen"),
    }
}

/// The sync interval of every present while frame generation runs with its
/// pictures held ([`HELD`]); none otherwise.
pub(crate) fn held_interval() -> Option<u32> {
    let refreshes = HELD.load(Relaxed);
    (refreshes != 0 && generated_each() != 0 && even().is_none()).then_some(refreshes)
}

/// Frame generation's pictures spaced by the screen while the title runs
/// free (the `frame_pacing` option's `auto`; `LARP_FG_EVEN` to fix its
/// refreshes for a bench): within a frame, each picture is presented at sync
/// interval `within` (the screen shows it that many refreshes after the one
/// before, whenever its copy got through the card), and a frame's first at
/// `across` after the frame before's last (fewer: what the title is ahead by
/// is made up there). Each goes to the present queue once the copy of the
/// one before has run ([`pace_even`]), so no present of ours waits in the
/// call and the title is not braked.
///
/// What the screen does with a sync interval (bench of 10/12, runs ev1 and
/// ev1o): it is how long the present's OWN picture stays before the next
/// may replace it, counted from when it was shown if the next present is
/// made after that, but from when it was asked for if the next is made
/// while it still waits (a picture presented long before it is made has
/// used its time up by then). So a frame's pictures but the last carry
/// `within` and the last `across`, and each picture after a frame's first
/// is copied into its buffer at once but presented only when that copy has
/// run ([`Staged`]): the copy waits on the card for the buffer, which the
/// screen lets go when the picture before is shown.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Even {
    within: u32,
    across: u32,
}

impl Even {
    /// The sync interval of a picture: the `last` of its frame or not.
    fn interval(self, last: bool) -> u32 {
        if last { self.across } else { self.within }
    }
}

/// A picture copied into the swap chain's buffer under even pacing and not
/// presented yet: the present line's value behind its copy, the sync
/// interval to present it at, when the pacer found the copy run, and how
/// long after that it is presented ([`staged_delay`]).
struct Staged {
    copied: u64,
    interval: u32,
    ran: Option<Instant>,
    delay: Duration,
}

/// The screen's refresh rate in Hz as last read (0: not known), read again
/// every ten seconds ([`log_pacing`]).
static REFRESH_HZ: AtomicU32 = AtomicU32::new(0);

/// From the copy of a picture held back having run to the middle of the
/// time its present may be made in, less what [`staged_delay`] adds in
/// refreshes, as measured here (bench of 10/12, run ev3, 4 500 frames): the
/// copy runs about 3 ms after the picture before is shown, the pacer finds
/// it and wakes from its wait about 2.3 ms late in all, and a present shows
/// at the refresh that comes at least 2.7 ms after it (with a wait of one
/// refresh less 1 ms, presents made 9 to 17 ms after the picture before
/// showed 20 ms after it, later ones 30 ms).
const STAGED_LEAD: Duration = Duration::from_millis(8);

/// How long after its copy has run a picture held back under even pacing
/// is presented, for the picture before it to stay `within` refreshes of
/// `refresh_hz`: the copy runs when the screen lets go of the buffer, which
/// is when the picture before is shown, and a present shows at the end of
/// the `within` if it is made in the last refresh of them; the wait aims at
/// the middle of that refresh: one refresh fewer than `within` and half a
/// refresh, less [`STAGED_LEAD`]. None where the refresh is not known:
/// presented at once.
/// (Bench of 10/12, runs ev1o and ev2: left to the sync interval alone, the
/// screen counts a picture's refreshes from the refresh nearest to when its
/// copy ran, so half the pictures stayed one refresh short.)
fn staged_delay(within: u32, refresh_hz: u32) -> Duration {
    if within == 0 || refresh_hz == 0 {
        return Duration::ZERO;
    }
    let refresh = Duration::from_secs(1) / refresh_hz;
    (refresh * (within - 1) + refresh / 2).saturating_sub(STAGED_LEAD)
}

/// [`staged_delay`], or `LARP_FG_EVEN_DELAY_MS` (0 to 40) for a bench.
fn staged_delay_now(within: u32) -> Duration {
    static FIXED: OnceLock<Option<Duration>> = OnceLock::new();
    let fixed = *FIXED.get_or_init(|| {
        let ms = std::env::var("LARP_FG_EVEN_DELAY_MS").ok()?.trim().parse::<f64>().ok()?;
        (0.0..=40.0).contains(&ms).then(|| Duration::from_secs_f64(ms / 1000.0))
    });
    fixed.unwrap_or_else(|| staged_delay(within, REFRESH_HZ.load(Relaxed)))
}

/// How a picture goes to the present queue ([`Presenting::show`]).
#[derive(Clone, Copy)]
enum Sent {
    /// Copied and presented, at this sync interval if one is given.
    Present(Option<u32>),
    /// Copied only: presented later ([`Presenting::present_staged`]).
    Copy,
}

/// `LARP_FG_EVEN`: `on` for 2 refreshes within a frame and 1 across;
/// `<within>` (1 to 4) with one fewer across (1 at least);
/// `<within>,<across>`. Anything else: off.
fn even_from(text: Option<&str>) -> Option<Even> {
    let text = text?.trim().to_ascii_lowercase();
    let parts: Vec<&str> = text.split(',').map(str::trim).collect();
    let number = |s: &str| s.parse::<u32>().ok().filter(|n| (1..=4).contains(n));
    let (within, across) = match parts.as_slice() {
        ["on"] => (2, 1),
        [within] => {
            let within = number(within)?;
            (within, within.saturating_sub(1).max(1))
        }
        [within, across] => (number(within)?, number(across)?),
        _ => return None,
    };
    Some(Even { within, across })
}

/// Even pacing as it stands: what `LARP_FG_EVEN` fixes, or where the option
/// asks for it and the screen does not tear ([`crate::host::tears`]) the
/// refreshes last chosen ([`within_next`]) within a frame and one fewer
/// across (one at least). Where it tears, `auto` leaves the pictures to the
/// pacer's own timing ([`pace`]): with two or three generated pictures to a
/// frame of 40 to 48 ms on a 100 Hz screen, [`within_for`] can only choose
/// one refresh, and pictures held to whole refreshes came in bursts of 10 ms
/// then a long gap (13/12, the player's session in `auto`: `even=11`
/// throughout), where the timed pacer, tearing, spaced them within 3 ms of
/// even for 82 % of gaps (bench of 13/12, run fl_c1, 3x).
fn even() -> Option<Even> {
    static FIXED: OnceLock<Option<Even>> = OnceLock::new();
    let fixed = *FIXED.get_or_init(|| {
        let even = even_from(std::env::var("LARP_FG_EVEN").ok().as_deref());
        if let Some(even) = even {
            tracing::info!(
                within = even.within,
                across = even.across,
                "frame generation: even pacing (LARP_FG_EVEN): a frame's pictures held `within` refreshes and its \
                 last `across` at least, each sent once the copy of the one before has run; the title is not braked"
            );
        }
        even
    });
    if fixed.is_some() {
        return fixed;
    }
    (EVEN_ASKED.load(Relaxed) && !crate::host::tears()).then(|| {
        let within = EVEN_WITHIN.load(Relaxed).clamp(1, 4);
        Even { within, across: within.saturating_sub(1).max(1) }
    })
}

/// The refreshes a picture is wanted to stay within a frame under even
/// pacing, for a title whose frames come every `frame` with `each`
/// generated pictures on a screen of `refresh_hz`: the most (1 to 4) at
/// which the screen can still show frames faster than the title makes them,
/// by a tenth of a refresh at least: `each` pictures at that many refreshes
/// and the title's own at one fewer (one at least) take less than a frame.
/// So a title that is ahead is always caught up with; were the title ever
/// held to the screen's pace, its frames would come at exactly what the
/// screen can show, and one refresh fewer would be wanted: the choice cannot
/// hold itself up. None where the refresh is not known.
/// (26 frames a second with 2x at 100 Hz: 2, as up to 32; 20 a second: 2;
/// 16.7: 3.)
fn within_for(frame: Duration, each: u32, refresh_hz: u32) -> Option<u32> {
    if refresh_hz == 0 {
        return None;
    }
    let room = frame.as_secs_f64() * f64::from(refresh_hz) - 0.1;
    let takes = |within: u32| f64::from(within * each + within.saturating_sub(1).max(1));
    Some((1..=4).rev().find(|&within| takes(within) <= room).unwrap_or(1))
}

/// The title's time between frames the refreshes are chosen from, in
/// microseconds: an eighth of the way from `mean` to the last `step` (the
/// step itself where none was kept). A 26 a second title's frames take 32
/// to 44 ms: a few short ones in a row are not a faster title.
fn frame_mean(mean: u32, step: Duration) -> u32 {
    let step = u32::try_from(step.as_micros()).unwrap_or(u32::MAX);
    if mean == 0 {
        return step.max(1);
    }
    let moved = i64::from(mean) + (i64::from(step) - i64::from(mean)) / 8;
    u32::try_from(moved).unwrap_or(u32::MAX).max(1)
}

/// The refreshes chosen ([`EVEN_WITHIN`]) and the frames in a row another
/// count has been wanted, after a frame that wants `wanted`: fewer are
/// taken after 8 such frames in a row (too many is what makes the title's
/// frames queue up), more only after 60 (a few long frames, or a loading
/// screen's, do not move it).
fn within_next(was: u32, wanted: u32, streak: u32) -> (u32, u32) {
    if wanted == was {
        return (was, 0);
    }
    let streak = streak + 1;
    let needed = if wanted < was { 8 } else { 60 };
    if streak >= needed { (wanted, 0) } else { (was, streak) }
}

/// What the pacer does next with picture `next` of a frame of `each`
/// generated ones under even pacing ([`Even`]): nothing until the copy of
/// the picture sent before has run on the card (`sent_done`: its buffer was
/// free, so the picture before that one is on the screen and at most one
/// present waits: ours does not wait in the call); then the picture, at its
/// interval. With two more frames waiting, the generated pictures left of
/// this one are let go.
fn pace_even(next: u32, each: u32, waiting: usize, sent_done: bool) -> Pace {
    if !sent_done {
        return Pace::Wait(POLL);
    }
    if waiting >= 2 && next >= 1 && next < each {
        return Pace::CatchUp(each - next);
    }
    Pace::Show(next)
}

/// The time the brake adds after the present line has passed, unless
/// `LARP_FG_BRAKE_MS` says (bench of 10/12: 10 ms, 0 or 20 ms).
const BRAKE_EXTRA_MS: u64 = 10;

/// The brake on the title while pictures are held: on unless
/// `LARP_FG_BRAKE` is `off` (`0`, `no`, `false`); the title's present waits
/// until the present queue has gone past every show of ours sent before it
/// ([`brake`]), then the extra time given here (`LARP_FG_BRAKE_MS`, 0 to 30,
/// default [`BRAKE_EXTRA_MS`]).
fn brake_from(on: Option<&str>, extra_ms: Option<&str>) -> Option<Duration> {
    let off = on.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "no" | "false"));
    let extra = extra_ms.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(BRAKE_EXTRA_MS).min(30);
    (!off).then(|| Duration::from_millis(extra))
}

fn brake_asked() -> Option<Duration> {
    static BRAKE: OnceLock<Option<Duration>> = OnceLock::new();
    *BRAKE.get_or_init(|| {
        brake_from(std::env::var("LARP_FG_BRAKE").ok().as_deref(), std::env::var("LARP_FG_BRAKE_MS").ok().as_deref())
    })
}

/// The longest the brake holds a frame of the title's.
const BRAKE_MOST: Duration = Duration::from_millis(100);

/// The brake ([`brake_from`]) on a frame of the title's at its present: with
/// the lock let go, waits until the present line has passed every show of
/// ours sent so far, then `extra` more, [`BRAKE_MOST`] in all at most; and
/// takes the lock again. (With two buffers, the line passes the title's
/// picture of the frame before once its generated one is on the screen.)
fn brake(
    presenting: MutexGuard<'static, Option<Presenting>>,
    extra: Duration,
) -> MutexGuard<'static, Option<Presenting>> {
    let found = presenting.as_ref().filter(|p| p.own_queue).map(|p| (p.line.clone(), p.shown));
    let Some((line, target)) = found else { return presenting };
    // SAFETY: the present line's fence.
    let passed = || unsafe { line.GetCompletedValue() } >= target;
    if passed() {
        return presenting;
    }
    drop(presenting);
    let started = Instant::now();
    let until = started + BRAKE_MOST;
    let mut now = started;
    while !passed() && now < until {
        std::thread::sleep(POLL);
        now = Instant::now();
    }
    if let Some(left) = (now + extra).min(until).checked_duration_since(Instant::now()) {
        std::thread::sleep(left);
    }
    let waited = started.elapsed().as_micros() as u64;
    BRAKED.fetch_add(1, Relaxed);
    BRAKED_US.fetch_add(waited, Relaxed);
    BRAKED_LONGEST_US.fetch_max(waited, Relaxed);
    held(&PRESENTING)
}

/// A present of ours took `took` in the call ([`log_pacing`]).
fn note_present(took: Duration) {
    let us = took.as_micros() as u64;
    if us > 2000 {
        PRESENT_SLOW.fetch_add(1, Relaxed);
    }
    PRESENT_LONGEST_US.fetch_max(us, Relaxed);
}

#[cfg(test)]
mod held_tests {
    use super::{BRAKE_EXTRA_MS, Duration, brake_from};

    #[test]
    fn the_brake_is_on_unless_turned_off_and_its_extra_time_is_bounded() {
        let default = Some(Duration::from_millis(BRAKE_EXTRA_MS));
        assert_eq!(brake_from(None, None), default);
        assert_eq!(brake_from(Some("on"), Some("x")), default);
        assert_eq!(brake_from(Some(" OFF "), None), None);
        assert_eq!(brake_from(Some("0"), Some("10")), None);
        assert_eq!(brake_from(None, Some("0")), Some(Duration::ZERO));
        assert_eq!(brake_from(Some("1"), Some("20")), Some(Duration::from_millis(20)));
        assert_eq!(brake_from(None, Some("90")), Some(Duration::from_millis(30)));
    }
}

#[cfg(test)]
mod even_tests {
    use super::*;

    #[test]
    fn the_variable_names_the_refreshes_within_a_frame_and_across_two() {
        let even = |within, across| Some(Even { within, across });
        assert_eq!(even_from(None), None);
        assert_eq!(even_from(Some("")), None);
        assert_eq!(even_from(Some("off")), None);
        assert_eq!(even_from(Some("0")), None);
        assert_eq!(even_from(Some("5")), None);
        assert_eq!(even_from(Some("on")), even(2, 1));
        assert_eq!(even_from(Some(" 2 ")), even(2, 1));
        assert_eq!(even_from(Some("1")), even(1, 1));
        assert_eq!(even_from(Some("3")), even(3, 2));
        assert_eq!(even_from(Some("2,2")), even(2, 2));
        assert_eq!(even_from(Some("2,0")), None);
        assert_eq!(even_from(Some("2,1,1")), None);
    }

    #[test]
    fn a_frames_last_picture_carries_the_interval_across_and_the_others_the_one_within() {
        let even = Even { within: 2, across: 1 };
        // 2x: the generated picture stays two refreshes, then the title's one at least.
        assert_eq!(even.interval(false), 2);
        assert_eq!(even.interval(true), 1);
    }

    #[test]
    fn a_picture_held_back_is_presented_in_the_last_refresh_of_the_one_before() {
        // 100 Hz, two refreshes: the middle of the second is 15 ms after the picture before is shown; the
        // present is made 7 ms after the copy has run.
        assert_eq!(staged_delay(2, 100), Duration::from_millis(7));
        assert_eq!(staged_delay(3, 100), Duration::from_millis(17));
        // One refresh at 100 Hz: half a refresh is under the lead, so at once.
        assert_eq!(staged_delay(1, 100), Duration::ZERO);
        // 50 Hz, one refresh: 10 ms to the middle, less the lead.
        assert_eq!(staged_delay(1, 50), Duration::from_millis(2));
        // A refresh rate not known: at once.
        assert_eq!(staged_delay(2, 0), Duration::ZERO);
        // Never negative at a very fast screen.
        assert_eq!(staged_delay(2, 2000), Duration::ZERO);
    }

    #[test]
    fn the_refreshes_wanted_leave_the_screen_faster_than_the_title() {
        let ms = |n: f64| Duration::from_secs_f64(n / 1000.0);
        // 26 frames a second with 2x at 100 Hz: two refreshes (20 ms and 10 at least: 30 of 38.5 ms).
        assert_eq!(within_for(ms(38.5), 1, 100), Some(2));
        // Up to 32 a second; at 33 the 30 ms no longer fit with a tenth of a refresh to spare.
        assert_eq!(within_for(ms(33.3), 1, 100), Some(2));
        assert_eq!(within_for(ms(31.25), 1, 100), Some(2));
        assert_eq!(within_for(ms(30.3), 1, 100), Some(1));
        // 20 a second: three refreshes would take 50 ms of 50; two.
        assert_eq!(within_for(ms(50.0), 1, 100), Some(2));
        assert_eq!(within_for(ms(60.0), 1, 100), Some(3));
        // A loading screen's long frames want four, the most.
        assert_eq!(within_for(ms(87.3), 1, 100), Some(4));
        assert_eq!(within_for(ms(400.0), 1, 100), Some(4));
        // At 60 Hz the same title's pictures stay one refresh (two would take 50 ms).
        assert_eq!(within_for(ms(38.5), 1, 60), Some(1));
        // 3x at 100 Hz, 26 a second: two pictures at one refresh and the title's own.
        assert_eq!(within_for(ms(38.5), 2, 100), Some(1));
        // Never under one, and nothing where the refresh is not known.
        assert_eq!(within_for(ms(5.0), 1, 100), Some(1));
        assert_eq!(within_for(ms(38.5), 1, 0), None);
    }

    #[test]
    fn held_to_the_screens_pace_the_title_would_want_one_refresh_fewer() {
        // What the screen can show at `within` refreshes, as the time between the title's frames: fewer wanted.
        for (within, each) in [(2u32, 1u32), (3, 1), (4, 1), (2, 2), (3, 3)] {
            let takes = within * each + (within - 1).max(1);
            let frame = Duration::from_secs(1) * takes / 100;
            assert!(within_for(frame, each, 100).unwrap() < within, "{within} refreshes with {each} generated");
        }
    }

    #[test]
    fn the_time_between_frames_moves_an_eighth_of_the_way() {
        let ms = |n: u64| Duration::from_millis(n);
        // None kept: the step itself.
        assert_eq!(frame_mean(0, ms(38)), 38_000);
        assert_eq!(frame_mean(40_000, ms(32)), 39_000);
        assert_eq!(frame_mean(32_000, ms(40)), 33_000);
        assert_eq!(frame_mean(38_000, ms(38)), 38_000);
        // Four short frames of a 26 a second title do not reach what one refresh fewer takes (30.3 ms).
        let after = (0..4).fold(38_500, |mean, _| frame_mean(mean, ms(30)));
        assert!(after > 33_000, "{after}");
        // A loading screen's frames are left behind within a second of play.
        let after = (0..26).fold(160_000, |mean, _| frame_mean(mean, ms(38)));
        assert!(after < 50_000, "{after}");
    }

    #[test]
    fn auto_takes_four_pictures_after_sixty_slow_frames_and_three_after_a_hundred_and_twenty_fast_ones() {
        let bounds = (21.0, 23.0);
        // 50 ms frames (20 a second): 4x once 60 in a row wanted it.
        assert_eq!(auto_next(2, 50_000, 0, bounds), (2, 1));
        assert_eq!(auto_next(2, 50_000, 58, bounds), (2, 59));
        assert_eq!(auto_next(2, 50_000, 59, bounds), (3, 0));
        // 45 ms (22.2 a second), between the bounds: either count stays, the streak goes.
        assert_eq!(auto_next(3, 45_000, 12, bounds), (3, 0));
        assert_eq!(auto_next(2, 45_000, 12, bounds), (2, 0));
        // 40 ms (25 a second): back to 3x once 120 in a row wanted it.
        assert_eq!(auto_next(3, 40_000, 118, bounds), (3, 119));
        assert_eq!(auto_next(3, 40_000, 119, bounds), (2, 0));
        // Already the count wanted: nothing moves.
        assert_eq!(auto_next(3, 50_000, 7, bounds), (3, 0));
        assert_eq!(auto_next(2, 40_000, 7, bounds), (2, 0));
        // No time between frames yet.
        assert_eq!(auto_next(2, 0, 5, bounds), (2, 0));
    }

    #[test]
    fn auto_bounds_are_the_slower_rate_then_the_faster() {
        let default = (23.5, 26.0);
        assert_eq!(auto_bounds_from(None, default), default);
        assert_eq!(auto_bounds_from(Some("20, 24"), default), (20.0, 24.0));
        assert_eq!(auto_bounds_from(Some("22,22"), default), (22.0, 22.0));
        assert_eq!(auto_bounds_from(Some("24,20"), default), default);
        assert_eq!(auto_bounds_from(Some("x"), default), default);
        assert_eq!(auto_bounds_from(Some("20,22,24"), default), default);
        assert_eq!(auto_bounds_from(Some("2,22"), default), default);
    }

    #[test]
    fn fewer_refreshes_are_taken_after_eight_frames_and_more_only_after_two_seconds() {
        assert_eq!(within_next(2, 2, 0), (2, 0));
        assert_eq!(within_next(2, 2, 17), (2, 0));
        // Down after 8 frames in a row.
        assert_eq!(within_next(4, 2, 0), (4, 1));
        assert_eq!(within_next(4, 2, 6), (4, 7));
        assert_eq!(within_next(4, 2, 7), (2, 0));
        // Up after 60.
        assert_eq!(within_next(2, 4, 0), (2, 1));
        assert_eq!(within_next(2, 4, 58), (2, 59));
        assert_eq!(within_next(2, 4, 59), (4, 0));
    }

    #[test]
    fn a_picture_waits_for_the_copy_of_the_one_before_and_then_goes() {
        assert_eq!(pace_even(0, 1, 0, false), Pace::Wait(POLL));
        assert_eq!(pace_even(1, 1, 0, false), Pace::Wait(POLL));
        assert_eq!(pace_even(0, 1, 0, true), Pace::Show(0));
        assert_eq!(pace_even(1, 1, 0, true), Pace::Show(1));
        // One more frame waiting is made up by the interval across, not by letting pictures go.
        assert_eq!(pace_even(0, 1, 1, true), Pace::Show(0));
        assert_eq!(pace_even(1, 1, 1, true), Pace::Show(1));
    }

    #[test]
    fn with_two_more_frames_waiting_the_generated_pictures_left_are_let_go() {
        // 2x: only the title's picture is left after the first.
        assert_eq!(pace_even(1, 1, 2, true), Pace::Show(1));
        // 3x: the second generated picture is let go, never the first nor the title's.
        assert_eq!(pace_even(0, 2, 2, true), Pace::Show(0));
        assert_eq!(pace_even(1, 2, 2, true), Pace::CatchUp(1));
        assert_eq!(pace_even(2, 2, 2, true), Pace::Show(2));
        // Not before the copy sent has run.
        assert_eq!(pace_even(1, 2, 2, false), Pace::Wait(POLL));
    }
}

#[cfg(test)]
mod pace_tests {
    use super::{Duration, Instant, POLL, Pace, lead_after, pace, smoothed};

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    const NO_LEAD: Duration = Duration::ZERO;

    #[test]
    fn the_first_picture_keeps_half_a_step_from_the_one_before() {
        let t = Instant::now();
        assert_eq!(pace(0, 1, None, Some(t), ms(22), NO_LEAD, false, t + ms(5)), Pace::Wait(ms(6)));
        assert_eq!(pace(0, 1, None, Some(t), ms(22), NO_LEAD, false, t + ms(11)), Pace::Show(0));
        assert_eq!(pace(0, 1, None, None, ms(22), NO_LEAD, false, t), Pace::Show(0));
        // The lead moves only the pictures after the first.
        assert_eq!(pace(0, 1, None, Some(t), ms(22), ms(5), false, t + ms(5)), Pace::Wait(ms(6)));
    }

    #[test]
    fn the_others_follow_the_first_by_whole_steps_from_when_it_was_in_the_window() {
        let t = Instant::now();
        // Not in the window yet: look again shortly.
        assert_eq!(pace(1, 1, None, Some(t), ms(22), NO_LEAD, false, t + ms(30)), Pace::Wait(POLL));
        // 2x: the title's picture a step after the generated one.
        assert_eq!(pace(1, 1, Some(t), Some(t), ms(22), NO_LEAD, false, t + ms(21)), Pace::Wait(POLL));
        assert_eq!(pace(1, 1, Some(t), Some(t), ms(22), NO_LEAD, false, t + ms(22)), Pace::Show(1));
        // 4x at 44 ms a frame: the generated ones at 0, 11 and 22 ms, the title's at 33.
        assert_eq!(pace(2, 3, Some(t), Some(t), ms(11), NO_LEAD, false, t + ms(22)), Pace::Show(2));
        assert_eq!(pace(3, 3, Some(t), Some(t), ms(11), NO_LEAD, false, t + ms(30)), Pace::Wait(POLL));
        assert_eq!(pace(3, 3, Some(t), Some(t), ms(11), NO_LEAD, false, t + ms(33)), Pace::Show(3));
    }

    #[test]
    fn the_others_are_sent_ahead_by_the_lead_but_never_by_more_than_half_a_step() {
        let t = Instant::now();
        // 2x, 22 ms steps, 5 ms from being sent to the window: sent at 17 ms.
        assert_eq!(pace(1, 1, Some(t), Some(t), ms(22), ms(5), false, t + ms(16)), Pace::Wait(POLL));
        assert_eq!(pace(1, 1, Some(t), Some(t), ms(22), ms(5), false, t + ms(17)), Pace::Show(1));
        // A lead past half a step counts as half a step: sent at 11 ms, not 2.
        assert_eq!(pace(1, 1, Some(t), Some(t), ms(22), ms(20), false, t + ms(10)), Pace::Wait(POLL));
        assert_eq!(pace(1, 1, Some(t), Some(t), ms(22), ms(20), false, t + ms(11)), Pace::Show(1));
    }

    #[test]
    fn the_lead_moves_a_quarter_of_the_way_and_stays_bounded() {
        assert_eq!(lead_after(ms(4), ms(8)), ms(5));
        assert_eq!(lead_after(ms(4), ms(100)), ms(8));
        assert_eq!(lead_after(ms(4), ms(0)), ms(3));
    }

    #[test]
    fn with_the_next_frame_made_what_is_left_goes_at_once() {
        let t = Instant::now();
        assert_eq!(pace(1, 1, Some(t), Some(t), ms(22), NO_LEAD, true, t + ms(3)), Pace::CatchUp(0));
        assert_eq!(pace(1, 3, Some(t), Some(t), ms(11), NO_LEAD, true, t + ms(3)), Pace::CatchUp(2));
        // Until the first is in the window, nothing is late yet.
        assert_eq!(pace(1, 1, None, Some(t), ms(22), NO_LEAD, true, t + ms(3)), Pace::Wait(POLL));
    }

    #[test]
    fn by_the_games_clock_each_picture_goes_a_lead_ahead_of_its_moment() {
        use super::pace_clock;
        let t = Instant::now();
        let (step, lead) = (ms(12), ms(3));
        // The first waits for its moment, made or not, and not for the card.
        assert_eq!(pace_clock(0, 2, t + ms(20), None, None, step, lead, false, t), Pace::Wait(ms(17)));
        assert_eq!(pace_clock(0, 2, t + ms(20), None, None, step, lead, false, t + ms(17)), Pace::Show(0));
        // The second not before the first is in the window, and half a step behind it when that was late.
        assert_eq!(pace_clock(1, 2, t + ms(32), None, Some(t + ms(17)), step, lead, false, t + ms(29)), Pace::Wait(POLL));
        assert_eq!(pace_clock(1, 2, t + ms(32), Some(t + ms(20)), Some(t + ms(17)), step, lead, false, t + ms(29)), Pace::Show(1));
        assert_eq!(pace_clock(1, 2, t + ms(32), Some(t + ms(27)), Some(t + ms(17)), step, lead, false, t + ms(29)), Pace::Wait(ms(4)));
        // Late, the title's own goes at once.
        assert_eq!(pace_clock(1, 2, t + ms(32), Some(t + ms(20)), Some(t + ms(17)), step, lead, true, t + ms(21)), Pace::CatchUp(1));
    }

    #[test]
    fn the_card_interval_moves_a_quarter_of_the_way_and_stays_bounded() {
        assert_eq!(smoothed(ms(40), ms(48)), ms(42));
        assert_eq!(smoothed(ms(40), ms(1000)), ms(70));
        assert_eq!(smoothed(ms(40), ms(0)), ms(31));
    }
}

/// Everything the presenting side has, under one lock: the thread that
/// presents the title's frames and [`pacer`] take turns.
struct Presenting {
    swap_chain: IDXGISwapChain3,
    /// The swap chain is on the host's present queue: our pictures go to the
    /// window from there (`crate::host::Host::show_on_present_queue`), each
    /// when the pacer says, not behind what the graphics queue still runs
    /// of the title's next frame. Without it (`LARP_PRESENT_QUEUE=0`) they go
    /// on the graphics queue, in its order.
    own_queue: bool,
    /// The size and format of the swap chain's buffers.
    window: ([u32; 2], DXGI_FORMAT),
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours on the graphics queue.
    sent: u64,
    lists: Vec<OwnList>,
    /// The present line's fence (`crate::host::Host::present_fence`).
    line: ID3D12Fence,
    /// Lists of ours that show a picture from the present queue.
    shows: Vec<ShowList>,
    /// The present line's value behind our last show there.
    shown: u64,
    /// Two sets of pictures, used by the title's frames in turn: a frame's
    /// pictures are made on the graphics queue while the frame before still
    /// shows its own from the present queue.
    pictures: [Option<Arc<Pictures>>; 2],
    /// The set the next frame's pictures go into.
    slot: usize,
    /// Per set, the present line's value behind the last show that read it:
    /// the graphics queue waits for it before it writes that set again.
    released: [u64; 2],
    /// The compute queue the generation runs on ([`Presenting::run_compute`]),
    /// made at its first; none where it could not be made.
    compute: Option<Option<ID3D12CommandQueue>>,
    compute_lists: Vec<ShowList>,
    /// Our fence's value behind the last list there, until the graphics
    /// queue was told to go behind it ([`Presenting::behind_compute`]).
    computing: u64,
    /// Per set, copies of its frame's depth and motion vectors for that
    /// queue, and what they were made like: the title's next frame writes
    /// ours again while the generation still reads them.
    compute_inputs: [Option<([ID3D12Resource; 2], [(u64, u32, i32); 2])>; 2],
    /// Per set, Frame Warp's copy of its frame's depth, and what it was made
    /// like ([`Presenting::warp_depth_for`]).
    warp_depth: [Option<(ID3D12Resource, (u64, u32, i32))>; 2],
    feature: Option<Arc<Feature>>,
    /// What a feature that could not be made was asked for: not asked again.
    refused: Option<Made>,
    /// Things lists of ours name, each until our fence passes the first
    /// value and the present line's the second.
    retiring: Vec<(u64, u64, Box<dyn std::any::Any + Send>)>,
    /// The title's frames whose pictures are made or being made, still to
    /// be shown, oldest first ([`pacer`]).
    frames: VecDeque<Frame>,
    /// The frame being shown.
    current: Option<Current>,
    /// When the last picture went to the window.
    last_shown: Option<Instant>,
    /// When the card put the last frame's first picture in the window, and
    /// the time between two such, smoothed ([`smoothed`]): the steps.
    last_made: Option<Instant>,
    card_interval: Duration,
    /// The last picture after a frame's first sent to the window: when the
    /// pacer sent it, and the fence and value it is in the window at; and
    /// how long that takes, smoothed ([`lead_after`]): the pictures after
    /// the first are sent that much ahead of their steps ([`pace`]).
    probe: Option<(Instant, ID3D12Fence, u64)>,
    lead: Duration,
    /// The title's last present, and the time between its presents.
    last: Option<Instant>,
    interval: Duration,
    /// The last frame's camera, if the frame before this one was generated to.
    earlier: Option<View>,
    /// The next evaluation starts anew: the frame before it was not given
    /// to the feature.
    anew: bool,
    /// The time between the title's last two presents.
    step: Duration,
    /// The game's time of the frame being presented.
    tick: Option<Instant>,
    failures: u32,
    /// Even pacing: the picture in the swap chain's buffer, to present.
    staged: Option<Staged>,
    /// The game's clock, which the pictures follow (`crate::gameclock`).
    clock: crate::gameclock::Clock,
}

/// A list of ours that shows a picture from the present queue, and the
/// present line's value behind its last run (0: never run). (Its card time
/// is under no zone: the zones are the graphics queue's.)
struct ShowList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    shown: u64,
}

/// A closed direct list of ours and its allocator.
fn own_list(host: &Host) -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
    list_of(host, D3D12_COMMAND_LIST_TYPE_DIRECT)
}

/// A closed list of `kind` of ours and its allocator.
fn list_of(host: &Host, kind: D3D12_COMMAND_LIST_TYPE) -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation.
    unsafe {
        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(kind)?;
        let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(0, kind, &allocator, None)?;
        list.Close()?;
        Ok((allocator, list))
    }
}

/// A title frame whose pictures the pacer shows: the generated ones
/// (`each`; none where the generation failed) and then the title's own.
struct Frame {
    pictures: Arc<Pictures>,
    /// Which of the two sets they are.
    set: usize,
    /// Our fence's value behind the list that made them.
    made_by: u64,
    each: u32,
    /// What Frame Warp's warps of its pictures at their shows need
    /// (`crate::framewarp::record_show`); none: shown as they are.
    aim: Option<Arc<crate::framewarp::FrameAim>>,
    /// Its number for `crate::fgtimes` (0: not timed).
    times: u64,
    /// The game's time it shows (`crate::reflex::take_presented_tick`), and
    /// when the pacer found its pictures made (`crate::gameclock`).
    tick: Option<Instant>,
    made_at: Option<Instant>,
}

/// The frame the pacer shows: the next of its pictures to show, the
/// fence and value the card passes when the first is in the window, and
/// when it was found there.
struct Current {
    frame: Frame,
    next: u32,
    first: Option<(ID3D12Fence, u64)>,
    base: Option<Instant>,
    /// When its pictures are due by the game's clock, and whether what it
    /// needed of the delay was counted.
    due: Option<crate::gameclock::Due>,
    needed: bool,
}

impl Current {
    fn of(frame: Frame, clock: &mut crate::gameclock::Clock) -> Current {
        let due = clock.take_up(frame.tick, frame.each);
        Current { frame, next: 0, first: None, base: None, due, needed: false }
    }
}

// SAFETY: host objects that are free-threaded (a swap chain, a fence, lists
// used by whoever holds the lock) and plain values.
unsafe impl Send for Presenting {}
// SAFETY: two integers that name NGX objects, used under `crate::dlss::lock`.
unsafe impl Send for NgxFeature {}
// SAFETY: as above.
unsafe impl Sync for NgxFeature {}

static PRESENTING: Mutex<Option<Presenting>> = Mutex::new(None);

/// Told when [`Presenting::frames`] gains a frame.
static WAITING: Condvar = Condvar::new();

fn wake_pacer() {
    match crate::gameclock::nap() {
        Some(nap) => nap.wake(),
        None => WAITING.notify_one(),
    }
}

impl Presenting {
    fn new(
        host: &Host,
        swap_chain: &IDXGISwapChain3,
        own_queue: bool,
        window: ([u32; 2], DXGI_FORMAT),
    ) -> Option<Presenting> {
        // SAFETY: plain object creation.
        let fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        let (line, shown) = host.present_fence();
        Some(Presenting {
            swap_chain: swap_chain.clone(),
            own_queue,
            window,
            fence,
            sent: 0,
            lists: Vec::new(),
            line,
            shows: Vec::new(),
            shown,
            pictures: [None, None],
            slot: 0,
            released: [0; 2],
            compute: None,
            compute_lists: Vec::new(),
            computing: 0,
            compute_inputs: [None, None],
            warp_depth: [None, None],
            feature: None,
            refused: None,
            retiring: Vec::new(),
            frames: VecDeque::new(),
            current: None,
            last_shown: None,
            last_made: None,
            card_interval: Duration::from_micros(33_333),
            probe: None,
            lead: Duration::ZERO,
            last: None,
            interval: Duration::from_micros(33_333),
            earlier: None,
            anew: true,
            step: Duration::from_micros(33_333),
            tick: None,
            failures: 0,
            staged: None,
            clock: Default::default(),
        })
    }

    /// Lets go of what lists of ours named that have run.
    fn drop_retired(&mut self) {
        // SAFETY: our fence and the present line's.
        let (ran, shown) = unsafe { (self.fence.GetCompletedValue(), self.line.GetCompletedValue()) };
        self.retiring.retain(|(sent, presented, _)| *sent > ran || *presented > shown);
    }

    /// With the card's time summed (`crate::cardzones::times`): every list
    /// of ours that has run lands its marks, in the order the lists ran.
    /// (A list landed already lands nothing.)
    fn land(&mut self) {
        if !crate::cardzones::times() {
            return;
        }
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        for place in ran_in_order(self.lists.iter().map(|l| l.sent), finished) {
            self.lists[place].zones.landed();
        }
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue and
    /// signals our fence behind it. False if there was no list or it did
    /// not run. The card's time in the list goes under `name` up to where
    /// `record` marks another (`crate::cardzones::OwnerLanded::mark`).
    /// With `after`, the list waits on the card first until the present
    /// line has passed that value.
    fn run(
        &mut self,
        host: &Host,
        name: &'static str,
        after: Option<u64>,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &crate::cardzones::OwnerLanded),
    ) -> bool {
        self.behind_compute(host);
        self.drop_retired();
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        // (Behind the fence's reading: the list taken below has landed.)
        self.land();
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                let made = own_list(host).map(|(allocator, list)| OwnList {
                    allocator,
                    list,
                    sent: 0,
                    zones: Default::default(),
                });
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list; the list is closed before it runs.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                own.zones.begin(&own.list, name);
                record(&own.list, &own.zones);
                own.zones.close(host, &own.list);
                own.list.Close()?;
                host.run_own(&own.list, &self.fence, self.sent + 1, after.filter(|&value| value != 0))
            })()
        };
        match ran {
            Ok(()) => {
                self.sent += 1;
                own.sent = self.sent;
                true
            }
            Err(e) => {
                own.zones.not_sent();
                tracing::warn!(error = %e, "frame generation: a list of ours did not run");
                false
            }
        }
    }

    /// What the graphics queue is sent from here on runs behind the last list
    /// of [`Self::run_compute`], and so do our fence's signals from there: its
    /// values only go up. (A frame later: that list has long run.)
    fn behind_compute(&mut self, host: &Host) {
        let last = std::mem::take(&mut self.computing);
        // SAFETY: our fence.
        if last != 0
            && unsafe { self.fence.GetCompletedValue() } < last
            && let Err(e) = host.wait_own(&self.fence, last)
        {
            tracing::warn!(error = %e, "frame generation: the graphics queue was not put behind the compute queue");
        }
    }

    /// Whether [`Self::run_compute`] has a queue: made at the first question.
    fn has_compute(&mut self, host: &Host) -> bool {
        self.compute
            .get_or_insert_with(|| {
                let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() };
                // SAFETY: plain object creation.
                match unsafe { host.device.CreateCommandQueue::<ID3D12CommandQueue>(&desc) } {
                    Ok(queue) => {
                        tracing::info!(
                            "frame generation: on a compute queue of its own, beside the title's next frame \
                             (LARP_FG_ASYNC=0: ahead of it)"
                        );
                        Some(queue)
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "frame generation: no compute queue; it runs on the graphics queue");
                        None
                    }
                }
            })
            .is_some()
    }

    /// As [`Self::run`], on the compute queue, behind everything our fence
    /// was signalled for so far.
    fn run_compute(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        let Some(queue) = self.compute.clone().flatten() else { return false };
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        let index = match self.compute_lists.iter().position(|l| l.shown <= finished) {
            Some(i) => i,
            None => match list_of(host, D3D12_COMMAND_LIST_TYPE_COMPUTE) {
                Ok((allocator, list)) => {
                    self.compute_lists.push(ShowList { allocator, list, shown: 0 });
                    self.compute_lists.len() - 1
                }
                Err(e) => {
                    tracing::warn!(error = %e, "frame generation: no compute list");
                    return false;
                }
            },
        };
        let own = &mut self.compute_lists[index];
        // SAFETY: the list's last run has finished; `record` records into an
        // open list, closed before it runs; our queue and fence.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()?;
                queue.Wait(&self.fence, self.sent)?;
                queue.ExecuteCommandLists(&[Some(own.list.cast()?)]);
                queue.Signal(&self.fence, self.sent + 1)
            })()
        };
        match ran {
            Ok(()) => {
                self.sent += 1;
                own.shown = self.sent;
                self.computing = self.sent;
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "frame generation: a compute list of ours did not run");
                false
            }
        }
    }

    /// The copies of a frame's depth and motion vectors `from` for set `set`
    /// ([`Presenting::compute_inputs`]), at [`PICTURE_REST`]: those there if
    /// they fit, else new ones.
    fn compute_inputs_for(&mut self, set: usize, from: [&ID3D12Resource; 2]) -> Option<[ID3D12Resource; 2]> {
        let [(depth, depth_key), (vectors, vectors_key)] = from.map(describe);
        let keys = [depth_key, vectors_key];
        if let Some((made, _)) = self.compute_inputs[set].as_ref().filter(|(_, made_for)| *made_for == keys) {
            return Some(made.clone());
        }
        let like = |mut desc: D3D12_RESOURCE_DESC| {
            desc.Alignment = 0;
            texture(&desc, PICTURE_REST)
        };
        let made = [like(depth)?, like(vectors)?];
        if let Some(old) = self.compute_inputs[set].replace((made.clone(), keys)) {
            self.retire(Box::new(old));
        }
        Some(made)
    }

    /// Makes one of the features the world's first frame will ask for
    /// (`crate::dlss::next_ahead`), on a list of ours sent now: at a present
    /// with nothing to generate from, a loading picture's.
    fn make_ahead(&mut self, host: &Host, picture: (u32, u32, i32)) {
        let packed = if crate::rr::ready() { crate::rr::packed_guides() } else { None };
        let Some(job) = crate::dlss::next_ahead(packed) else { return };
        let began = Instant::now();
        let what = match job {
            crate::dlss::AheadJob::Upscaler(job) => {
                let mut made = None;
                let ran = self.run(host, CARD_KEPT, None, |list, _| made = job.make(list.as_raw()));
                let Some(made) = made else { return };
                self.retire(Box::new(made.clone()));
                if ran {
                    job.keep(made);
                }
                "an upscaler's"
            }
            crate::dlss::AheadJob::Generation(render) => {
                let wanted = Made { generator: Generator::Dlss, picture, render, flags: 0 };
                if self.feature.is_some() || self.refused == Some(wanted) {
                    return;
                }
                let mut made = None;
                let ran = self.run(host, CARD_KEPT, None, |list, _| made = make_feature(list, wanted).map(Arc::new));
                let Some(made) = made else { return };
                self.retire(Box::new(made.clone()));
                if ran {
                    self.feature = Some(made);
                }
                "the frame generation's"
            }
        };
        tracing::info!(what, ms = began.elapsed().as_millis() as u64, "NGX: a feature made ahead of the world (LARP_UPSCALER_AHEAD)");
    }

    /// Keeps `thing` until the lists of ours sent so far have run, on the
    /// graphics queue and on the present queue.
    fn retire(&mut self, thing: Box<dyn std::any::Any + Send>) {
        self.retiring.push((self.sent, self.shown, thing));
    }

    /// Shows one of `pictures` (set `set`, made behind our fence's value
    /// `made_by`): put into the swap chain's buffer on a list of ours, with
    /// the planes over it, then presented. From the present queue, where the
    /// list waits on the card for the pictures to be made; or on the
    /// graphics queue, behind them. With `aim`, Frame Warp turns the picture
    /// first (`crate::framewarp::record_show`). The fence and the value it
    /// has once the picture is in the window; none if it was not shown.
    #[allow(clippy::too_many_arguments)]
    fn show(
        &mut self,
        host: &Host,
        pictures: &Arc<Pictures>,
        set: usize,
        made_by: u64,
        shown: Shown,
        send: Sent,
        aim: Option<&Arc<crate::framewarp::FrameAim>>,
    ) -> Option<(ID3D12Fence, u64)> {
        let (source, generated) = match shown {
            Shown::Kept => (&pictures.kept, None),
            Shown::Generated(i) => (&pictures.generated[i], Some(i)),
        };
        let own_queue = self.own_queue;
        let made_for = pictures.made_for;
        // SAFETY: our swap chain.
        let back = unsafe {
            let index = self.swap_chain.GetCurrentBackBufferIndex();
            self.swap_chain.GetBuffer::<ID3D12Resource>(index)
        };
        let Ok(back) = back else { return None };
        let (size, format) = self.window;
        // Copied where it has the window's size, drawn stretched where not.
        let whole = [pictures.made_for.0, pictures.made_for.1] == size
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport(size).is_none();
        // The layer's panel over the picture, if one shows: its buffer.
        let mut panel = None;
        // Frame Warp's turned picture, if there is one.
        let mut warped = None;
        let record = |list: &ID3D12GraphicsCommandList,
                      panel: &mut Option<Vec<ID3D12Resource>>,
                      warped: &mut Option<ID3D12Resource>| {
            // Turned by the look input since its camera, right before the
            // planes go over it (ours, left at rest).
            *warped = aim.and_then(|aim| {
                let size = [made_for.0, made_for.1];
                crate::framewarp::record_show(
                    host,
                    list,
                    own_queue,
                    aim,
                    source,
                    PICTURE_REST,
                    generated,
                    size,
                    DXGI_FORMAT(made_for.2),
                )
            });
            let source = warped.as_ref().unwrap_or(source);
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                if *state != next {
                    // SAFETY: an open list of ours and the swap chain's
                    // current buffer, in the state the list left it in.
                    unsafe { list.ResourceBarrier(&[transition(&back, *state, next)]) };
                    *state = next;
                }
            };
            // SAFETY: an open list of ours, the swap chain's current buffer
            // and textures of ours in their states of rest.
            unsafe {
                if whole {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    list.CopyResource(&back, source);
                }
                if !whole || !pictures.over.is_empty() {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    if !whole {
                        crate::planes::record(host, list, &back, size, format, source, DXGI_FORMAT(pictures.made_for.2), false);
                    }
                    for (plane, viewed) in &pictures.over {
                        crate::planes::record(host, list, &back, size, format, plane, *viewed, true);
                    }
                }
                if crate::overlay::shown() {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                    *panel = crate::overlay::record(host, list, &back, format, size[0], size[1]);
                }
                to(&mut state, D3D12_RESOURCE_STATE_PRESENT);
            }
        };
        let done = if own_queue {
            self.show_from_present_queue(host, made_by, send, |list| record(list, &mut panel, &mut warped)).map(|value| {
                self.released[set] = value;
                (self.line.clone(), value)
            })
        } else {
            self.run(host, CARD_SHOWN, None, |list, _| record(list, &mut panel, &mut warped)).then(|| {
                self.present();
                (self.fence.clone(), self.sent)
            })
        };
        if let Some(panel) = panel {
            // Until that list has run (or at once, if it did not).
            self.retire(Box::new(panel));
        }
        if let Some(warped) = warped {
            // As the panel; with the depth it was warped with.
            self.retire(Box::new((warped, aim.cloned())));
        }
        done
    }

    /// Records with `record` into a show list of ours whose last run has
    /// finished (a new one if none has), and sends it to the present queue,
    /// where it waits on the card until our fence has `made_by`, with the
    /// present behind it, or without one ([`Sent`]): the present line's
    /// value behind what was sent; none if nothing was.
    fn show_from_present_queue(
        &mut self,
        host: &Host,
        made_by: u64,
        send: Sent,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> Option<u64> {
        // SAFETY: the present line's fence.
        let passed = unsafe { self.line.GetCompletedValue() };
        let index = match self.shows.iter().position(|s| s.shown <= passed) {
            Some(i) => i,
            None => match own_list(host) {
                Ok((allocator, list)) => {
                    self.shows.push(ShowList { allocator, list, shown: 0 });
                    self.shows.len() - 1
                }
                Err(e) => {
                    tracing::warn!(error = %e, "frame generation: no list to show from the present queue");
                    return None;
                }
            },
        };
        let own = &mut self.shows[index];
        // SAFETY: the list's last run has finished; `record` records into
        // an open list, closed before it is sent.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()
            })()
        };
        if let Err(e) = recorded {
            tracing::warn!(error = %e, "frame generation: a list to show from the present queue was not recorded");
            return None;
        }
        let value = match send {
            Sent::Present(interval) => {
                let _zone = larp_tracy::zone!("frame generation: swap chain Present");
                let called = Instant::now();
                let (presented, value) =
                    host.show_on_present_queue(&own.list, (&self.fence, made_by), &self.swap_chain, interval);
                note_present(called.elapsed());
                crate::host::presented(presented);
                PRESENTED.fetch_add(1, Relaxed);
                value
            }
            Sent::Copy => host.copy_on_present_queue(&own.list, (&self.fence, made_by)),
        };
        own.shown = value;
        self.shown = value;
        Some(value)
    }

    /// The picture copied into the swap chain's buffer and not presented
    /// yet ([`Staged`]) is presented, if there is one.
    fn present_staged(&mut self, host: &Host) {
        let Some(staged) = self.staged.take() else { return };
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        let called = Instant::now();
        let (presented, value) = host.present_on_present_queue(&self.swap_chain, staged.interval);
        note_present(called.elapsed());
        crate::host::presented(presented);
        PRESENTED.fetch_add(1, Relaxed);
        self.shown = value;
        self.last_shown = Some(Instant::now());
    }

    /// Even pacing ([`Even`]), which is for pictures shown from the present
    /// queue.
    fn even(&self) -> Option<Even> {
        if self.own_queue { even() } else { None }
    }

    fn present(&self) {
        let _zone = larp_tracy::zone!("frame generation: swap chain Present");
        let called = Instant::now();
        // SAFETY: our swap chain, whose current buffer a list on the queue writes.
        crate::host::presented(unsafe { self.swap_chain.Present(crate::host::present_interval(), crate::host::present_flags()) });
        note_present(called.elapsed());
        PRESENTED.fetch_add(1, Relaxed);
    }

    /// The frame being shown is let go of: the title's picture is shown now
    /// if it was not yet (late), and the generated ones left are not.
    fn finish_current(&mut self, host: &Host) {
        // (What waits in the buffer goes first: the pictures stay in order.)
        self.present_staged(host);
        let Some(Current { frame, next, .. }) = self.current.take() else { return };
        if next > frame.each {
            return;
        }
        DROPPED.fetch_add(u64::from(frame.each.saturating_sub(next)), Relaxed);
        LATE.fetch_add(1, Relaxed);
        let interval = self.even().map(|even| even.interval(true));
        let shown =
            self.show(host, &frame.pictures, frame.set, frame.made_by, Shown::Kept, Sent::Present(interval), frame.aim.as_ref());
        if let Some((fence, value)) = &shown {
            crate::fgtimes::late(frame.times);
            crate::fgtimes::watch(frame.times, crate::fgtimes::What::Shown(frame.each), fence, *value);
        }
        self.last_shown = Some(Instant::now());
    }

    /// Every frame that waits is let go of as [`Self::finish_current`],
    /// oldest first: before a frame of the title's is presented as it is,
    /// or when nothing of ours is to be shown any more.
    fn flush(&mut self, host: &Host) {
        self.finish_current(host);
        while let Some(frame) = self.frames.pop_front() {
            self.current = Some(Current::of(frame, &mut self.clock));
            self.finish_current(host);
        }
        // The next gap between frames made is not one frame's.
        self.last_made = None;
    }

    /// Before a frame's pictures are made into set `set`: the frames still
    /// to show pictures of it are let go of first, with any older ones.
    fn free_set(&mut self, host: &Host, set: usize) {
        while self.current.as_ref().is_some_and(|c| c.frame.set == set) || self.frames.iter().any(|f| f.set == set) {
            if self.current.is_none() {
                let Some(frame) = self.frames.pop_front() else { break };
                self.current = Some(Current::of(frame, &mut self.clock));
            }
            self.finish_current(host);
        }
    }

    /// The title's frame `shown` (`size`, `format`, the planes `over` it)
    /// to be shown as it is, from the present queue, where the swap chain's
    /// buffers can only be written: copied into the next set's pictures on
    /// the graphics queue (`count` generated ones, as the generated frames
    /// have), and queued alone for the pacer. False if it could not be.
    fn queue_as_is(
        &mut self,
        host: &Host,
        shown: &crate::resource::HostTexture,
        over: &[Over],
        size: [u32; 2],
        format: DXGI_FORMAT,
        count: usize,
    ) -> bool {
        let slot = self.slot;
        self.free_set(host, slot);
        let Some(pictures) = self.pictures_for(slot, size, format, count, over) else { return false };
        let after = Some(self.released[slot]);
        let ran = self.run(host, CARD_KEPT, after, |list, _| copy_in(list, shown, over, &pictures, PICTURE_REST));
        self.retire(Box::new(pictures.clone()));
        if !ran {
            return false;
        }
        let made_by = self.sent;
        if crate::framewarp::active() && crate::framewarp::fg_mode() != crate::framewarp::FgMode::Off {
            use crate::framewarp::{Kind, Unwarped, note_unwarped};
            note_unwarped(Kind::Title, Unwarped::NoInputs, 1);
        }
        self.frames.push_back(Frame {
            pictures,
            set: slot,
            made_by,
            each: 0,
            aim: None,
            times: 0,
            tick: self.tick,
            made_at: None,
        });
        self.slot ^= 1;
        true
    }

    /// Frame Warp's copy of a frame's depth `depth` for set `set`
    /// (`crate::framewarp::FrameAim`): the pacer's warps read it after the
    /// title's next frame has written our copy for the generation again.
    /// The one there if it is like `depth`, else a new one.
    fn warp_depth_for(&mut self, set: usize, depth: &ID3D12Resource) -> Option<ID3D12Resource> {
        let (mut desc, key) = describe(depth);
        if let Some((made, _)) = self.warp_depth[set].as_ref().filter(|(_, made_for)| *made_for == key) {
            return Some(made.clone());
        }
        // As the generation's copy.
        desc.Alignment = 0;
        desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let made = texture(&desc, INPUT_REST)?;
        if let Some((old, _)) = self.warp_depth[set].replace((made.clone(), key)) {
            self.retire(Box::new(old));
        }
        Some(made)
    }

    /// One look of the pacer's ([`pacer`]): shows what is due of the frame
    /// being shown, and takes up the next one when that one is through. How
    /// long until the next look (zero: at once); none while no frame waits.
    /// While a picture sent is not in the window yet, the pacer looks at
    /// least every [`POLL`] for when it is ([`Self::lead`]).
    fn pace_once(&mut self, host: &Host) -> Option<Duration> {
        if let Some((sent, fence, value)) = &self.probe
            // SAFETY: our fence or the present line's.
            && unsafe { fence.GetCompletedValue() } >= *value
        {
            self.lead = lead_after(self.lead, sent.elapsed());
            self.probe = None;
        }
        let next = self.pace_frame(host);
        if self.probe.is_some() { Some(next.map_or(POLL, |wait| wait.min(POLL))) } else { next }
    }

    /// [`Self::pace_once`] for the frames.
    fn pace_frame(&mut self, host: &Host) -> Option<Duration> {
        self.land();
        // Even pacing: the picture copied into the buffer is presented once
        // its copy has run (the picture before it is on the screen by then).
        if let Some(staged) = &mut self.staged {
            let ran = match staged.ran {
                Some(ran) => ran,
                None => {
                    // SAFETY: the present line's fence.
                    if unsafe { self.line.GetCompletedValue() } < staged.copied {
                        return Some(POLL);
                    }
                    *staged.ran.insert(Instant::now())
                }
            };
            if let Some(left) = (ran + staged.delay).checked_duration_since(Instant::now())
                && !left.is_zero()
            {
                return Some(left);
            }
            self.present_staged(host);
        }
        if self.current.is_none() {
            let frame = self.frames.pop_front()?;
            self.current = Some(Current::of(frame, &mut self.clock));
        }
        let now = Instant::now();
        // SAFETY: our fence.
        let made = unsafe { self.fence.GetCompletedValue() };
        let current = self.current.as_mut()?;
        for frame in std::iter::once(&mut current.frame).chain(self.frames.iter_mut()) {
            if made >= frame.made_by {
                frame.made_at.get_or_insert(now);
            }
        }
        if let (Some(due), Some(at), false) = (current.due, current.frame.made_at, current.needed) {
            current.needed = true;
            self.clock.made(due, at + self.lead.min(due.step / 2));
        }
        // The first picture is in the window: the others go at their steps
        // from now, and the time between frames made is measured from it.
        if current.base.is_none()
            && let Some((fence, value)) = &current.first
            // SAFETY: our fence or the present line's.
            && unsafe { fence.GetCompletedValue() } >= *value
        {
            current.base = Some(now);
            self.card_interval = match self.last_made.replace(now) {
                Some(before) => smoothed(self.card_interval, now - before),
                // None measured yet: the title's.
                None => clamp_step(self.interval),
            };
        }
        let each = current.frame.each;
        // The next frame's pictures are made (or two more frames wait):
        // what is left of this one is late.
        let behind = self.frames.len() >= 2 || self.frames.front().is_some_and(|f| made >= f.made_by);
        let step = self.card_interval / (each + 1);
        // Held by the swap chain ([`held_from`]): each picture goes at once,
        // in order; the screen spaces them.
        let holding = held_interval().is_some();
        let even = if self.own_queue { even() } else { None };
        let clocked = (crate::gameclock::on() && !holding && even.is_none())
            .then(|| current.due.and_then(|due| Some((due.step, self.clock.at(due, current.next)?))))
            .flatten();
        let decision = if let Some((step, due)) = clocked {
            // Late: the next frame's first picture is made and due before
            // this one's next (each frame's are due before the next's).
            let behind = self.frames.len() >= 2
                || (now > due + step + step / 2 && self.frames.front().is_some_and(|f| made >= f.made_by));
            let seen = current.frame.made_at.is_some() && self.probe.is_none();
            match pace_clock(current.next, each, due, current.base, self.last_shown, step, self.lead, behind, now) {
                Pace::Wait(wait) if !seen => Pace::Wait(wait.min(POLL)),
                other => other,
            }
        } else if holding {
            Pace::Show(current.next)
        } else if even.is_some() {
            // SAFETY: the present line's fence.
            let sent_done = unsafe { self.line.GetCompletedValue() } >= self.shown;
            pace_even(current.next, each, self.frames.len(), sent_done)
        } else {
            pace(current.next, each, current.base, self.last_shown, step, self.lead, behind, now)
        };
        match decision {
            Pace::Wait(wait) => Some(wait),
            Pace::CatchUp(_) => {
                self.finish_current(host);
                Some(Duration::ZERO)
            }
            Pace::Show(k) => {
                let (pictures, set, made_by, aim, times) = (
                    current.frame.pictures.clone(),
                    current.frame.set,
                    current.frame.made_by,
                    current.frame.aim.clone(),
                    current.frame.times,
                );
                let shown = if k < each { Shown::Generated(k as usize) } else { Shown::Kept };
                let _zone = larp_tracy::zone!("frame generation: show a picture");
                // Even pacing: a frame's first picture is presented with its
                // copy (it shows when it is made); the others are copied now
                // and presented when the copy has run.
                let (send, staged) = match even.map(|even| (even.interval(k >= each), even.within)) {
                    None => (Sent::Present(None), None),
                    Some((interval, _)) if k == 0 => (Sent::Present(Some(interval)), None),
                    Some(staged) => (Sent::Copy, Some(staged)),
                };
                crate::fgtimes::sent(times, k.min(each));
                let first = self.show(host, &pictures, set, made_by, shown, send, aim.as_ref());
                if let Some((fence, value)) = &first {
                    crate::fgtimes::watch(times, crate::fgtimes::What::Shown(k.min(each)), fence, *value);
                }
                if let (Some((interval, within)), Some((_, copied))) = (staged, &first) {
                    self.staged = Some(Staged { copied: *copied, interval, ran: None, delay: staged_delay_now(within) });
                }
                self.last_shown = Some(Instant::now());
                if k > 0 && self.probe.is_none() && !holding && even.is_none() {
                    // Its picture was made: from now to the window is the
                    // copy and the present.
                    self.probe = first.clone().map(|(fence, value)| (now, fence, value));
                }
                let current = self.current.as_mut()?;
                current.next = k + 1;
                if k == 0 {
                    // Not shown: the steps go from now.
                    current.base = first.is_none().then_some(now);
                    current.first = first;
                }
                if k >= each {
                    self.current = None;
                }
                Some(Duration::ZERO)
            }
        }
    }

    /// Waits until every list of ours has run on the graphics queue and
    /// every show of ours has gone from the present queue (bounded: a
    /// removed device never signals).
    fn wait(&self) {
        let until = Instant::now() + Duration::from_secs(2);
        // SAFETY: our fence and the present line's.
        while unsafe { self.fence.GetCompletedValue() < self.sent || self.line.GetCompletedValue() < self.shown }
            && Instant::now() < until
        {
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    /// The pictures of set `set` for a frame of this size and format, with
    /// `count` generated ones, and our copies for the planes `over` it.
    fn pictures_for(
        &mut self,
        set: usize,
        size: [u32; 2],
        format: DXGI_FORMAT,
        count: usize,
        over: &[Over],
    ) -> Option<Arc<Pictures>> {
        let key = (size[0], size[1], format.0);
        let (over_descs, over_for): (Vec<_>, Vec<_>) = over.iter().map(|plane| describe(&plane.0.texture)).unzip();
        if let Some(p) =
            self.pictures[set].as_ref().filter(|p| p.made_for == key && p.generated.len() == count && p.over_for == over_for)
        {
            return Some(p.clone());
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let kept = texture(&desc, PICTURE_REST)?;
        let generated = (0..count).map(|_| texture(&desc, PICTURE_REST)).collect::<Option<Vec<_>>>()?;
        // As the title's, less what only its own use needs: a copy is
        // written by copies and read by the draw.
        let over = over_descs
            .into_iter()
            .zip(over)
            .map(|(mut desc, plane)| {
                desc.Alignment = 0;
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                Some((texture(&desc, OVER_REST)?, plane.1))
            })
            .collect::<Option<Vec<_>>>()?;
        let made = Arc::new(Pictures { kept, generated, over, made_for: key, over_for });
        if let Some(old) = self.pictures[set].replace(made.clone()) {
            self.retire(Box::new(old));
        }
        Some(made)
    }
}

/// Records into `list` (open, ours) the copies of the title's picture
/// `shown` into `pictures.kept`, left in `then`, and of the planes `over`
/// it into ours, left at rest.
fn copy_in(
    list: &ID3D12GraphicsCommandList,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    pictures: &Pictures,
    then: D3D12_RESOURCE_STATES,
) {
    // SAFETY: an open list of ours; the title's textures, read where the
    // layouts they have hold a copy's read or bracketed to where one does
    // (`crate::barriers::bracket`); our pictures and copies in their states
    // of rest.
    unsafe {
        let (mut read, mut unread) = crate::barriers::bracket(shown, crate::barriers::ACCESS_COPY_SOURCE);
        for plane in over {
            let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_COPY_SOURCE);
            read.extend(there);
            unread.extend(from);
        }
        crate::barriers::record_textures(list, &read);
        list.ResourceBarrier(&[transition(&pictures.kept, PICTURE_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyResource(&pictures.kept, &shown.texture);
        for ((ours, _), plane) in pictures.over.iter().zip(over) {
            list.ResourceBarrier(&[transition(ours, OVER_REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(ours, &plane.0.texture);
            list.ResourceBarrier(&[transition(ours, D3D12_RESOURCE_STATE_COPY_DEST, OVER_REST)]);
        }
        crate::barriers::record_textures(list, &unread);
        if then != D3D12_RESOURCE_STATE_COPY_DEST {
            list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_COPY_DEST, then)]);
        }
    }
}

/// Makes the feature `made` names (NGX's on `list`).
fn make_feature(list: &ID3D12GraphicsCommandList, made: Made) -> Option<Feature> {
    let _zone = larp_tracy::zone!("frame generation: make the feature");
    let (picture, render) = (made.picture, made.render);
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory("right before the frame generation feature is made");
    let of = match made.generator {
        Generator::Dlss => make_ngx(list, picture, render).map(Of::Ngx),
        generator @ (Generator::Fsr | Generator::Ditto) => match crate::fsrfg::Context::make(
            generator.library(),
            [picture.0, picture.1],
            DXGI_FORMAT(picture.2),
            render,
            made.flags,
        ) {
            Ok(context) => Some(Of::Fsr(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    flags = format_args!("{:#x}", made.flags),
                    "{} frame generation: {why}; the title's frames are presented as they are",
                    generator.name()
                );
                None
            }
        },
        Generator::Mvfg => match crate::mvfg::Context::make([picture.0, picture.1], DXGI_FORMAT(picture.2), render) {
            Ok(context) => Some(Of::Mvfg(context)),
            Err(why) => {
                tracing::error!(
                    picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                    render = format_args!("{}x{}", render[0], render[1]),
                    "MVFG frame generation: {why}; the title's frames are presented as they are"
                );
                None
            }
        },
    };
    memory("right after the frame generation feature is made");
    let of = of?;
    FEATURES[made.generator.index()].fetch_add(1, Relaxed);
    match &of {
        Of::Ngx(_) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            generated_each = generated_each(),
            "DLSS frame generation: feature made"
        ),
        Of::Fsr(context) => {
            if made.generator == Generator::Fsr {
                *held(&FSR_RUNS) = Some(context.provider.clone());
            }
            tracing::info!(
                picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
                render = format_args!("{}x{}", render[0], render[1]),
                flags = format_args!("{:#x}", made.flags),
                version = %context.provider,
                card_memory_mb = context.memory / (1 << 20),
                "{} frame generation: context made",
                made.generator.name()
            );
        }
        Of::Mvfg(context) => tracing::info!(
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            card_memory_mb = context.memory / (1 << 20),
            generated_each = generated_each(),
            "MVFG frame generation: context made"
        ),
    }
    Some(Feature { of, made_for: made })
}

/// Makes NGX's feature on `list` for pictures of `picture` and inputs of
/// `render`.
fn make_ngx(list: &ID3D12GraphicsCommandList, picture: (u32, u32, i32), render: [u32; 2]) -> Option<NgxFeature> {
    let ngx = crate::dlss::ngx()?;
    let _held = crate::dlss::lock();
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        tracing::error!(result = %result_text(result), "DLSS frame generation: no parameter map");
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", picture.0);
    map.set_u32(c"Height", picture.1);
    map.set_u32(c"DLSSG.BackbufferFormat", picture.2 as u32);
    map.set_u32(c"DLSSG.InternalWidth", render[0]);
    map.set_u32(c"DLSSG.InternalHeight", render[1]);
    map.set_u32(c"DLSSG.DynamicResolution", 0);
    crate::mfg::try_unlock_loaded_providers();
    let mut handle = std::ptr::null_mut();
    // SAFETY: an open list of ours, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list.as_raw(), NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
    crate::mfg::try_unlock_loaded_providers();
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        tracing::error!(
            result = %result_text(result),
            picture = format_args!("{}x{} format {}", picture.0, picture.1, picture.2),
            render = format_args!("{}x{}", render[0], render[1]),
            "DLSS frame generation: the feature could not be made; the title's frames are presented as they are"
        );
        if refused_at_any_size(result) {
            give_up(
                Generator::Dlss,
                format_args!("NGX would not make the feature ({})", result_text(result)),
                || {
                    to_try(
                        Generator::Dlss,
                        crate::dlss::model_folder().is_some(),
                        dlssg_version,
                    )
                },
            );
        }
        return None;
    }
    Some(NgxFeature { handle: handle as usize, params: params as usize })
}

/// Whether NGX's `result` for making the frame generation feature says this
/// system cannot run it at any size or format (`FeatureNotSupported`,
/// `FeatureNotFound`): then it is given up for the run, where other refusals
/// are kept for the pictures they were for, as other ones may be made.
fn refused_at_any_size(result: u32) -> bool {
    matches!(result, 0xBAD0_0001 | 0xBAD0_0004)
}

/// What one of NGX's evaluations is told, besides its index.
struct Evaluation<'a> {
    feature: &'a NgxFeature,
    pictures: &'a Pictures,
    inputs: &'a Inputs,
    view: &'a View,
    clip_to_earlier: [[f32; 4]; 4],
    earlier_to_clip: [[f32; 4]; 4],
    reset: bool,
    count: u32,
    /// The colour without the interface (`crate::hudless`), read as
    /// `DLSSG.HUDLess`; none: the input stays empty.
    hudless: Option<&'a ID3D12Resource>,
}

/// The DLSS-G scalars that follow from the upscaler's dispatch: what goes in
/// `DLSSG.JitterOffsetX/Y` and `DLSSG.MvecScaleX/Y`.
#[derive(Debug, PartialEq)]
struct DlssgScalars {
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
}

/// The DLSS-G scalars for a dispatch at `render` pixels with the upscaler's
/// `jitter` (render pixels) and motion vector scale `vectors_scale` (0: 1).
///
/// The jitter is the upscaler's, unchanged: in render pixels, with the same
/// signs. It used to be converted to clip space (`2 * jitter / render`, y
/// negated), about a thousandth of the pixel value, so DLSS-G took the
/// jittered frames as still and thin, bright edges (road markings, cloud
/// edges) shimmered in generated frames. Why pixels, and why y keeps its sign:
/// - Streamline's `sl::Constants::jitterOffset` is documented as "pixel space
///   jitter offset" (`include/sl_consts.h`). Its common constants are set once a
///   frame and read by both its DLSS and its DLSS-G features, so DLSS-G reads
///   the same value, signs included, that DLSS is given. larp's Streamline path
///   passes the raw jitter (`ForStreamline::constants`).
/// - larp's NGX upscaler gets the same raw jitter in `Jitter.Offset.X/Y`
///   (`crate::dlss`), y unchanged, and its picture is right. So the y sign is
///   the title's pixel convention (y down, as its motion vectors), the one DLSS
///   reads. The old negation came only from going to clip space, where y is up;
///   it has no place in pixels.
/// - dlssg-to-fsr3 hands `DLSSG.JitterOffsetX/Y` on to FidelityFX's
///   `jitterOffset`, which is in pixels, and `DLSSG.MvecScaleX/Y` to its
///   `motionVectorScale`, a scale to pixels. So the vector scale stays as the
///   upscaler has it, not normalized over the vector size as Streamline's
///   `mvecScale` is (normalizing it broke the background up on camera turns).
fn dlssg_scalars(render: [u32; 2], jitter: [f32; 2], vectors_scale: [f32; 2]) -> DlssgScalars {
    let _ = render; // Neither depends on the render size: both are in its pixels.
    let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
    DlssgScalars { jitter, vectors_scale: vectors_scale.map(scale) }
}

#[cfg(test)]
#[test]
fn dlssg_jitter_is_the_upscalers_in_render_pixels() {
    // A dispatch at 2000x832 with a jitter of (0.5, -0.25) pixels and vectors in
    // pixels. The clip-space conversion gave (0.0005, 0.0006): a thousandth, and
    // y turned. DLSS-G gets what the upscaler gets, as Streamline does.
    let s = dlssg_scalars([2000, 832], [0.5, -0.25], [0.0, 0.0]);
    assert_eq!(s.jitter, [0.5, -0.25]);
    assert_eq!(s.vectors_scale, [1.0, 1.0]);
    // A title's own scale passes through, not over the render or vector size.
    let s = dlssg_scalars([1280, 720], [-0.125, 0.375], [-1280.0, 720.0]);
    assert_eq!(s, DlssgScalars { jitter: [-0.125, 0.375], vectors_scale: [-1280.0, 720.0] });
}

/// When the jitter and sizes given to NGX's DLSS-G are logged: the first
/// evaluation, each change of the render or output size (dynamic resolution),
/// and the first [`ScalarsLog::DETAILED`] evaluations after each, so a capture
/// can be matched with the exact values NGX read.
#[derive(Default)]
struct ScalarsLog {
    /// Render and output size last logged.
    sizes: Option<([u32; 2], [u32; 2])>,
    /// Evaluations since `sizes` changed.
    since: u32,
}

impl ScalarsLog {
    const DETAILED: u32 = 16;

    /// Whether the evaluation at `render` into `output` changes the sizes
    /// (logged at info), is one of the first after a change (debug), or neither
    /// (trace).
    fn note(&mut self, render: [u32; 2], output: [u32; 2]) -> tracing::Level {
        if self.sizes != Some((render, output)) {
            self.sizes = Some((render, output));
            self.since = 0;
            return tracing::Level::INFO;
        }
        self.since = self.since.saturating_add(1);
        if self.since < Self::DETAILED { tracing::Level::DEBUG } else { tracing::Level::TRACE }
    }
}

static SCALARS_LOG: Mutex<ScalarsLog> = Mutex::new(ScalarsLog { sizes: None, since: 0 });

/// Logs what NGX's DLSS-G is given for generated frame `index`: the render and
/// output size, the upscaler's jitter and vector scale as they came, and the
/// exact `DLSSG.JitterOffsetX/Y` and `DLSSG.MvecScaleX/Y` values set.
fn log_scalars(inputs: &Inputs, output: [u32; 2], scalars: &DlssgScalars, index: u32) {
    let level = held(&SCALARS_LOG).note(inputs.render, output);
    macro_rules! say {
        ($lvl:ident, $msg:literal) => {
            tracing::$lvl!(
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                output = format_args!("{}x{}", output[0], output[1]),
                motion_vectors = format_args!("{}x{}", inputs.vectors_size[0], inputs.vectors_size[1]),
                upscaler_jitter = format_args!("{:?} {:?}", inputs.jitter[0], inputs.jitter[1]),
                upscaler_vectors_scale = format_args!("{:?} {:?}", inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter_offset = format_args!("{:?} {:?}", scalars.jitter[0], scalars.jitter[1]),
                mvec_scale = format_args!("{:?} {:?}", scalars.vectors_scale[0], scalars.vectors_scale[1]),
                index,
                $msg
            )
        };
    }
    match level {
        tracing::Level::INFO => say!(
            info,
            "DLSS frame generation: render or output size changed; the jitter and vector scale given to NGX"
        ),
        tracing::Level::DEBUG => {
            say!(debug, "DLSS frame generation: the jitter and vector scale given to NGX")
        }
        _ => say!(trace, "DLSS frame generation: the jitter and vector scale given to NGX"),
    }
}

#[cfg(test)]
#[test]
fn dlssg_scalars_logged_on_size_change() {
    use tracing::Level;
    let mut log = ScalarsLog::default();
    assert_eq!(log.note([1280, 720], [2560, 1440]), Level::INFO);
    for _ in 1..ScalarsLog::DETAILED {
        assert_eq!(log.note([1280, 720], [2560, 1440]), Level::DEBUG);
    }
    assert_eq!(log.note([1280, 720], [2560, 1440]), Level::TRACE);
    // Dynamic resolution: a new render size is logged again, then detailed again.
    assert_eq!(log.note([1152, 648], [2560, 1440]), Level::INFO);
    assert_eq!(log.note([1152, 648], [2560, 1440]), Level::DEBUG);
    // So is a new output size at the same render size.
    assert_eq!(log.note([1152, 648], [3440, 1440]), Level::INFO);
}

/// Evaluates NGX's generated frame `index` (from 1) on `list`; the result
/// code.
fn evaluate(list: &ID3D12GraphicsCommandList, e: &Evaluation, index: u32) -> u32 {
    let Some(ngx) = crate::dlss::ngx() else { return 0xBAD0_0000 };
    let map = Map { params: e.feature.params as *mut Params, layout: ngx.layout };
    let (inputs, view) = (e.inputs, e.view);
    let to_clip = single(&view.to_clip);
    let from_clip = single(&view.from_clip);
    let identity = single(&[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]);
    let [right, up, forward, at] = view.axes();
    let _held = crate::dlss::lock();
    map.set_resource(c"DLSSG.Backbuffer", e.pictures.kept.as_raw());
    map.set_resource(c"DLSSG.MVecs", inputs.copies.vectors.as_raw());
    map.set_resource(c"DLSSG.Depth", inputs.copies.depth.as_raw());
    map.set_resource(
        c"DLSSG.HUDLess",
        e.hudless.map_or(std::ptr::null_mut(), |t| t.as_raw() as *mut c_void),
    );
    map.set_resource(c"DLSSG.UI", std::ptr::null_mut());
    map.set_resource(c"DLSSG.UIAlpha", std::ptr::null_mut());
    map.set_resource(c"DLSSG.BidirectionalDistortionField", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputInterpolated", e.pictures.generated[index as usize - 1].as_raw());
    map.set_resource(c"DLSSG.OutputReal", std::ptr::null_mut());
    map.set_resource(c"DLSSG.OutputDisableInterpolation", std::ptr::null_mut());
    map.set_u32(c"DLSSG.MultiFrameCount", e.count);
    map.set_u32(c"DLSSG.MultiFrameIndex", index);
    map.set_pointer(c"DLSSG.CameraViewToClip", to_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToCameraView", from_clip.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToLensClip", identity.as_ptr().cast());
    map.set_pointer(c"DLSSG.ClipToPrevClip", e.clip_to_earlier.as_ptr().cast());
    map.set_pointer(c"DLSSG.PrevClipToClip", e.earlier_to_clip.as_ptr().cast());
    // In render pixels, as the upscaler is given them; see [`dlssg_scalars`] for
    // the units and the y sign.
    let scalars = dlssg_scalars(inputs.render, inputs.jitter, inputs.vectors_scale);
    map.set_f32(c"DLSSG.JitterOffsetX", scalars.jitter[0]);
    map.set_f32(c"DLSSG.JitterOffsetY", scalars.jitter[1]);
    map.set_f32(c"DLSSG.MvecScaleX", scalars.vectors_scale[0]);
    map.set_f32(c"DLSSG.MvecScaleY", scalars.vectors_scale[1]);
    log_scalars(inputs, [e.pictures.made_for.0, e.pictures.made_for.1], &scalars, index);
    map.set_f32(c"DLSSG.CameraPinholeOffsetX", 0.0);
    map.set_f32(c"DLSSG.CameraPinholeOffsetY", 0.0);
    for (names, v) in [
        ([c"DLSSG.CameraPosX", c"DLSSG.CameraPosY", c"DLSSG.CameraPosZ"], at),
        ([c"DLSSG.CameraUpX", c"DLSSG.CameraUpY", c"DLSSG.CameraUpZ"], up),
        ([c"DLSSG.CameraRightX", c"DLSSG.CameraRightY", c"DLSSG.CameraRightZ"], right),
        ([c"DLSSG.CameraFwdX", c"DLSSG.CameraFwdY", c"DLSSG.CameraFwdZ"], forward),
    ] {
        for (name, value) in names.into_iter().zip(v) {
            map.set_f32(name, value);
        }
    }
    map.set_f32(c"DLSSG.CameraNear", view.near);
    map.set_f32(c"DLSSG.CameraFar", view.far);
    map.set_f32(c"DLSSG.CameraFOV", view.fov);
    map.set_f32(c"DLSSG.CameraAspectRatio", view.aspect);
    map.set_u32(c"DLSSG.ColorBuffersHDR", u32::from(e.pictures.made_for.2 == DXGI_FORMAT_R16G16B16A16_FLOAT.0));
    map.set_u32(c"DLSSG.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSG.CameraMotionIncluded", 1);
    map.set_u32(c"DLSSG.Reset", u32::from(e.reset && index == 1));
    map.set_u32(c"DLSSG.NotRenderingGameFrames", 0);
    map.set_u32(c"DLSSG.OrthoProjection", 0);
    map.set_u32(c"DLSSG.MvecDilated", 0);
    map.set_u32(c"DLSSG.MvecJittered", u32::from(inputs.vectors_jittered));
    map.set_u32(c"DLSSG.MenuDetectionEnabled", 0);
    // The title's textures may be larger than the part a frame uses.
    for (base, size, used) in [
        ([c"DLSSG.MVecsSubrectBaseX", c"DLSSG.MVecsSubrectBaseY"], [c"DLSSG.MVecsSubrectWidth", c"DLSSG.MVecsSubrectHeight"], inputs.vectors_size),
        ([c"DLSSG.DepthSubrectBaseX", c"DLSSG.DepthSubrectBaseY"], [c"DLSSG.DepthSubrectWidth", c"DLSSG.DepthSubrectHeight"], inputs.render),
    ] {
        map.set_u32(base[0], 0);
        map.set_u32(base[1], 0);
        map.set_u32(size[0], used[0]);
        map.set_u32(size[1], used[1]);
    }
    // SAFETY: an open list of ours, a live feature and its map; the
    // matrices the map points to live until the call returns.
    unsafe { (ngx.evaluate)(list.as_raw(), e.feature.handle as *const c_void, map.params, std::ptr::null()) }
}

/// Why a generation failed where NGX's evaluation returned the failure
/// `result`.
fn evaluation_failure(result: u32) -> String {
    format!("an evaluation returned {}", result_text(result))
}

#[cfg(test)]
#[test]
fn a_failed_evaluation_names_its_result() {
    assert!(
        evaluation_failure(0xBAD0_0005)
            .starts_with("an evaluation returned 0xbad00005 (InvalidParameter: ")
    );
}

/// A plane the title lays over its picture (a title texture's host copy)
/// and the format it is read in.
pub(crate) type Over<'a> = (&'a crate::resource::HostTexture, DXGI_FORMAT);

/// `generator` goes off at the title's next present ([`switch`]) and stays
/// off: what failed would fail again.
///
/// `to_try` gives what the player can do about it, if anything; it is asked
/// only where this is the call that gives the generator up.
fn give_up(
    generator: Generator,
    why: std::fmt::Arguments,
    to_try: impl FnOnce() -> Option<String>,
) {
    let why = why.to_string();
    if GAVE_UP[generator.index()].set(why.clone()).is_ok() {
        let named = ASKED_GENERATOR.load(Relaxed) != 0;
        tracing::error!(
            "{}",
            give_up_line(generator, &why, named, to_try().as_deref())
        );
    }
}

/// The line that says `generator` is given up for the run: why, what
/// follows (`named`: a generator was asked for by name, so no other takes
/// over) and, on a line of its own, what to try.
fn give_up_line(generator: Generator, why: &str, named: bool, to_try: Option<&str>) -> String {
    let after = if named {
        "the title's frames are presented as they are"
    } else {
        "the other generator takes over where it can"
    };
    let to_try = to_try.map_or(String::new(), |what| format!("\n  to try: {what}"));
    format!(
        "{} frame generation is off for the rest of the run: {why}; {after}{to_try}",
        generator.name()
    )
}

/// Whether a generator is given up for the run, now that `failures` of its
/// generations failed in a row.
fn gives_up(failures: u32) -> bool {
    failures >= FAILURES_TO_GIVE_UP
}

/// Why a generator is given up after failures in a row, the last of them
/// for `why`.
fn failures_in_a_row(why: &str) -> String {
    format!("{FAILURES_TO_GIVE_UP} generations failed in a row, the last: {why}")
}

/// What a player can try once `generator` is given up after failed
/// generations: for DLSS, whose failures are NGX's refusals, another model
/// or another generator. `folder_named` is as for [`models_place`];
/// `dlssg_version` gives what is said of the model's version
/// ([`dlssg_version`]), and is asked only for DLSS.
fn to_try(
    generator: Generator,
    folder_named: bool,
    dlssg_version: impl FnOnce() -> String,
) -> Option<String> {
    (generator == Generator::Dlss).then(|| {
        format!(
            "another version of nvngx_dlssg.dll in {} ({}), or another generator: \
             LARP_FRAME_GENERATOR=fsr, mvfg or ditto, or the layer's menu (with none named, FSR takes over where it \
             can)",
            models_place(folder_named),
            dlssg_version()
        )
    })
}

#[cfg(test)]
mod give_up_tests {
    use super::{
        FAILURES_TO_GIVE_UP, Generator, failures_in_a_row, give_up_line, gives_up,
        refused_at_any_size, result_text, to_try,
    };

    #[test]
    fn dlss_is_given_up_only_where_ngx_refuses_the_feature_at_any_size() {
        for (result, name) in [
            (0xBAD0_0001, "FeatureNotSupported"),
            (0xBAD0_0004, "FeatureNotFound"),
        ] {
            assert!(refused_at_any_size(result), "{name}");
            assert!(
                result_text(result).contains(&format!("({name}: ")),
                "{name}"
            );
        }
        // A success, and refusals of a picture's size, format or memory.
        for result in [0x1, 0xBAD0_0000, 0xBAD0_0005, 0xBAD0_000D, 0xBAD0_000E] {
            assert!(!refused_at_any_size(result), "{}", result_text(result));
        }
    }

    #[test]
    fn a_generator_is_given_up_at_the_eighth_failure_in_a_row() {
        assert_eq!(FAILURES_TO_GIVE_UP, 8);
        assert!((0..8).all(|failures| !gives_up(failures)));
        assert!(gives_up(8) && gives_up(9));
    }

    #[test]
    fn the_reason_names_the_count_and_the_last_failure() {
        let why =
            failures_in_a_row("an evaluation returned 0xbad00005 (InvalidParameter: a parameter)");
        assert_eq!(
            why,
            "8 generations failed in a row, the last: an evaluation returned 0xbad00005 (InvalidParameter: a parameter)"
        );
    }

    #[test]
    fn what_to_try_is_said_for_dlss_with_the_models_version_and_the_other_generators() {
        let said = to_try(Generator::Dlss, true, || {
            "the nvngx_dlssg.dll loaded is version 310.2.1.0".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in the model folder LARP_DLSS_PATH (the nvngx_dlssg.dll loaded \
                 is version 310.2.1.0), or another generator"
            ),
            "{said}"
        );
        assert!(
            said.contains("with none named, FSR takes over where it can"),
            "{said}"
        );
        assert!(
            said.contains("LARP_FRAME_GENERATOR=fsr, mvfg or ditto"),
            "{said}"
        );
    }

    #[test]
    fn without_a_model_folder_what_to_try_names_the_programs_own() {
        let said = to_try(Generator::Dlss, false, || {
            "its version is not known".to_owned()
        })
        .expect("advice");
        assert!(
            said.starts_with(
                "another version of nvngx_dlssg.dll in larp.exe's folder, as LARP_DLSS_PATH names no model folder (its \
                 version is not known), or another generator"
            ),
            "{said}"
        );
    }

    #[test]
    fn nothing_to_try_is_said_for_the_other_generators_and_no_file_is_read() {
        for generator in [Generator::Fsr, Generator::Mvfg, Generator::Ditto] {
            assert_eq!(
                to_try(generator, true, || panic!("the version was asked for")),
                None,
                "{generator:?}"
            );
        }
    }

    #[test]
    fn the_line_says_the_generator_why_and_what_follows() {
        assert_eq!(
            give_up_line(Generator::Fsr, "no fence", false, None),
            "FSR frame generation is off for the rest of the run: no fence; the other generator takes over where it can"
        );
        assert_eq!(
            give_up_line(Generator::Dlss, "no fence", true, None),
            "DLSS frame generation is off for the rest of the run: no fence; the title's frames are presented as they are"
        );
    }

    #[test]
    fn what_to_try_is_on_a_second_indented_line() {
        let line = give_up_line(
            Generator::Dlss,
            "8 failed, the last: 0xbad00005",
            true,
            Some("another model"),
        );
        let lines: Vec<&str> = line.lines().collect();
        assert_eq!(lines.len(), 2, "{line}");
        assert!(
            lines[0].contains("0xbad00005") && lines[0].ends_with("presented as they are"),
            "{line}"
        );
        assert_eq!(lines[1], "  to try: another model");
    }
}

/// Inputs gathered so far are let go: no present takes them.
fn forget_inputs() {
    {
        let mut pending = held(&PENDING);
        pending.clear();
        PENDING_ANY.store(false, Relaxed);
    }
    *held(&SUBMITTED) = None;
    *held(&COPIES) = None;
}

/// Takes up `wanted`, the generator and count asked for, at this present
/// of the title's where they are not the ones in use (the module's comment
/// says what each change does); the count in use after.
fn switch(
    presenting: &mut Option<Presenting>,
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    own_queue: bool,
    window: ([u32; 2], DXGI_FORMAT),
    (generator, wanted): (Generator, u32),
) -> u32 {
    let current = generated_each();
    if wanted == current && (wanted == 0 || running() == Some(generator)) {
        return current;
    }
    if wanted == 0 {
        if let Some(mut p) = presenting.take() {
            // The last frames' own pictures before the caller presents this
            // one; then nothing of ours runs when all of it is released.
            p.flush(host);
            p.wait();
            p.land();
        }
        forget_inputs();
        GENERATED_EACH.store(0, Relaxed);
        RUNNING.store(0, Relaxed);
        tracing::info!("frame generation: off; the title's frames are presented as they are");
        return 0;
    }
    match presenting {
        Some(p) => {
            p.anew = true;
            p.earlier = None;
            p.failures = 0;
        }
        None => {
            // Of frames before it was on, and maybe of one long before.
            forget_inputs();
            let Some(made) = Presenting::new(host, swap_chain, own_queue, window) else {
                give_up(generator, format_args!("no fence"), || None);
                return 0;
            };
            *presenting = Some(made);
            static PACER: Once = Once::new();
            PACER.call_once(|| {
                let _ = std::thread::Builder::new().name("larp-frame-pacer".into()).spawn(pacer);
            });
        }
    }
    GENERATED_EACH.store(wanted, Relaxed);
    RUNNING.store(generator.index() as u32 + 1, Relaxed);
    tracing::info!(
        generated_each = wanted,
        "{} frame generation: on, {wanted} generated to each frame of the title ({}x)",
        generator.name(),
        wanted + 1
    );
    wanted
}

/// The title presents `shown` (a title texture's host copy of `size`)
/// with the planes `over` it, in a window of `window`; `format` is the
/// swap chain's, which fits `shown`; `own_queue`: the swap chain is on the
/// host's present queue. True: its picture is shown by us, after the
/// frames generated before it. False: the caller presents it as it always
/// did (`plain`: it has to, the frame is read back at once), and nothing
/// of ours waits to be shown.
#[allow(clippy::too_many_arguments)]
pub(crate) fn present(
    host: &Host,
    swap_chain: &IDXGISwapChain3,
    own_queue: bool,
    shown: &crate::resource::HostTexture,
    over: &[Over],
    size: [u32; 2],
    window: [u32; 2],
    format: DXGI_FORMAT,
    plain: bool,
) -> bool {
    // For `crate::fgtimes`: the title's present, and its frame's pads read.
    let title_at = Instant::now();
    let title_read = crate::reflex::take_presented_read();
    let title_tick = crate::reflex::take_presented_tick();
    // The frame's colour without the interface: this present's texture joins the
    // ring of textures the title presents, and the first copy submitted for it
    // since its last present, if any, is it (`crate::hudless`). Consumed
    // here whether or not this frame is generated: a copy of an earlier
    // frame's composite is never taken for a later one's.
    let hudless = crate::hudless::presented(&shown.texture);
    let target = wanted();
    if target.1 == 0 && generated_each() == 0 {
        // Off, and nothing of ours is left.
        return false;
    }
    let mut presenting = held(&PRESENTING);
    let _zone = larp_tracy::zone!("frame generation: present");
    // Turned off since the caller chose the swap chain's queue: on the
    // present queue, the swap chain takes no picture from the caller's
    // present, so this last one is shown by us, before what waits is
    // let go of ([`switch`]); the caller makes the swap chain again on the
    // graphics queue for the next.
    let mut last_by_us = false;
    if target.1 == 0
        && own_queue
        && let Some(p) = presenting.as_mut()
        && p.own_queue
        && p.swap_chain == *swap_chain
    {
        p.window = (window, format);
        last_by_us = p.queue_as_is(host, shown, over, size, format, generated_each() as usize);
    }
    let each = switch(&mut presenting, host, swap_chain, own_queue, (window, format), target);
    if each == 0 {
        return last_by_us;
    }
    if held_interval().is_some()
        && let Some(extra) = brake_asked()
    {
        presenting = brake(presenting, extra);
    }
    let generator = target.0;
    let Some(p) = presenting.as_mut() else { return false };
    p.tick = title_tick;
    log_pacing(p.card_interval, p.lead, p.clock.delay());
    if p.swap_chain != *swap_chain || p.own_queue != own_queue {
        // Another swap chain (the window it was made for went): what still
        // waits goes to the one it was made for first.
        p.flush(host);
        p.wait();
        p.swap_chain = swap_chain.clone();
        p.own_queue = own_queue;
    }
    // (A frame that steps aside below records no list of ours.)
    p.land();
    p.window = (window, format);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    let now = Instant::now();
    if let Some(last) = p.last.replace(now) {
        p.step = now.duration_since(last);
        // Half the last step and half the one before: one long frame does
        // not double the next frame's steps.
        let step = clamp_step(p.step);
        p.interval = (p.interval + step) / 2;
        // Even pacing: the refreshes a picture stays follow the title's rate,
        // once a frame.
        let mean = frame_mean(EVEN_FRAME_US.load(Relaxed), step);
        EVEN_FRAME_US.store(mean, Relaxed);
        if EVEN_ASKED.load(Relaxed)
            && let Some(wanted) = within_for(Duration::from_micros(u64::from(mean)), each, REFRESH_HZ.load(Relaxed))
        {
            let (within, streak) = within_next(EVEN_WITHIN.load(Relaxed), wanted, EVEN_STREAK.load(Relaxed));
            EVEN_WITHIN.store(within, Relaxed);
            EVEN_STREAK.store(streak, Relaxed);
        }
        // `auto`: the count follows the title's rate; a change is taken at
        // the next present. Not over a count asked for since.
        if AUTO_ASKED.load(Relaxed) {
            let was = ASKED.load(Relaxed);
            let (count, streak) = auto_next(was, mean, AUTO_STREAK.load(Relaxed), auto_bounds());
            AUTO_STREAK.store(streak, Relaxed);
            if count != was && AUTO_ASKED.load(Relaxed) {
                let _ = ASKED.compare_exchange(was, count, Relaxed, Relaxed);
            }
        }
    }
    let inputs = held(&SUBMITTED).take();
    // Why this frame is presented as it is, if it is. From the present
    // queue, it is shown by us, after what still waits; otherwise the
    // caller presents it, and what still waits of ours goes before it.
    let aside = |p: &mut Presenting, counter: &AtomicU64| {
        counter.fetch_add(1, Relaxed);
        p.anew = true;
        p.earlier = None;
        if p.own_queue && p.queue_as_is(host, shown, over, size, format, each as usize) {
            wake_pacer();
            return true;
        }
        p.flush(host);
        false
    };
    if plain {
        if own_queue {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    "frame generation: a frame to read back is shown as it is from the present queue, and not read \
                     back (said once)"
                );
            }
        }
        return aside(p, &STEPPED_ASIDE);
    }
    let Some(inputs) = inputs else {
        if generator == Generator::Dlss {
            p.make_ahead(host, (size[0], size[1], format.0));
        }
        return aside(p, &NO_INPUTS);
    };
    // The first picture of the world, once a run: not shown. The title grades
    // it before its exposure has measured anything, and it is white from edge
    // to edge (254 to 255 of 255, with any upscaler, with and without
    // generated frames, 24/12/2026); its next one is black, where its fade
    // begins. The loading picture stays for the 30 ms.
    static FIRST: AtomicBool = AtomicBool::new(true);
    if FIRST.swap(false, Relaxed) && !std::env::var("LARP_FIRST_PICTURE").is_ok_and(|v| v.trim() == "1") {
        tracing::info!("the world's first picture is not shown: the title makes it white (LARP_FIRST_PICTURE=1 shows it)");
        p.anew = true;
        p.earlier = None;
        return true;
    }
    let Some(view) = inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                camera = ?inputs.camera,
                planes = ?inputs.planes,
                fov = inputs.fov,
                "frame generation: the title's viewport record is not the camera of its upscaler dispatch (no \
                 record, axes not of length one and at right angles, or other planes or field of view); such frames \
                 are presented as they are (said once; counted)"
            );
        }
        return aside(p, &NO_CAMERA);
    };
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                camera = ?inputs.camera,
                render = format_args!("{}x{}", inputs.render[0], inputs.render[1]),
                motion_vectors = format_args!("{}x{} scale {} {}", inputs.vectors_size[0], inputs.vectors_size[1], inputs.vectors_scale[0], inputs.vectors_scale[1]),
                jitter = format_args!("{} {}", inputs.jitter[0], inputs.jitter[1]),
                depth_inverted = inputs.depth_inverted,
                picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                window = format_args!("{}x{}", window[0], window[1]),
                planes_over = over.len(),
                "frame generation: the first frame with inputs"
            );
        }
    }
    let failed = &FAILED[generator.index()];
    let picture = (size[0], size[1], format.0);
    let wanted = Made {
        generator,
        picture,
        render: inputs.render,
        flags: match generator {
            Generator::Dlss | Generator::Mvfg => 0,
            Generator::Fsr | Generator::Ditto => {
                crate::fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
            }
        },
    };
    if p.refused == Some(wanted) {
        return aside(p, failed);
    }
    // This frame's pictures go into the set the frame before last used:
    // what is left of that one goes first.
    let slot = p.slot;
    p.free_set(host, slot);
    let Some(pictures) = p.pictures_for(slot, size, format, each as usize, over) else {
        give_up(
            generator,
            format_args!("no textures for the generated frames"),
            || None,
        );
        return aside(p, failed);
    };
    let reset = p.anew || inputs.reset || p.earlier.is_none();
    let earlier = p.earlier.unwrap_or(view);
    let mut feature = p.feature.clone().filter(|f| f.made_for == wanted);
    let mut made = None;
    // Why the generation failed, if it did.
    let mut failure: Option<String> = None;
    let swap_chain = p.swap_chain.as_raw();
    let frame_ms = p.step.as_secs_f32() * 1000.0;
    // The colour without the interface is only wanted where the interface is no
    // plane of the present ([`crate::hudless`]).
    let hudless = if over.is_empty() { hudless } else { None };
    // On the present queue, the set's last show may still be to read it.
    // `crate::cardpace`: the card's mark once the title's work of this frame
    // has run, ahead of our list.
    p.behind_compute(host);
    if crate::cardpace::on() && host.signal_own(&p.fence, p.sent + 1).is_ok() {
        p.sent += 1;
        crate::cardpace::title_done(&p.fence, p.sent);
    }
    let after = p.own_queue.then_some(p.released[slot]);
    // Frame Warp (`crate::framewarp`): the pacer turns this frame's pictures
    // at their shows, reading the frame's depth from our copy for this set
    // (the title's next frame writes the generation's again before then).
    let warp_depth = if crate::framewarp::active()
        && crate::framewarp::fg_mode() != crate::framewarp::FgMode::Off
        && !over.is_empty()
    {
        p.warp_depth_for(slot, &inputs.copies.depth)
    } else {
        None
    };
    // Larp's own generation, beside the title's next frame: only the copies
    // of what it reads are made on the graphics queue.
    let beside = if generator == Generator::Mvfg
        && on_compute()
        && p.own_queue
        && warp_depth.is_none()
        && !crate::fgdump::wanted()
        && p.has_compute(host)
    {
        p.compute_inputs_for(slot, [&inputs.copies.depth, &inputs.copies.vectors])
    } else {
        None
    };
    let ran = if let Some([depth, vectors]) = &beside {
        let copied = p.run(host, CARD_KEPT, after, |list, _| {
            copy_in(list, shown, over, &pictures, PICTURE_REST);
            // SAFETY: an open list of ours; ours all, in their states of rest
            // and left there.
            unsafe {
                let (from, to) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
                let copies = &inputs.copies;
                list.ResourceBarrier(&[
                    transition(&copies.depth, INPUT_REST, from),
                    transition(&copies.vectors, INPUT_REST, from),
                    transition(depth, PICTURE_REST, to),
                    transition(vectors, PICTURE_REST, to),
                ]);
                list.CopyResource(depth, &copies.depth);
                list.CopyResource(vectors, &copies.vectors);
                list.ResourceBarrier(&[
                    transition(&copies.depth, from, INPUT_REST),
                    transition(&copies.vectors, from, INPUT_REST),
                    transition(depth, to, PICTURE_REST),
                    transition(vectors, to, PICTURE_REST),
                ]);
            }
        });
        copied
            && p.run_compute(host, |list| {
                if feature.is_none() {
                    made = Some(make_feature(list, wanted).map(Arc::new));
                    feature = made.clone().flatten();
                }
                let Some(Of::Mvfg(context)) = feature.as_ref().map(|f| &f.of) else { return };
                let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                let turn = |back: bool| {
                    let ends = |r: &ID3D12Resource, used| {
                        if back { transition(r, used, PICTURE_REST) } else { transition(r, PICTURE_REST, used) }
                    };
                    let mut all = vec![ends(&pictures.kept, read), ends(depth, read), ends(vectors, read)];
                    all.extend(pictures.generated.iter().map(|g| ends(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)));
                    // SAFETY: an open list of ours; ours all, in their states of rest.
                    unsafe { list.ResourceBarrier(&all) };
                };
                turn(false);
                let frame = crate::mvfg::Frame {
                    depth,
                    vectors,
                    picture: &pictures.kept,
                    outputs: &pictures.generated,
                    size,
                    format,
                    render: inputs.vectors_size,
                    vectors_scale: inputs.vectors_scale,
                    planes: inputs.planes,
                    depth_inverted: inputs.depth_inverted,
                    reset,
                };
                failure = context.generate(list, &frame).err();
                turn(true);
            })
    } else {
        p.run(host, CARD_KEPT, after, |list, zones| {
        if feature.is_none() {
            made = Some(make_feature(list, wanted).map(Arc::new));
            feature = made.clone().flatten();
        }
        copy_in(list, shown, over, &pictures, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if let Some(depth) = &warp_depth {
            // SAFETY: an open list of ours; both copies ours, at rest, and
            // left there.
            unsafe {
                list.ResourceBarrier(&[
                    transition(&inputs.copies.depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(depth, INPUT_REST, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                list.CopyResource(depth, &inputs.copies.depth);
                list.ResourceBarrier(&[
                    transition(&inputs.copies.depth, D3D12_RESOURCE_STATE_COPY_SOURCE, INPUT_REST),
                    transition(depth, D3D12_RESOURCE_STATE_COPY_DEST, INPUT_REST),
                ]);
            }
        }
        // SAFETY: an open list of ours; our pictures in their states of
        // rest (the title's in `NON_PIXEL_SHADER_RESOURCE`), which they are
        // left in.
        unsafe {
            if let Some(feature) = &feature {
                let to_write: Vec<_> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, PICTURE_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))
                    .collect();
                list.ResourceBarrier(&to_write);
                // The colour without the interface, read by the evaluation
                // (ours, a copy's destination at rest).
                if let Some(hudless) = &hudless {
                    list.ResourceBarrier(&[transition(
                        hudless,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )]);
                }
                zones.mark(list, feature.made_for.generator.card_name());
                match &feature.of {
                    Of::Ngx(ngx) => {
                        let evaluation = Evaluation {
                            feature: ngx,
                            pictures: &pictures,
                            inputs: &inputs,
                            view: &view,
                            clip_to_earlier: single(&view.clip_to_clip_of(&earlier)),
                            earlier_to_clip: single(&earlier.clip_to_clip_of(&view)),
                            reset,
                            count: each,
                            hudless: hudless.as_ref(),
                        };
                        for index in 1..=each {
                            let result = evaluate(list, &evaluation, index);
                            if !succeeded(result) {
                                failure = Some(evaluation_failure(result));
                                break;
                            }
                        }
                    }
                    Of::Fsr(context) => {
                        // DittoSR's generation ignores the picture without the
                        // interface its configuration names, and moves all it is
                        // given: it is given that picture, and the interface is
                        // put back over its frame, unmoved ([`crate::mvfg::interface`]).
                        let bare = hudless.as_ref().filter(|h| {
                            context.library() == crate::ffx::Library::Ditto && crate::mvfg::interface_ready() && {
                                let (a, b) = (h.GetDesc(), pictures.kept.GetDesc());
                                (a.Width, a.Height, a.Format) == (b.Width, b.Height, b.Format)
                            }
                        });
                        let [right, up, forward, position] = view.axes();
                        let frame = crate::fsrfg::Frame {
                            swap_chain,
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: bare.unwrap_or(&pictures.kept),
                            output: &pictures.generated[0],
                            size,
                            format,
                            render: inputs.render,
                            jitter: inputs.jitter,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            fov: inputs.fov,
                            frame_ms,
                            reset,
                            position,
                            up,
                            right,
                            forward,
                            hudless: hudless.as_ref(),
                        };
                        failure = context.generate(list, &frame).err();
                        if let (None, Some(bare)) = (&failure, bare) {
                            let generated = &pictures.generated[..1];
                            if let Err(why) = crate::mvfg::interface(list, &pictures.kept, bare, generated, size, format) {
                                static SAID: AtomicBool = AtomicBool::new(false);
                                if !SAID.swap(true, Relaxed) {
                                    tracing::warn!("DittoSR frame generation: the interface not put back ({why})");
                                }
                            }
                        }
                    }
                    Of::Mvfg(context) => {
                        let frame = crate::mvfg::Frame {
                            depth: &inputs.copies.depth,
                            vectors: &inputs.copies.vectors,
                            picture: &pictures.kept,
                            outputs: &pictures.generated,
                            size,
                            format,
                            render: inputs.vectors_size,
                            vectors_scale: inputs.vectors_scale,
                            planes: inputs.planes,
                            depth_inverted: inputs.depth_inverted,
                            reset,
                        };
                        failure = context.generate(list, &frame).err();
                    }
                }
                let to_show: Vec<_> = pictures
                    .generated
                    .iter()
                    .map(|g| transition(g, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PICTURE_REST))
                    .collect();
                list.ResourceBarrier(&to_show);
                if crate::fgdump::wanted() {
                    let mut textures = vec![
                        ("pic", &pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                        ("dep", &inputs.copies.depth, INPUT_REST),
                        ("mv", &inputs.copies.vectors, INPUT_REST),
                    ];
                    let names = ["g1", "g2", "g3", "g4", "g5"];
                    textures.extend(pictures.generated.iter().zip(names).map(|(g, name)| (name, g, PICTURE_REST)));
                    let text = format!(
                        "generator={}\neach={each}\nrender={} {}\nvectors_size={} {}\nvectors_scale={} {}\njitter={} {}\n\
                         planes={} {}\ndepth_inverted={}\nreset={reset}\nframe_ms={frame_ms}\n",
                        generator.name(),
                        inputs.render[0],
                        inputs.render[1],
                        inputs.vectors_size[0],
                        inputs.vectors_size[1],
                        inputs.vectors_scale[0],
                        inputs.vectors_scale[1],
                        inputs.jitter[0],
                        inputs.jitter[1],
                        inputs.planes[0],
                        inputs.planes[1],
                        inputs.depth_inverted,
                    );
                    crate::fgdump::frame(list, text, &textures);
                }
                if let Some(hudless) = &hudless {
                    list.ResourceBarrier(&[transition(
                        hudless,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
            }
            list.ResourceBarrier(&[transition(&pictures.kept, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, PICTURE_REST)]);
        }
        })
    };
    // What the lists name, until they have run.
    p.retire(Box::new((pictures.clone(), inputs.copies.clone(), feature.clone(), hudless.clone(), beside)));
    match made {
        Some(Some(new)) => {
            if let Some(old) = p.feature.replace(new) {
                p.retire(Box::new(old));
            }
        }
        Some(None) => p.refused = Some(wanted),
        None => {}
    }
    if !ran {
        // Nothing of ours ran: the caller's copy shows the frame.
        give_up(
            generator,
            format_args!("a list of ours did not run"),
            || None,
        );
        return aside(p, failed);
    }
    let not_generated = feature.is_none() || failure.is_some();
    if not_generated {
        failed.fetch_add(1, Relaxed);
        if let Some(why) = failure {
            static SAID: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
            if !SAID[generator.index()].swap(true, Relaxed) {
                tracing::error!(
                    "{} frame generation: {why}; the frame is presented as it is (said once; counted)",
                    generator.name()
                );
            }
            p.failures += 1;
            if gives_up(p.failures) {
                give_up(
                    generator,
                    format_args!("{}", failures_in_a_row(&why)),
                    || {
                        to_try(
                            generator,
                            crate::dlss::model_folder().is_some(),
                            dlssg_version,
                        )
                    },
                );
            }
        }
    }
    let generated = if not_generated {
        // The title's picture is in ours: shown from there, alone.
        p.anew = true;
        p.earlier = None;
        0
    } else {
        p.failures = 0;
        p.anew = false;
        p.earlier = Some(view);
        RESETS.fetch_add(u64::from(reset), Relaxed);
        GENERATED[generator.index()].fetch_add(u64::from(each), Relaxed);
        crate::host::frames_generated();
        each
    };
    // Shown by the pacer, in the card's time: the generated pictures, then
    // the title's own, at even steps from when the first is in the window.
    let made_by = p.sent;
    let aim = crate::framewarp::frame_aim(
        view,
        inputs.consumed,
        inputs.reset,
        reset,
        warp_depth.map(|depth| (depth, inputs.render, inputs.depth_inverted)),
        generated,
        over.len(),
    );
    let times = crate::fgtimes::frame(title_at, title_read, title_tick, generated);
    crate::fgtimes::watch(times, crate::fgtimes::What::Made, &p.fence, made_by);
    p.frames.push_back(Frame {
        pictures,
        set: slot,
        made_by,
        each: generated,
        aim,
        times,
        tick: title_tick,
        made_at: None,
    });
    p.slot ^= 1;
    drop(presenting);
    wake_pacer();
    true
}

/// `LARP_FG_FLIP=<seconds>`, for tests: what is asked for goes to off and
/// back every that many seconds from the first present, as the settings
/// menu would change it: between two of the title's presents (called by
/// the host before it looks at what is asked for).
pub(crate) fn flip_for_test() {
    static EVERY: OnceLock<Option<Duration>> = OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("LARP_FG_FLIP")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&s| s > 0)
            .map(Duration::from_secs)
    });
    let Some(every) = every else { return };
    // When it last went, and the count to go back to.
    static LAST: Mutex<Option<(Instant, u32)>> = Mutex::new(None);
    let mut last = held(&LAST);
    let now = Instant::now();
    let Some((at, saved)) = *last else {
        *last = Some((now, 0));
        return;
    };
    if now.duration_since(at) < every {
        return;
    }
    let asked = ASKED.load(Relaxed);
    let (to, saved) = if asked != 0 { (0, asked) } else { (saved, saved) };
    ASKED.store(to, Relaxed);
    tracing::info!(asked = to, "frame generation: asked for {to} generated (LARP_FG_FLIP)");
    *last = Some((now, saved));
}

/// Every ten seconds while frame generation is on, what the pacer did
/// since the last line: the title's frames, the pictures shown, the title's
/// pictures shown late and generated ones let go, the frames presented as
/// they are, the card's smoothed time between frames and how far ahead of
/// their steps the pictures after a frame's first are sent.
fn log_pacing(card_interval: Duration, lead: Duration, delay: Duration) {
    static LAST: Mutex<Option<(Instant, [u64; 5])>> = Mutex::new(None);
    let counts = [
        TITLE_FRAMES.load(Relaxed),
        PRESENTED.load(Relaxed),
        LATE.load(Relaxed),
        DROPPED.load(Relaxed),
        STEPPED_ASIDE.load(Relaxed) + NO_INPUTS.load(Relaxed) + NO_CAMERA.load(Relaxed),
    ];
    let now = Instant::now();
    let mut last = held(&LAST);
    if last.is_none() {
        REFRESH_HZ.store(crate::hwinfo::refresh_hz(), Relaxed);
    }
    if let Some((at, before)) = *last {
        let seconds = now.duration_since(at).as_secs_f64();
        if seconds < 10.0 {
            return;
        }
        // The screen is asked again only while even pacing uses its rate
        // (or has none yet): pictures sent as made do not need it.
        if even().is_some() || REFRESH_HZ.load(Relaxed) == 0 {
            REFRESH_HZ.store(crate::hwinfo::refresh_hz(), Relaxed);
        }
        let d: Vec<u64> = counts.iter().zip(before).map(|(now, before)| now.saturating_sub(before)).collect();
        let ms = |us: u64| format!("{:.1}", us as f64 / 1000.0);
        let braked = BRAKED.swap(0, Relaxed);
        let braked_us = BRAKED_US.swap(0, Relaxed);
        crate::cardpace::log_line();
        crate::framecamera::log_line();
        tracing::info!(
            held = held_interval().unwrap_or(0),
            even = even().map_or(0, |even| even.within * 10 + even.across),
            refresh_hz = REFRESH_HZ.load(Relaxed),
            staged_delay_ms = %ms(even().map_or(0, |even| staged_delay_now(even.within).as_micros() as u64)),
            presents_over_2ms = PRESENT_SLOW.swap(0, Relaxed),
            present_longest_ms = %ms(PRESENT_LONGEST_US.swap(0, Relaxed)),
            braked,
            brake_mean_ms = %ms(braked_us.checked_div(braked).unwrap_or(0)),
            brake_longest_ms = %ms(BRAKED_LONGEST_US.swap(0, Relaxed)),
            seconds = format_args!("{seconds:.1}"),
            title_frames = d[0],
            shown = d[1],
            late = d[2],
            dropped = d[3],
            aside = d[4],
            card_interval_ms = format_args!("{:.1}", card_interval.as_secs_f64() * 1000.0),
            lead_ms = format_args!("{:.1}", lead.as_secs_f64() * 1000.0),
            clock_delay_ms = format_args!("{:.1}", delay.as_secs_f64() * 1000.0),
            "frame generation: pacing"
        );
    }
    *last = Some((now, counts));
}

/// Whether larp's own frame generation is asked for (and can generate):
/// the swap chain is made on the host's present queue then (`crate::host`),
/// before the title's present that takes it up, and made again on the
/// graphics queue before the one that turns it off.
pub(crate) fn asked_on() -> bool {
    wanted().1 > 0
}

/// The swap chain is about to be made again on another queue: what still
/// waits of ours goes to it now, and frame generation lets go of it; its
/// side is made again at the title's next present, for the new one.
pub(crate) fn forget_swap_chain() {
    let mut presenting = held(&PRESENTING);
    if let Some(mut p) = presenting.take() {
        if let Some(host) = crate::host::host() {
            p.flush(host);
        }
        p.wait();
        p.land();
    }
    GENERATED_EACH.store(0, Relaxed);
    RUNNING.store(0, Relaxed);
}

/// The swap chain's buffers are about to be made again: nothing of ours
/// waits to be shown, and no list of ours that names a buffer still runs.
pub(crate) fn before_resize() {
    let mut presenting = held(&PRESENTING);
    let Some(p) = presenting.as_mut() else { return };
    let left = p.current.take().map_or(0, |c| (c.frame.each + 1).saturating_sub(c.next))
        + p.frames.drain(..).map(|f| f.each + 1).sum::<u32>();
    // (A picture copied into a buffer and not presented goes with them.)
    let left = left + u32::from(p.staged.take().is_some());
    DROPPED.fetch_add(u64::from(left), Relaxed);
    p.last_made = None;
    p.anew = true;
    p.earlier = None;
    p.wait();
}

/// Clamps a measured frame step before it is smoothed in.
fn clamp_step(step: Duration) -> Duration {
    step.clamp(Duration::from_millis(4), Duration::from_millis(160))
}

/// The thread that shows the frames that wait, each picture at its time
/// ([`Presenting::pace_once`]).
fn pacer() {
    crate::host::frame_thread();
    let Some(host) = crate::host::host() else { return };
    let mut presenting = held(&PRESENTING);
    loop {
        crate::gameclock::keep_priority();
        let next = presenting.as_mut().and_then(|p| p.pace_once(host));
        if let Some(nap) = crate::gameclock::nap() {
            if next.is_none_or(|wait| !wait.is_zero()) {
                // (Woken in between: the event stays set until it sleeps.)
                drop(presenting);
                nap.sleep(next);
                presenting = held(&PRESENTING);
            }
            continue;
        }
        presenting = match next {
            None => WAITING.wait(presenting).unwrap_or_else(|e| e.into_inner()),
            Some(wait) if wait.is_zero() => presenting,
            Some(wait) => WAITING.wait_timeout(presenting, wait).unwrap_or_else(|e| e.into_inner()).0,
        };
    }
}

/// The report's line (diagnostics builds): what was counted since the last;
/// none for a stretch it was off all through.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let seconds = held(&LAST).replace(Instant::now()).map_or(0.0, |last| last.elapsed().as_secs_f64());
    if generated_each() == 0 && TITLE_FRAMES.load(Relaxed) == 0 {
        return;
    }
    let take = |v: &AtomicU64| v.swap(0, Relaxed) as f64;
    let per_second = |v: f64| if seconds > 0.0 { v / seconds } else { 0.0 };
    let [dlss, fsr, mvfg, ditto] = Generator::ALL.map(|g| g.index());
    for (name, index) in [("MVFG", mvfg), ("DittoSR", ditto)] {
        tracing::debug!(
            "  frame generation by {name}: per second {:.1} frames generated; per frame of the title {:.2} failed; \
             since the start {} contexts made",
            per_second(take(&GENERATED[index])),
            take(&FAILED[index]) / frames,
            FEATURES[index].load(Relaxed),
        );
    }
    let (presented, title) = (take(&PRESENTED), take(&TITLE_FRAMES));
    tracing::debug!(
        "  frame generation {}: per second {:.1} frames generated by DLSS and {:.1} by FSR, {:.1} presented by \
         it, {:.1} of the title's frames; per frame of the title {:.2} input copies, {:.2} presented as they are \
         for no submitted dispatch, {:.2} for no camera, {:.2} read back at once, {:.2} failed with DLSS and \
         {:.2} with FSR (generation, feature or list), {:.2} resets, {:.2} of its own pictures shown late (the \
         next frame was there), {:.2} generated pictures let go; {} inputs of lists never submitted; since the \
         start {} DLSS features and {} FSR contexts made, {} input copy pairs",
        match (running(), generated_each()) {
            (Some(generator), n) if n != 0 => format!("{} {}x", generator.name(), n + 1),
            _ => "off".to_owned(),
        },
        per_second(take(&GENERATED[dlss])),
        per_second(take(&GENERATED[fsr])),
        per_second(presented),
        per_second(title),
        take(&COPIED) / frames,
        take(&NO_INPUTS) / frames,
        take(&NO_CAMERA) / frames,
        take(&STEPPED_ASIDE) / frames,
        take(&FAILED[dlss]) / frames,
        take(&FAILED[fsr]) / frames,
        take(&RESETS) / frames,
        take(&LATE) / frames,
        take(&DROPPED) / frames,
        UNSUBMITTED.swap(0, Relaxed),
        FEATURES[dlss].load(Relaxed),
        FEATURES[fsr].load(Relaxed),
        COPIES_MADE.load(Relaxed),
    );
}


/// The frames asked to be generated to each of the title's (0 off, up to
/// five), for Streamline's frame generation (`crate::slfg`), which says
/// itself what the card gives.
pub(crate) fn asked_count() -> u32 {
    asked()
}

/// A frame's inputs for Streamline's frame generation: the copies of its
/// depth and motion vectors and what its constants are made of.
pub(crate) struct ForStreamline {
    pub depth: ID3D12Resource,
    pub vectors: ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    projection: StreamlineProjection,
    /// The title's camera of the frame and of the frame before it, when the
    /// viewport record is the camera of the dispatch (#3838).
    camera: Option<StreamlineCamera>,
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    reset: bool,
    depth_inverted: bool,
    vectors_jittered: bool,
    /// Held until a later present (the copies the tags name).
    pub keep: Box<dyn std::any::Any + Send>,
}

/// The title's camera of a frame given to Streamline, and of the frame given
/// before it (`None`: none was, or that one had no camera).
#[derive(Clone, Copy)]
struct StreamlineCamera {
    view: View,
    earlier: Option<View>,
}

/// The camera of the last frame given to Streamline: `None` when the present
/// before had no usable frame, `Some(None)` when its frame had no camera.
static SL_EARLIER: Mutex<Option<Option<View>>> = Mutex::new(None);

/// `LARP_SLFG_NO_CAMERA=1`: Streamline's frame generation is given identity
/// clip-to-clip transforms and a camera at the origin, as from #590 to
/// v1.3.0-rc.1, whatever the title's camera is.
fn streamline_without_camera() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = larp_core::switch::on("LARP_SLFG_NO_CAMERA");
        if on {
            tracing::info!("Streamline: the title's camera is not given to frame generation (LARP_SLFG_NO_CAMERA)");
        }
        on
    })
}

/// The camera to give Streamline for a frame whose view is `now`, after a
/// frame whose camera was `previous` (see [`SL_EARLIER`]); and whether the
/// history must start anew: the first frame, or a change between the title's
/// camera and none.
fn streamline_camera(previous: Option<Option<View>>, now: Option<View>) -> (Option<StreamlineCamera>, bool) {
    let anew = previous.map(|earlier| earlier.is_some()) != Some(now.is_some());
    (now.map(|view| StreamlineCamera { view, earlier: previous.flatten() }), anew)
}

/// The camera part of Streamline's constants: the projection and its
/// inverse, the two clip-to-clip transforms, the camera in the world, and
/// near, far, field of view and aspect.
struct StreamlineCameraConstants {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    clip_to_prev_clip: [[f32; 4]; 4],
    prev_clip_to_clip: [[f32; 4]; 4],
    /// Right, up, forward and position.
    axes: [[f32; 3]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

impl StreamlineCameraConstants {
    /// With the title's camera: its projection and place in the world, and
    /// the transforms between its clip space and the earlier frame's, as
    /// larp's own DLSS frame generation gives NGX (`evaluate`). The title's
    /// vectors include the camera's motion; DLSS-G still reprojects depth
    /// with these, and with identities here every moving camera made what
    /// stands still on screen (a driven car) flicker (#3838). Without a
    /// camera, or without an earlier one: the dispatch's projection and
    /// identities.
    fn of(camera: Option<&StreamlineCamera>, projection: &StreamlineProjection) -> Self {
        let fallback = Self {
            to_clip: projection.to_clip,
            from_clip: projection.from_clip,
            clip_to_prev_clip: IDENTITY,
            prev_clip_to_clip: IDENTITY,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
            near: projection.near,
            far: projection.far,
            fov: projection.fov,
            aspect: projection.aspect,
        };
        let Some(camera) = camera else { return fallback };
        let view = &camera.view;
        let earlier = camera.earlier.as_ref().unwrap_or(view);
        let with_camera = Self {
            to_clip: single(&view.to_clip),
            from_clip: single(&view.from_clip),
            clip_to_prev_clip: single(&view.clip_to_clip_of(earlier)),
            prev_clip_to_clip: single(&earlier.clip_to_clip_of(view)),
            axes: view.axes(),
            near: view.near,
            far: view.far,
            fov: view.fov,
            aspect: view.aspect,
        };
        let finite = [with_camera.to_clip, with_camera.from_clip, with_camera.clip_to_prev_clip, with_camera.prev_clip_to_clip]
            .iter()
            .flatten()
            .flatten()
            .chain(with_camera.axes.iter().flatten())
            .all(|v| v.is_finite());
        if finite { with_camera } else { fallback }
    }
}

struct StreamlineProjection {
    to_clip: [[f32; 4]; 4],
    from_clip: [[f32; 4]; 4],
    near: f32,
    far: f32,
    fov: f32,
    aspect: f32,
}

impl StreamlineProjection {
    fn new(planes: [f32; 2], fov: f32, render: [u32; 2], depth_inverted: bool) -> Option<Self> {
        const FAR_LIMIT: f32 = 1e30;
        // The title can list the two planes in reverse order. Keep the
        // far-plane constant finite when the projection extends to infinity.
        let near = planes[0].min(planes[1]);
        let far = planes[0].max(planes[1]);
        if planes.iter().any(|plane| plane.is_nan())
            || !(0.0 < near && near < far.min(FAR_LIMIT) && 0.01 < fov && fov < 3.1)
            || render.contains(&0)
        {
            return None;
        }
        // Left-handed perspective in Streamline's row-vector layout.
        // Keep intermediate calculations in f64 for close or large planes.
        let aspect = f64::from(render[0]) / f64::from(render[1]);
        let y = 1.0 / (f64::from(fov) * 0.5).tan();
        let x = y / aspect;
        let (n, f) = (f64::from(near), f64::from(far));
        let (a, b) = match (far >= FAR_LIMIT, depth_inverted) {
            (false, false) => (f / (f - n), -n * f / (f - n)),
            (false, true) => (-n / (f - n), n * f / (f - n)),
            (true, false) => (1.0, -n),
            (true, true) => (0.0, n),
        };
        let to_clip = single(&[[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, 1.0], [0.0, 0.0, b, 0.0]]);
        let from_clip = single(&[[1.0 / x, 0.0, 0.0, 0.0], [0.0, 1.0 / y, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0 / b], [0.0, 0.0, 1.0, -a / b]]);
        if !to_clip.iter().chain(&from_clip).flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self { to_clip, from_clip, near, far: far.min(FAR_LIMIT), fov, aspect: aspect as f32 })
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_maps_depth_and_inverts_clip_space() {
    let near = 0.2;
    for far in [900.0, f32::INFINITY, f32::MAX] {
        for inverted in [false, true] {
            let planes = if inverted { [far, near] } else { [near, far] };
            let projection = StreamlineProjection::new(planes, 1.0, [2560, 1080], inverted).unwrap();
            let m = projection.to_clip;
            let depth = |z: f32| m[2][2] + m[3][2] / z;
            let near_depth = if inverted { 1.0 } else { 0.0 };
            assert!((depth(near) - near_depth).abs() < 1e-6);
            assert!((depth(far) - (1.0 - near_depth)).abs() < 1e-6);
            assert!((m[1][1] / m[0][0] - 2560.0 / 1080.0).abs() < 1e-6);
            assert!(projection.far.is_finite());

            let to_double = |m: [[f32; 4]; 4]| m.map(|row| row.map(f64::from));
            let round_trip = mul(&to_double(m), &to_double(projection.from_clip));
            for (i, row) in round_trip.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    assert!((value - f64::from(i == j)).abs() < 1e-6);
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn streamline_projection_rejects_invalid_inputs() {
    for planes in [[f32::NAN, 20.0], [1.0, f32::NAN], [1.0, 1.0], [0.0, 20.0], [f32::INFINITY; 2]] {
        assert!(StreamlineProjection::new(planes, 1.0, [1280, 720], true).is_none());
    }
    assert!(StreamlineProjection::new([1.0, 20.0], f32::INFINITY, [1280, 720], true).is_none());
    assert!(StreamlineProjection::new([1.0, 20.0], 1.0, [0, 720], true).is_none());
}

/// The inputs of the frame last submitted, taken (each frame's once), for
/// Streamline's frame generation. Consume the frame even with generation off.
pub(crate) fn for_streamline(enabled: bool) -> Option<ForStreamline> {
    let frame = streamline_frame(enabled);
    if frame.is_none() {
        // No frame given: the next one has no earlier camera.
        *held(&SL_EARLIER) = None;
    }
    frame
}

fn streamline_frame(enabled: bool) -> Option<ForStreamline> {
    let inputs = held(&SUBMITTED).take()?;
    if !enabled {
        return None;
    }
    for (size, (width, height, _)) in [inputs.render, inputs.vectors_size].into_iter().zip(inputs.copies.made_for) {
        if size.contains(&0) || u64::from(size[0]) > width || size[1] > height {
            return None;
        }
    }
    if !inputs.jitter.iter().chain(&inputs.vectors_scale).all(|v| v.is_finite()) {
        return None;
    }
    let Some(projection) = StreamlineProjection::new(inputs.planes, inputs.fov, inputs.render, inputs.depth_inverted) else {
        NO_CAMERA.fetch_add(1, Relaxed);
        return None;
    };
    let view = if streamline_without_camera() { None } else { inputs.camera.as_ref().and_then(|camera| View::of(camera, &inputs)) };
    let (camera, anew) = streamline_camera(held(&SL_EARLIER).replace(view), view);
    TITLE_FRAMES.fetch_add(1, Relaxed);
    Some(ForStreamline {
        depth: inputs.copies.depth.clone(),
        vectors: inputs.copies.vectors.clone(),
        render: inputs.render,
        vectors_size: inputs.vectors_size,
        projection,
        camera,
        jitter: inputs.jitter,
        vectors_scale: inputs.vectors_scale,
        reset: inputs.reset || anew,
        depth_inverted: inputs.depth_inverted,
        vectors_jittered: inputs.vectors_jittered,
        keep: Box::new(inputs.copies.clone()),
    })
}

impl ForStreamline {
    /// Whether the frame's constants are of the title's camera (else of the
    /// dispatch's projection alone, with identity clip-to-clip transforms).
    pub(crate) fn has_camera(&self) -> bool {
        self.camera.is_some()
    }

    /// Streamline's common constants of the frame. The title's vectors
    /// include the camera's motion (`camera_motion_included`); the camera
    /// itself is the title's when there is one ([`StreamlineCameraConstants::of`]).
    pub(crate) fn constants(&self, reset_history: bool) -> crate::slfg::abi::Constants {
        use crate::slfg::abi;
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        let camera = StreamlineCameraConstants::of(self.camera.as_ref(), &self.projection);
        let [right, up, forward, at] = camera.axes;
        abi::Constants {
            base: abi::BaseStructure::new(abi::CONSTANTS, 2),
            camera_view_to_clip: camera.to_clip,
            clip_to_camera_view: camera.from_clip,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: camera.clip_to_prev_clip,
            prev_clip_to_clip: camera.prev_clip_to_clip,
            jitter_offset: self.jitter,
            mvec_scale: [0, 1].map(|i| scale(self.vectors_scale[i]) / self.vectors_size[i] as f32),
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: at,
            camera_up: up,
            camera_right: right,
            camera_fwd: forward,
            camera_near: camera.near,
            camera_far: camera.far,
            camera_fov: camera.fov,
            camera_aspect_ratio: camera.aspect,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: abi::boolean(self.depth_inverted),
            camera_motion_included: abi::TRUE,
            motion_vectors_3d: abi::FALSE,
            reset: abi::boolean(self.reset || reset_history),
            orthographic_projection: abi::FALSE,
            motion_vectors_dilated: abi::FALSE,
            motion_vectors_jittered: abi::boolean(self.vectors_jittered),
            min_relative_linear_depth_object_separation: 40.0,
        }
    }
}

#[cfg(test)]
mod streamline_camera_tests {
    use super::{Camera, IDENTITY, StreamlineCameraConstants, StreamlineProjection, View, streamline_camera};

    const NEAR: f32 = 0.2;
    const FAR: f32 = 900.0;
    const FOV_DEGREES: f32 = 60.0;

    /// A camera at `at`, turned by `yaw` radians about its up axis; the
    /// dispatch's depth inverted (its two planes swapped), as the title's.
    fn view(at: [f32; 3], yaw: f32) -> View {
        let (s, c) = yaw.sin_cos();
        let camera = Camera {
            matrix: [[c, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0], [at[0], at[1], at[2], 1.0]],
            near: NEAR,
            far: FAR,
            fov_degrees: FOV_DEGREES,
            aspect: 16.0 / 9.0,
        };
        View::of_dispatch(&camera, [FAR, NEAR], FOV_DEGREES.to_radians(), true).expect("a camera")
    }

    fn projection() -> StreamlineProjection {
        StreamlineProjection::new([FAR, NEAR], FOV_DEGREES.to_radians(), [1280, 720], true).unwrap()
    }

    /// A point of the world in a view's clip space, divided.
    fn seen(view: &View, point: [f64; 3]) -> [f64; 3] {
        let p = [point[0], point[1], point[2], 1.0];
        let through = |m: &[[f64; 4]; 4], v: [f64; 4]| [0, 1, 2, 3].map(|j| (0..4).map(|k| v[k] * m[k][j]).sum::<f64>());
        let clip = through(&view.to_clip, through(&view.from_world, p));
        [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]]
    }

    fn through(m: &[[f32; 4]; 4], v: [f64; 3]) -> [f64; 3] {
        let p = [v[0], v[1], v[2], 1.0];
        let out = [0, 1, 2, 3].map(|j| (0..4).map(|k| p[k] * f64::from(m[k][j])).sum::<f64>());
        [out[0] / out[3], out[1] / out[3], out[2] / out[3]]
    }

    #[test]
    fn a_moving_camera_gives_streamline_the_transform_between_its_two_frames() {
        // #3838: a point at rest in the world, seen by a camera that moved
        // and turned between two frames.
        let (earlier, now) = (view([10.0, 2.0, 5.0], 0.10), view([10.6, 2.0, 4.1], 0.14));
        let (camera, anew) = streamline_camera(Some(Some(earlier)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_ne!(constants.clip_to_prev_clip, IDENTITY);
        let point = [12.0, 3.0, -20.0];
        let (was, is) = (seen(&earlier, point), seen(&now, point));
        assert!(is[0].abs() < 1.0 && is[1].abs() < 1.0 && (0.0..1.0).contains(&is[2]), "the point is in view: {is:?}");
        assert!((was[0] - is[0]).abs() > 0.01, "the point moved on screen");
        for (got, want) in through(&constants.clip_to_prev_clip, is).into_iter().zip(was) {
            assert!((got - want).abs() < 1e-3, "clip to earlier clip: {got} for {want}");
        }
        for (got, want) in through(&constants.prev_clip_to_clip, was).into_iter().zip(is) {
            assert!((got - want).abs() < 1e-3, "earlier clip to clip: {got} for {want}");
        }
        // The camera in the world, looking down its negative third axis.
        let [right, up, forward, at] = constants.axes;
        assert_eq!(at, [10.6, 2.0, 4.1]);
        assert_eq!(up, [0.0, 1.0, 0.0]);
        assert!((right[0] - 0.14f32.cos()).abs() < 1e-6 && (forward[2] + 0.14f32.cos()).abs() < 1e-6);
        assert_eq!(constants.to_clip[2][3], -1.0);
        assert_eq!((constants.near, constants.far), (NEAR, FAR));
    }

    #[test]
    fn a_camera_at_rest_gives_streamline_identities() {
        let now = view([1.0, 2.0, 3.0], 0.5);
        let (camera, anew) = streamline_camera(Some(Some(now)), Some(now));
        assert!(!anew);
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        for (row, identity) in constants.clip_to_prev_clip.iter().zip(IDENTITY) {
            for (got, want) in row.iter().zip(identity) {
                assert!((got - want).abs() < 1e-4, "{:?}", constants.clip_to_prev_clip);
            }
        }
    }

    #[test]
    fn streamline_history_starts_anew_when_the_camera_comes_or_goes() {
        let now = view([0.0, 0.0, 0.0], 0.0);
        // The first frame after none: no earlier camera, identities, anew.
        let (camera, anew) = streamline_camera(None, Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let constants = StreamlineCameraConstants::of(camera.as_ref(), &projection());
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        // The camera comes, and goes.
        let (camera, anew) = streamline_camera(Some(None), Some(now));
        assert!(anew && camera.is_some_and(|c| c.earlier.is_none()));
        let (camera, anew) = streamline_camera(Some(Some(now)), None);
        assert!(anew && camera.is_none());
        // No camera on either frame: as before, nothing anew.
        let (camera, anew) = streamline_camera(Some(None), None);
        assert!(!anew && camera.is_none());
    }

    #[test]
    fn streamline_without_a_camera_gets_the_dispatch_projection_and_identities() {
        let projection = projection();
        let constants = StreamlineCameraConstants::of(None, &projection);
        assert_eq!(constants.clip_to_prev_clip, IDENTITY);
        assert_eq!(constants.prev_clip_to_clip, IDENTITY);
        assert_eq!(constants.to_clip, projection.to_clip);
        assert_eq!(constants.from_clip, projection.from_clip);
        assert_eq!(constants.axes, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::{Duration, clamp_step};

    #[test]
    fn clamp_step_bounds_low_fps_and_spikes() {
        assert_eq!(clamp_step(Duration::from_millis(1)), Duration::from_millis(4));
        assert_eq!(clamp_step(Duration::from_micros(33_333)), Duration::from_micros(33_333));
        assert_eq!(clamp_step(Duration::from_micros(66_667)), Duration::from_micros(66_667));
        assert_eq!(clamp_step(Duration::from_millis(120)), Duration::from_millis(120));
        assert_eq!(clamp_step(Duration::from_millis(250)), Duration::from_millis(160));
    }
}

#[cfg(test)]
mod card_time_tests {
    use super::{CARD_KEPT, CARD_SHOWN, Generator, ran_in_order};

    /// The card's time is summed by a mark's name: two kinds of work under
    /// one name are one row, and a name changed changes the rows a report
    /// is read by.
    #[test]
    fn each_generator_and_each_list_of_ours_has_a_card_name_of_its_own() {
        let mut names: Vec<&str> = Generator::ALL.iter().map(|g| g.card_name()).collect();
        names.extend([CARD_KEPT, CARD_SHOWN]);
        let wanted = [
            "layer: DLSS frame generation",
            "layer: FSR frame generation",
            "layer: MVFG frame generation",
            "layer: DittoSR frame generation",
            "layer: frame generation's copies of the title's picture",
            "layer: frame generation's pictures into the window",
        ];
        assert_eq!(names, wanted);
    }

    /// The profiler's row takes zones in the order the card ran them.
    #[test]
    fn lists_that_have_run_land_in_the_order_they_ran() {
        // By place: run fifth, never run, run third, still to run, run fourth.
        let sent = [5, 0, 3, 7, 4];
        assert_eq!(ran_in_order(sent.into_iter(), 6), [2, 4, 0]);
        assert_eq!(ran_in_order(sent.into_iter(), 7), [2, 4, 0, 3]);
        assert_eq!(ran_in_order(sent.into_iter(), 2), [0usize; 0]);
    }
}
