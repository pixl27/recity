//! Reflex (NVIDIA's low latency mode): the driver holds the title's update
//! thread at the start of a game tick until the card can take the frame that
//! tick makes, so the frame's input is read as late as it can be and no
//! frame waits in the queue behind another.
//!
//! The driver needs two things from an application: a call in which it may
//! sleep, just before a frame's simulation reads its input, and markers that
//! say where a frame's simulation, its submission and its present begin and
//! end, each with the frame's number. The title has neither (a console has
//! no such driver), so the layer gives both from what it knows of the
//! title's frame:
//!
//! - The sleep and the simulation's markers stand around the title's
//!   in-game tick (`larp_game::hooks::Hooks::ingame_tick`), on its update
//!   thread: the tick runs the job graph that reads the pads, updates the
//!   game, then waits for the render thread and builds the frame's draws.
//! - The submission begins where the title's submit thread begins a frame
//!   (the origin event, [`crate::frame`]) and ends at its present; the
//!   present's markers stand around the layer's present of it. With frame
//!   generation that is where the frame is handed over: the driver puts the
//!   number on the swap chain's next present, whichever picture that shows.
//!
//! A frame's number is given at its tick and has to stand on its present,
//! which another thread makes a tick or two later. It goes there with the
//! frame, by the three places where the title hands a frame on:
//!
//! - The update thread flips the frame heaps once in the tick, when the
//!   render thread has finished the frame before and before it is let into
//!   this one ([`frame_built`]): the tick's number waits there for the
//!   render thread. A number still waiting from an earlier flip is of a
//!   frame the render thread never began.
//! - The render thread begins a frame by posting its token item to the
//!   submit thread ([`frame_posted`], `Hooks::post_frame_token`): the
//!   number joins a queue in the items' order, or with no number waiting
//!   (a frame no tick built: the loading screen) a new one does.
//! - The submit thread runs that item as the origin event and takes the
//!   queue's oldest number; the present that follows carries it.
//!
//! A tick that builds no frame (a change of the game's state) marks a
//! simulation whose number no present takes.
//!
//! The calls are NVAPI's (`nvapi64.dll`): the driver's own on Windows, and
//! under Proton dxvk-nvapi's, which hands them to vkd3d-proton's low latency
//! device (`VK_NV_low_latency2`). dxvk-nvapi numbers the frames anew in the
//! order it first sees each; vkd3d-proton takes the number 0 as none,
//! expects the presents' numbers to rise, and gives each submission the
//! lowest number of a simulation start above the last present's end. Numbers
//! from one counter, first marked at their ticks and presented in the ticks'
//! order, meet all of it; where frames of ticks and frames of none mix (into
//! and out of the loading screen) a present can come out of order, and
//! vkd3d-proton then leaves it without a number.
//!
//! The mode is asked for ([`set`]: off, on, or on with boost, which also
//! holds the card at its highest clock whatever the load) by the layer's
//! settings, at the start and from its menu while the title runs. What is
//! asked for is given to the driver by the title's thread that next comes
//! to a tick, an origin event or a present, so NVAPI is first called where
//! the host device is sure to be there, and is not loaded at all while the
//! mode stays off.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::core::Interface;

/// NVAPI's functions, by their numbers for `nvapi_QueryInterface`.
const INITIALIZE: u32 = 0x0150_E828;
const SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const SLEEP: u32 = 0x852C_D1D2;
const SET_LATENCY_MARKER: u32 = 0xD998_4C05;

/// `NV_SET_SLEEP_MODE_PARAMS_V1`.
#[repr(C)]
struct SleepMode {
    version: u32,
    low_latency: u8,
    boost: u8,
    /// The shortest frame the driver's sleep allows, 0 for no limit.
    minimum_interval_us: u32,
    use_markers: u8,
    use_min_queue_time: u8,
    reserved: [u8; 30],
}

/// `NV_LATENCY_MARKER_PARAMS_V1`.
#[repr(C)]
struct Marker {
    version: u32,
    frame: u64,
    kind: u32,
    reserved0: u64,
    reserved: [u8; 56],
}

const _: () = assert!(size_of::<SleepMode>() == 44 && size_of::<Marker>() == 88);

/// A structure's version word: its size, and version 1 above it.
const fn version<T>() -> u32 {
    size_of::<T>() as u32 | 1 << 16
}

/// `NV_LATENCY_MARKER_TYPE`.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Kind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

struct Api {
    /// Through Streamline (`crate::slfg`, whose frame generation needs its
    /// Reflex): the NVAPI fields are not used.
    streamline: bool,
    /// The host device (it lives as long as the process), as NVAPI takes it.
    device: usize,
    set_sleep_mode: unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32,
    sleep: unsafe extern "C" fn(*mut c_void) -> i32,
    marker: unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32,
}

/// What the driver's low latency mode is asked to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    /// On, and the card held at its highest clock.
    Boost = 2,
}

/// NVAPI's calls, or why there are none; looked for when the mode is first
/// asked to be on.
static API: OnceLock<Result<Api, String>> = OnceLock::new();
/// The mode asked for, the one last given to the driver (`NONE` before the
/// first), and whether the driver has the mode on.
static WANTED: AtomicU8 = AtomicU8::new(Mode::On as u8);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const NONE: u8 = u8::MAX;

/// Asks for `mode`, from any thread at any time.
pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

/// For the settings menu: how the mode stands now.
pub fn status() -> String {
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted {
        return larp_core::i18n::text("status.reflex_next_frame").to_owned();
    }
    match API.get() {
        Some(Err(why)) if wanted != Mode::Off as u8 => larp_core::i18n::format("status.not_there", &[why]),
        _ if wanted != Mode::Off as u8 && !ACTIVE.load(Relaxed) => {
            larp_core::i18n::text("status.reflex_refused").to_owned()
        }
        _ => String::new(),
    }
}

/// The calls while the mode is on. A change of what is asked for is given
/// to the driver first.
/// The mode asked for; at least on while Streamline generates frames,
/// which needs Reflex.
fn wanted_now() -> u8 {
    let wanted = WANTED.load(Relaxed);
    if wanted == Mode::Off as u8 && crate::slfg::live() && crate::dlssfg::asked_count() != 0 { Mode::On as u8 } else { wanted }
}

fn api() -> Option<&'static Api> {
    let wanted = wanted_now();
    if GIVEN.load(Relaxed) != wanted {
        give(wanted);
    }
    if ACTIVE.load(Relaxed) { API.get()?.as_ref().ok() } else { None }
}

/// Gives the mode asked for to the driver: one thread at a time.
#[cold]
fn give(wanted: u8) {
    static GIVING: Mutex<()> = Mutex::new(());
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if GIVEN.load(Relaxed) == wanted {
        return;
    }
    let on = wanted != Mode::Off as u8;
    // Off with NVAPI never loaded: nothing to tell the driver.
    let api = if on { Some(API.get_or_init(load)) } else { API.get() };
    let active = match api {
        None => false,
        Some(Err(why)) => {
            if on {
                tracing::info!("Reflex: not available: {why}");
            }
            false
        }
        Some(Ok(api)) => {
            let boost = wanted == Mode::Boost as u8;
            let mut mode = SleepMode {
                version: version::<SleepMode>(),
                low_latency: u8::from(on),
                boost: u8::from(boost),
                minimum_interval_us: 0,
                use_markers: 1,
                use_min_queue_time: 0,
                reserved: [0; 30],
            };
            // SAFETY: the host device and a structure of the version it
            // names. The mode is the device's: a swap chain made later
            // takes it.
            let status = if api.streamline {
                crate::slfg::reflex_set(u32::from(on) + u32::from(boost))
            } else {
                unsafe { (api.set_sleep_mode)(api.device as *mut c_void, &mut mode) }
            };
            if status != 0 {
                tracing::warn!(status, "Reflex: NvAPI_D3D_SetSleepMode refused the low latency mode (status -3: the driver has none)");
                false
            } else if on {
                tracing::info!(
                    boost,
                    "Reflex: low latency mode on; the update thread sleeps before each game tick for as long as the driver says"
                );
                true
            } else {
                tracing::info!("Reflex: low latency mode off");
                false
            }
        }
    };
    if active && !ACTIVE.load(Relaxed) {
        ACTIVATION.fetch_add(1, Relaxed);
    }
    ACTIVE.store(active, Relaxed);
    GIVEN.store(wanted, Relaxed);
}

fn load() -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let host = crate::host::host().ok_or("no host device")?;
    if crate::slfg::reflex_ready() {
        unsafe extern "C" fn unused_mode(_: *mut c_void, _: *mut SleepMode) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_sleep(_: *mut c_void) -> i32 {
            -1
        }
        unsafe extern "C" fn unused_marker(_: *mut c_void, _: *mut Marker) -> i32 {
            -1
        }
        tracing::info!("Reflex: through Streamline (its frame generation needs Streamline's Reflex and PCL markers)");
        return Ok(Api { streamline: true, device: 0, set_sleep_mode: unused_mode, sleep: unused_sleep, marker: unused_marker });
    }
    let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
    // SAFETY: a terminated name.
    let module = unsafe { LoadLibraryW(name.as_ptr()) };
    if module.is_null() {
        return Err("no nvapi64.dll: the card's driver is not NVIDIA's".into());
    }
    // SAFETY: a loaded module and a terminated name.
    let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
        .ok_or("nvapi64.dll has no nvapi_QueryInterface")?;
    // SAFETY: NVAPI's one export, which takes a function's number and
    // returns the function or null.
    let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
    let find = |id: u32, name: &str| {
        // SAFETY: as above.
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let (initialize, set_sleep_mode, sleep, marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(find(INITIALIZE, "NvAPI_Initialize")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32>(find(
                SET_SLEEP_MODE,
                "NvAPI_D3D_SetSleepMode",
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i32>(find(SLEEP, "NvAPI_D3D_Sleep")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32>(find(
                SET_LATENCY_MARKER,
                "NvAPI_D3D_SetLatencyMarker",
            )?),
        )
    };
    // SAFETY: NVAPI's initialisation, which takes nothing.
    let status = unsafe { initialize() };
    if status != 0 {
        return Err(format!("NvAPI_Initialize: status {status}"));
    }
    Ok(Api { streamline: false, device: host.device.as_raw() as usize, set_sleep_mode, sleep, marker })
}

/// The counter the frames' numbers come from (the first is 1).
static LAST: AtomicU64 = AtomicU64::new(0);

fn number() -> u64 {
    LAST.fetch_add(1, Relaxed) + 1
}

/// The frame of the tick being run (only the update thread ticks), and the
/// last one whose heaps flipped.
static TICK: AtomicU64 = AtomicU64::new(0);
static FLIPPED: AtomicU64 = AtomicU64::new(0);

/// The frame the update thread has built and the render thread has not
/// begun, 0 for none.
static BUILT: AtomicU64 = AtomicU64::new(0);

/// A frame's number, and whether a tick gave it.
type Frame = (u64, bool);

/// Frames whose token item the render thread has posted and the submit
/// thread has not run, oldest first, and the frame the submit thread is in.
#[derive(Default)]
struct Submitting {
    posted: VecDeque<Frame>,
    current: Option<Frame>,
    /// The activation of the mode ([`ACTIVATION`]) these frames are of.
    activation: u64,
    /// With `LARP_REFLEX_PACE_MARKERS=1`: the thread that began `current`,
    /// and whether its submission has been marked ended before a pacing
    /// wait ([`Submitting::end_before_pace`]).
    thread: Option<std::thread::ThreadId>,
    ended: bool,
}

impl Submitting {
    /// Frames of an earlier activation of the mode (it was off between)
    /// are dropped: their numbers are older than those given since, and
    /// their submission began with no marker. A change of boost alone is
    /// the same activation (vodka v0.8.0 b9378de9f, after recompdev/tequila:
    /// markers paired within one activation).
    fn renew(&mut self, activation: u64) {
        if self.activation != activation {
            self.posted.clear();
            self.current = None;
            self.ended = false;
            self.activation = activation;
        }
    }

    /// The submit thread begins a frame: the oldest posted one, or one of
    /// its own (`number`).
    fn submit_begun(&mut self, number: impl FnOnce() -> u64) -> Frame {
        let frame = self.posted.pop_front().unwrap_or_else(|| (number(), false));
        self.current = Some(frame);
        self.ended = false;
        frame
    }

    /// `thread` is about to block in a pacing wait (the title's wait for a
    /// flip, `crate::frame`): the frame whose submission ends there, if the
    /// thread is the one that began it and it has not ended yet.
    fn end_before_pace(&mut self, thread: std::thread::ThreadId) -> Option<u64> {
        let frame = self.current.filter(|_| self.thread == Some(thread) && !self.ended)?;
        self.ended = true;
        Some(frame.0)
    }

    /// The title presents: the frame, and whether its submission began
    /// (and so ends here). A present with none (a record shown again with
    /// no origin event, or one whose origin event was before the mode came
    /// on) takes a number of its own and marks only its present: a
    /// submission's end with no start was given before.
    fn present_begun(&mut self, number: impl FnOnce() -> u64) -> (Frame, bool) {
        let ended = std::mem::take(&mut self.ended);
        match self.current.take() {
            Some(frame) => (frame, !ended),
            None => ((number(), false), false),
        }
    }
}

/// Counts the times the driver's mode went from inactive to active: the
/// frames on their way from an earlier activation are not of this one.
static ACTIVATION: AtomicU64 = AtomicU64::new(0);

/// The render thread ends a frame only when the submit thread has made the
/// present before last (one present is in flight), so more posted frames
/// than this are of items that did not come to the origin event.
const POSTED: usize = 4;

fn submitting() -> std::sync::MutexGuard<'static, Submitting> {
    static SUBMITTING: OnceLock<Mutex<Submitting>> = OnceLock::new();
    let mut s = SUBMITTING.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner);
    s.renew(ACTIVATION.load(Relaxed));
    s
}

/// Since the last line: sleeps, their microseconds and the longest; presents
/// that carried a tick's number and those that carried their own; built
/// frames the render thread did not begin and posted ones the submit thread
/// did not; calls NVAPI refused.
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static OF_A_TICK: AtomicU64 = AtomicU64::new(0);
static OF_THEIR_OWN: AtomicU64 = AtomicU64::new(0);
static NOT_BEGUN: AtomicU64 = AtomicU64::new(0);
static NOT_RUN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

fn mark(api: &Api, frame: u64, kind: Kind) {
    if api.streamline {
        if crate::slfg::pcl_marker(frame, kind as u32) != 0 {
            REFUSED.fetch_add(1, Relaxed);
        }
        return;
    }
    let mut marker = Marker { version: version::<Marker>(), frame, kind: kind as u32, reserved0: 0, reserved: [0; 56] };
    // SAFETY: the host device and a structure of the version it names.
    if unsafe { (api.marker)(api.device as *mut c_void, &mut marker) } != 0 {
        REFUSED.fetch_add(1, Relaxed);
    }
}

fn parse_sleep_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether [`tick_begin`] invokes the driver's pre-tick sleep (`LARP_REFLEX_SLEEP`,
/// default `1`). Setting `LARP_REFLEX_SLEEP=0` keeps Reflex initialized and all
/// Streamline PCL frame markers active (required by DLSS Frame Generation) while
/// allowing one queued frame ahead so copy-queue work can overlap with graphics
/// work instead of waiting behind the pre-tick sleep.
fn sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_sleep_enabled(std::env::var("LARP_REFLEX_SLEEP").ok().as_deref());
        if !on {
            tracing::info!(
                "Reflex: pre-tick CPU sleep disabled (LARP_REFLEX_SLEEP=0); Streamline Reflex & PCL markers remain active for frame generation"
            );
        }
        on
    })
}

/// The title's update thread is about to run a game tick: the driver's
/// sleep, then the simulation of a new frame begins.
pub fn tick_begin() {
    let Some(api) = api() else { return };
    let entered = Instant::now();
    let frame = number();
    if sleep_enabled() {
        let _zone = larp_tracy::zone!("Reflex: the driver's sleep before the game tick");
        let before = Instant::now();
        let refused = if api.streamline {
            crate::slfg::reflex_sleep(frame) != 0
        } else {
            // SAFETY: the host device.
            unsafe { (api.sleep)(api.device as *mut c_void) != 0 }
        };
        if refused {
            REFUSED.fetch_add(1, Relaxed);
        }
        slept(before.elapsed().as_micros() as u64);
    }
    let slept = Instant::now();
    delay_tick();
    let delayed = Instant::now();
    crate::cardpace::sleep();
    TICK.store(frame, Relaxed);
    ticked(frame, entered);
    crate::fgtimes::tick([entered, slept, delayed, Instant::now()]);
    stamp(frame, Leg::Tick);
    if tick_waits_wanted() {
        TICK_WAITS.with_borrow_mut(Vec::clear);
        TICK_SPUN.set((0, 0));
        IN_TICK.set(true);
        if latency_times() {
            TICK_CARD_US.store(0, Relaxed);
            TICK_OPEN_US.store(since_epoch(Instant::now()), Relaxed);
        }
    }
    mark(api, frame, Kind::SimulationStart);
}

/// The sleep before each game tick ([`tick_delay`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Delay {
    /// This long.
    Fixed(Duration),
    /// What the ticks before waited for the render thread, less a margin
    /// ([`steer`]).
    Auto,
}

/// `LARP_TICK_DELAY=<ms>|auto[,<seconds>]`: a sleep of the update thread
/// before each game tick, after the driver's: fixed (at most 100 ms), to
/// measure how long the tick waits for the render thread, or `auto`, as
/// long as the ticks before it waited for the render thread ([`steer`]), so
/// the pads are read that much later and nothing is lost. With `<seconds>`,
/// only in every other period of that many seconds, and the latency legs
/// ([`latency_times`]) counted apart for the periods with and without it.
/// Off by default.
fn tick_delay() -> Option<(Delay, u64)> {
    static DELAY: OnceLock<Option<(Delay, u64)>> = OnceLock::new();
    *DELAY.get_or_init(|| {
        let value = std::env::var("LARP_TICK_DELAY").ok()?;
        let parsed = parse_tick_delay(&value);
        if let Some((delay, period)) = parsed {
            tracing::info!(
                ?delay,
                period_s = period,
                "Reflex: a sleep before each game tick (LARP_TICK_DELAY), in every other period when one is given"
            );
        }
        parsed
    })
}

fn parse_tick_delay(value: &str) -> Option<(Delay, u64)> {
    let mut parts = value.split(',');
    let first = parts.next()?.trim();
    let period: u64 = parts.next().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    let delay = if first.eq_ignore_ascii_case("auto") {
        Delay::Auto
    } else {
        let ms: f64 = first.parse().ok()?;
        if !(ms > 0.0 && ms <= 100.0) {
            return None;
        }
        Delay::Fixed(Duration::from_secs_f64(ms / 1e3))
    };
    Some((delay, period))
}

/// `LARP_TICK_WAITS=1`, or [`tick_delay`] set: the title's waits on its
/// update thread inside a tick are timed by the place in the title that made
/// them ([`title_waited`], from the layer's `WaitForSingleObject(Ex)`), and
/// logged with the latency legs. The layer puts its wait functions in only
/// then.
pub fn tick_waits_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        tick_delay().is_some() || std::env::var("LARP_TICK_WAITS").is_ok_and(|v| v.trim() == "1")
    })
}

thread_local! {
    /// This thread is the update thread inside a tick.
    static IN_TICK: Cell<bool> = const { Cell::new(false) };
    /// The title's waits of this tick so far: place, begin, end.
    static TICK_WAITS: RefCell<Vec<(usize, Instant, Instant)>> = const { RefCell::new(Vec::new()) };
    /// This thread is the title's submit thread between a frame's origin
    /// event ([`submit_begin`]) and its present ([`present_begin`]), since.
    static SUBMIT_AT: Cell<Option<Instant>> = const { Cell::new(None) };
    /// The title's waits of this submission so far: place, begin, end.
    static SUBMIT_WAITS: RefCell<Vec<(usize, Instant, Instant)>> = const { RefCell::new(Vec::new()) };
    /// The title's own fence waits that blocked in this tick ([`card_spun`]):
    /// how many and their microseconds.
    static TICK_SPUN: Cell<(u32, u64)> = const { Cell::new((0, 0)) };
}

/// A place flag of [`title_waited`]: the wait was on an event the title had
/// given a fence's `SetEventOnCompletion` for a value not reached then
/// (`crate::fence::card_event`), so a wait for the card. Set only under
/// [`latency_times`].
pub const CARD_EVENT: usize = 1 << 48;

/// The place of [`card_spun`]'s waits in the submissions' waits.
const FENCE_SPIN: usize = 1 << 49;

/// A wait's place as logged: the title's address, `card@` before it for a
/// wait on a fence's event, `fence-spin` for the title's own fence wait.
fn place_name(place: usize) -> String {
    if place == FENCE_SPIN {
        "fence-spin".to_owned()
    } else if place & CARD_EVENT != 0 {
        format!("card@{:#x}", place & !CARD_EVENT)
    } else {
        format!("{place:#x}")
    }
}

/// Whether the fences note the events they are given for the card
/// ([`card_event`]): with the latency legs and the title's waits timed.
pub(crate) fn card_events_noted() -> bool {
    latency_times() && tick_waits_wanted()
}

/// Whether a wait on `handle` is to be marked [`CARD_EVENT`]: only when
/// [`card_events_noted`] (no look-up otherwise).
pub fn card_event(handle: usize) -> bool {
    card_events_noted() && crate::fence::card_event(handle)
}

/// The title's own fence wait (the layer's detour of it, `hooks::fence_wait`)
/// blocked from `begin` to `end` for the card, on the calling thread: counted
/// in the submission's waits ([`FENCE_SPIN`]), and in the tick's apart from
/// its waits, which `auto` steers on.
pub fn card_spun(begin: Instant, end: Instant) {
    if SUBMIT_AT.get().is_some() {
        SUBMIT_WAITS.with_borrow_mut(|waits| {
            if waits.len() < 256 {
                waits.push((FENCE_SPIN, begin, end));
            }
        });
    }
    if !latency_times() {
        return;
    }
    if IN_TICK.get() {
        let (n, us) = TICK_SPUN.get();
        TICK_SPUN.set((n + 1, us + end.saturating_duration_since(begin).as_micros() as u64));
    }
    // Any thread's: all of it, and its part inside the open tick and
    // submission (thread-microseconds: two threads waiting at once count twice).
    let (b, e) = (since_epoch(begin), since_epoch(end));
    SPUN_US.fetch_add(e.saturating_sub(b), Relaxed);
    for (open, inside) in [(&TICK_OPEN_US, &TICK_CARD_US), (&SUBMIT_OPEN_US, &SUBMIT_CARD_US)] {
        let o = open.load(Relaxed);
        if o != 0 && e > o {
            inside.fetch_add(e - b.max(o), Relaxed);
        }
    }
}

/// Under [`latency_times`]: the title's own fence waits ([`card_spun`]) of
/// every thread since the last line, and those inside the tick (sleeps
/// before it left out) and the submission (origin event to present) that is
/// open, in microseconds; when each opened ([`since_epoch`], 0: none open).
static SPUN_US: AtomicU64 = AtomicU64::new(0);
static TICK_OPEN_US: AtomicU64 = AtomicU64::new(0);
static TICK_CARD_US: AtomicU64 = AtomicU64::new(0);
static SUBMIT_OPEN_US: AtomicU64 = AtomicU64::new(0);
static SUBMIT_CARD_US: AtomicU64 = AtomicU64::new(0);

/// Microseconds from the first call to `at`, plus 1 (0 means none).
fn since_epoch(at: Instant) -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    at.saturating_duration_since(*EPOCH.get_or_init(Instant::now)).as_micros() as u64 + 1
}

/// A wait of the title's (`place`: its return address in the title)
/// from `begin` to `end`, on the calling thread; counted when that is the
/// update thread inside a tick ([`tick_waits_wanted`]), or the submit thread
/// between a frame's origin event and its present (under [`latency_times`]).
pub fn title_waited(place: usize, begin: Instant, end: Instant) {
    if IN_TICK.get() {
        TICK_WAITS.with_borrow_mut(|waits| {
            if waits.len() < 256 {
                waits.push((place, begin, end));
            }
        });
    }
    if SUBMIT_AT.get().is_some() {
        SUBMIT_WAITS.with_borrow_mut(|waits| {
            if waits.len() < 256 {
                waits.push((place, begin, end));
            }
        });
    }
}

/// The submissions' spans (origin event to present) and the title's waits in
/// them since the last line: per frame the span and the time waited, and by
/// place the waits and their microseconds.
#[derive(Default)]
struct SubmitWaits {
    span_us: Vec<u32>,
    waited_us: Vec<u32>,
    by_place: HashMap<usize, Vec<u32>>,
    /// Per frame, other threads' fence waits inside the span ([`SUBMIT_CARD_US`]).
    card_us: Vec<u32>,
}

fn submit_waits() -> std::sync::MutexGuard<'static, SubmitWaits> {
    static WAITS: OnceLock<Mutex<SubmitWaits>> = OnceLock::new();
    WAITS.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// At the origin event, on the title's submit thread: its waits are timed
/// from now until its present.
fn submit_waits_begin() {
    if latency_times() && tick_waits_wanted() {
        SUBMIT_WAITS.with_borrow_mut(Vec::clear);
        let now = Instant::now();
        SUBMIT_AT.set(Some(now));
        SUBMIT_CARD_US.store(0, Relaxed);
        SUBMIT_OPEN_US.store(since_epoch(now), Relaxed);
    }
}

/// At the present, on the title's submit thread: the submission's span and
/// waits counted.
fn submit_waits_end() {
    let Some(at) = SUBMIT_AT.take() else { return };
    let span = at.elapsed().as_micros() as u32;
    SUBMIT_OPEN_US.store(0, Relaxed);
    let card = SUBMIT_CARD_US.swap(0, Relaxed) as u32;
    let waits = SUBMIT_WAITS.with_borrow_mut(std::mem::take);
    let mut s = submit_waits();
    if s.span_us.len() >= 4096 {
        return;
    }
    s.span_us.push(span);
    s.card_us.push(card);
    s.waited_us.push(waits.iter().map(|(_, b, e)| e.saturating_duration_since(*b).as_micros() as u32).sum());
    for (place, begin, end) in &waits {
        s.by_place.entry(*place).or_default().push(end.saturating_duration_since(*begin).as_micros() as u32);
    }
}

/// The submissions' waits since the last line, for [`latency_line`].
fn submit_waits_line(q: &dyn Fn(&Vec<u32>, f64) -> f64) {
    let s = std::mem::take(&mut *submit_waits());
    if s.span_us.is_empty() {
        return;
    }
    let frames = s.span_us.len();
    let mut most: Vec<_> = s.by_place.iter().map(|(place, durs)| (place, durs, durs.iter().map(|&d| u64::from(d)).sum::<u64>())).collect();
    most.sort_by_key(|(_, _, total)| std::cmp::Reverse(*total));
    let most: Vec<String> = most
        .iter()
        .take(5)
        .map(|(place, durs, total)| {
            format!(
                "{} x{} {:.1} ms/frame p50 {:.2}",
                place_name(**place),
                durs.len(),
                *total as f64 / 1e3 / frames as f64,
                q(durs, 0.5)
            )
        })
        .collect();
    tracing::info!(
        frames,
        span = format_args!("{:.1}/{:.1}", q(&s.span_us, 0.5), q(&s.span_us, 0.9)),
        waited = format_args!("{:.1}/{:.1}", q(&s.waited_us, 0.5), q(&s.waited_us, 0.9)),
        others_card = format_args!("{:.1}/{:.1}", q(&s.card_us, 0.5), q(&s.card_us, 0.9)),
        all_card_ms_per_frame = format_args!("{:.1}", SPUN_US.swap(0, Relaxed) as f64 / 1e3 / frames as f64),
        card_events = crate::fence::card_events_count(),
        most = %most.join("; "),
        "  submit waits (LARP_LATENCY_TIMES): the title's submit thread from a frame's origin event to its present, p50/p90 ms, and its waits by place in the title; \
         the title's fence waits of any thread inside that span (thread-ms) and in all"
    );
}

/// The wait for the render thread: the tick's last wait, if it ended this
/// close to the flip.
const LAST_WAIT_GAP: Duration = Duration::from_millis(1);

/// `auto`: the sleep before the next tick, in microseconds ([`steer`]), the
/// wait for the render thread it aims to leave, and its steps: up after a
/// tick that waited longer than that, down after one that did not (so about
/// one tick in nine waits less than the margin), and its most.
static AUTO_US: AtomicU32 = AtomicU32::new(0);
const AUTO_MARGIN_US: u32 = 1_500;
const AUTO_UP_US: u32 = 200;
const AUTO_DOWN_US: u32 = 1_600;
const AUTO_MOST_US: u32 = 40_000;

/// `auto`: the next sleep, from the one before and what the tick waited for
/// the render thread (none: it did not wait, it was late).
fn steer(sleep_us: u32, waited_us: Option<u32>) -> u32 {
    match waited_us {
        Some(w) if w > AUTO_MARGIN_US => (sleep_us + AUTO_UP_US).min(AUTO_MOST_US),
        _ => sleep_us.saturating_sub(AUTO_DOWN_US),
    }
}

/// The tick's waits, per state ([`DELAYED`]) since the last line: ticks
/// counted, waits per tick, by place how many waits and their
/// microseconds, and by place of the last wait before the flip its
/// microseconds and its distance to the flip.
#[derive(Default)]
struct TickWaits {
    ticks: u32,
    waits: Vec<u32>,
    sum_us: Vec<u32>,
    all: HashMap<usize, Vec<u32>>,
    last: HashMap<usize, (Vec<u32>, Vec<u32>)>,
    none_before_flip: u32,
    /// Per tick, the microseconds of the title's own fence waits ([`card_spun`]).
    spun_us: Vec<u32>,
    /// Per tick, any thread's fence waits inside it ([`TICK_CARD_US`]).
    card_us: Vec<u32>,
}

fn tick_waits() -> std::sync::MutexGuard<'static, [TickWaits; 2]> {
    static WAITS: OnceLock<Mutex<[TickWaits; 2]>> = OnceLock::new();
    WAITS.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// At the tick's flip, on the update thread: with `auto` the next sleep
/// steered by its wait for the render thread, and under
/// [`latency_times`] its waits counted.
fn waits_at_flip() {
    if !tick_waits_wanted() {
        return;
    }
    let now = Instant::now();
    let waits = TICK_WAITS.with_borrow_mut(std::mem::take);
    let last = waits.last().filter(|(_, _, end)| now.saturating_duration_since(*end) <= LAST_WAIT_GAP);
    let waited_us = last.map(|(_, begin, end)| end.saturating_duration_since(*begin).as_micros() as u32);
    let delayed = DELAYED.load(Relaxed);
    if let Some((Delay::Auto, _)) = tick_delay()
        && delayed
    {
        AUTO_US.store(steer(AUTO_US.load(Relaxed), waited_us), Relaxed);
    }
    // Kept only where [`latency_line`] logs and empties them.
    if !latency_times() {
        return;
    }
    TICK_OPEN_US.store(0, Relaxed);
    let card = TICK_CARD_US.swap(0, Relaxed) as u32;
    let mut stats = tick_waits();
    let s = &mut stats[usize::from(delayed)];
    s.ticks += 1;
    s.spun_us.push(TICK_SPUN.take().1 as u32);
    s.card_us.push(card);
    s.waits.push(waits.len() as u32);
    s.sum_us.push(waits.iter().map(|(_, b, e)| e.saturating_duration_since(*b).as_micros() as u32).sum());
    for (place, begin, end) in &waits {
        s.all.entry(*place).or_default().push(end.saturating_duration_since(*begin).as_micros() as u32);
    }
    match waits.last() {
        Some((place, begin, end)) => {
            let entry = s.last.entry(*place).or_default();
            entry.0.push(end.saturating_duration_since(*begin).as_micros() as u32);
            entry.1.push(now.saturating_duration_since(*end).as_micros() as u32);
        }
        None => s.none_before_flip += 1,
    }
}

/// The tick's waits of a state since the last line, for [`latency_line`].
fn tick_waits_line(s: &TickWaits, delayed: bool, q: &dyn Fn(&Vec<u32>, f64) -> f64) {
    if s.ticks == 0 {
        return;
    }
    let mut last: Vec<_> = s.last.iter().collect();
    last.sort_by_key(|(_, (durs, _))| std::cmp::Reverse(durs.len()));
    let last: Vec<String> = last
        .iter()
        .take(3)
        .map(|(place, (durs, gaps))| {
            format!(
                "{} x{} {:.1}/{:.1} ms, {:.2} ms before",
                place_name(**place),
                durs.len(),
                q(durs, 0.5),
                q(durs, 0.9),
                q(gaps, 0.5)
            )
        })
        .collect();
    let mut all: Vec<_> = s.all.iter().map(|(place, durs)| (place, durs, durs.iter().map(|&d| u64::from(d)).sum::<u64>())).collect();
    all.sort_by_key(|(_, _, total)| std::cmp::Reverse(*total));
    let all: Vec<String> = all
        .iter()
        .take(5)
        .map(|(place, durs, total)| {
            format!(
                "{} x{} {:.1} ms/tick p50 {:.2}",
                place_name(**place),
                durs.len(),
                *total as f64 / 1e3 / f64::from(s.ticks),
                q(durs, 0.5)
            )
        })
        .collect();
    tracing::info!(
        delayed,
        ticks = s.ticks,
        waits_per_tick = format_args!("{:.1}", q(&s.waits, 0.5) * 1e3),
        waited_per_tick = format_args!("{:.1}/{:.1}", q(&s.sum_us, 0.5), q(&s.sum_us, 0.9)),
        fence_spin_per_tick = format_args!("{:.1}/{:.1}", q(&s.spun_us, 0.5), q(&s.spun_us, 0.9)),
        any_thread_card_in_tick = format_args!("{:.1}/{:.1}", q(&s.card_us, 0.5), q(&s.card_us, 0.9)),
        no_wait_before_flip = s.none_before_flip,
        auto_sleep_ms = format_args!("{:.1}", f64::from(AUTO_US.load(Relaxed)) / 1e3),
        last_before_flip = %last.join("; "),
        most = %all.join("; "),
        "  tick waits (LARP_TICK_WAITS): per place in the title"
    );
}

/// Whether the last tick slept [`tick_delay`]'s sleep; its sleeps since the
/// last line and their microseconds.
static DELAYED: AtomicBool = AtomicBool::new(false);
static DELAYS: AtomicU64 = AtomicU64::new(0);
static DELAYED_US: AtomicU64 = AtomicU64::new(0);

/// [`tick_delay`]'s sleep, when it is on and in a period of it.
fn delay_tick() {
    static START: OnceLock<Instant> = OnceLock::new();
    let on = match tick_delay() {
        Some((_, 0)) => true,
        Some((_, period)) => (START.get_or_init(Instant::now).elapsed().as_secs() / period) % 2 == 1,
        None => false,
    };
    DELAYED.store(on, Relaxed);
    let delay = match tick_delay() {
        Some((Delay::Fixed(delay), _)) => delay,
        Some((Delay::Auto, _)) => Duration::from_micros(u64::from(AUTO_US.load(Relaxed))),
        None => Duration::ZERO,
    };
    if on && !delay.is_zero() {
        let _zone = larp_tracy::zone!("Reflex: the sleep before the game tick (LARP_TICK_DELAY)");
        let before = Instant::now();
        std::thread::sleep(delay);
        DELAYS.fetch_add(1, Relaxed);
        DELAYED_US.fetch_add(before.elapsed().as_micros() as u64, Relaxed);
    } else if on {
        DELAYS.fetch_add(1, Relaxed);
    }
}

/// The last ticks' frames and the game's time of each, and that of the
/// ticked frame whose present began last, for `crate::gameclock`; taken
/// once. The title reads its clock as its update thread comes to the tick,
/// before the sleeps [`tick_begin`] adds: over 300 frames its steps
/// (`GET_FRAME_TIME`) differed from those between these moments by 0.4 ms,
/// and by 2.4 ms from those between the ends of the sleeps (25/12).
static TICKS: Mutex<VecDeque<(u64, Instant)>> = Mutex::new(VecDeque::new());
static PRESENTED_TICK: Mutex<Option<Instant>> = Mutex::new(None);

fn ticked(frame: u64, clock: Instant) {
    let mut ticks = TICKS.lock().unwrap_or_else(PoisonError::into_inner);
    if ticks.len() >= 16 {
        ticks.pop_front();
    }
    ticks.push_back((frame, clock));
}

pub(crate) fn take_presented_tick() -> Option<Instant> {
    PRESENTED_TICK.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// The pads read (else the tick) of the ticked frame whose present began
/// last, for `crate::fgtimes`; taken once.
static PRESENTED_READ: Mutex<Option<Instant>> = Mutex::new(None);

pub(crate) fn take_presented_read() -> Option<Instant> {
    PRESENTED_READ.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// `LARP_LATENCY_TIMES=1` (or `LARP_FG_TIMES=1`, which reads the pads'
/// moment from here): each ticked frame's moments, by its number, from
/// its tick (after the driver's sleep: where the job graph reads the pads)
/// to its present, and per frame line the p50 / p90 of each leg
/// ([`latency_line`]). Off by default.
fn latency_times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_LATENCY_TIMES").is_ok_and(|v| v.trim() == "1") || crate::fgtimes::on();
        if on {
            tracing::info!(
                "Reflex: latency legs on (LARP_LATENCY_TIMES): tick (pads read) -> heaps flipped -> render thread \
                 begins -> origin event -> present, per ticked frame"
            );
        }
        on
    })
}

/// Reads of a pad's current reading made while no tick runs, since the
/// last line ([`pads_read`]).
static READS_OUTSIDE: AtomicU64 = AtomicU64::new(0);

/// The tick whose first pad read's host state age was counted.
static AGE_TICK: AtomicU64 = AtomicU64::new(0);

/// The title has read a pad's current reading (`gameinput`), on any of its
/// threads, `poll_age_us` after the poll thread last read the host: the
/// first read after a tick begins is that tick's [`Leg::Read`]
/// ([`latency_times`]) and its age is counted; one while no tick runs is
/// counted.
pub fn pads_read(poll_age_us: u64) {
    if !latency_times() {
        return;
    }
    match TICK.load(Relaxed) {
        0 => {
            READS_OUTSIDE.fetch_add(1, Relaxed);
        }
        frame => {
            stamp(frame, Leg::Read);
            if AGE_TICK.swap(frame, Relaxed) != frame {
                let set = usize::from(DELAYED.load(Relaxed));
                latency().legs[set][10].push(poll_age_us.min(u64::from(u32::MAX)) as u32);
            }
        }
    }
}

/// The moments of a ticked frame [`stamp`] takes.
#[derive(Clone, Copy)]
enum Leg {
    /// Its tick begins (after the driver's sleep).
    Tick = 0,
    /// The update thread flips the frame heaps: the render thread has
    /// finished the frame before and this one is built.
    Flip = 1,
    /// The render thread posts its token item (begins it).
    Posted = 2,
    /// The submit thread runs that item (the origin event).
    Submit = 3,
    /// Its present begins.
    Present = 4,
    /// The title's first read of a pad's current reading in the tick
    /// ([`pads_read`]).
    Read = 5,
}

/// A ticked frame's moments so far, and the update thread's processor
/// cycles at its tick and at its flip (`QueryThreadCycleTime`).
struct Stamps {
    frame: u64,
    at: [Option<Instant>; 6],
    cycles: [u64; 2],
    /// Its tick slept [`tick_delay`]'s sleep.
    delayed: bool,
}

/// The frames in flight ([`Stamps`]), the last tick's moment, and since the
/// last line each leg's microseconds: tick -> flip, of it the update
/// thread's busy time and its wait, flip -> posted, posted -> submit,
/// submit -> present, tick -> present, tick to tick.
#[derive(Default)]
struct Latency {
    frames: VecDeque<Stamps>,
    last_tick: Option<Instant>,
    /// Without and with [`tick_delay`]'s sleep.
    legs: [[Vec<u32>; 11]; 2],
    /// Processor cycles a microsecond, from the first tick's
    /// `QueryPerformanceCounter`-based clock against the time-stamp counter.
    first: Option<(Instant, u64)>,
}

fn latency() -> std::sync::MutexGuard<'static, Latency> {
    static LATENCY: OnceLock<Mutex<Latency>> = OnceLock::new();
    LATENCY.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// The calling thread's processor cycles so far.
fn thread_cycles() -> u64 {
    // (Declared here: the crate's Windows bindings leave out WindowsProgramming.)
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: *mut c_void, cycles: *mut u64) -> i32;
        fn GetCurrentThread() -> *mut c_void;
    }
    let mut cycles = 0u64;
    // SAFETY: the current thread's pseudo handle and a local.
    unsafe {
        let _ = QueryThreadCycleTime(GetCurrentThread(), &mut cycles);
    }
    cycles
}

/// Notes moment `leg` of ticked frame `frame` ([`latency_times`]); at its
/// present, its legs are counted and it is let go.
fn stamp(frame: u64, leg: Leg) {
    if frame == 0 || !latency_times() {
        return;
    }
    let now = Instant::now();
    let cycles = match leg {
        Leg::Tick | Leg::Flip => thread_cycles(),
        _ => 0,
    };
    let mut l = latency();
    if let Leg::Tick = leg {
        let delayed = DELAYED.load(Relaxed);
        // SAFETY: reads the time-stamp counter.
        let tsc = unsafe { core::arch::x86_64::_rdtsc() };
        l.first.get_or_insert((now, tsc));
        if let Some(before) = l.last_tick.replace(now) {
            l.legs[usize::from(delayed)][7].push(now.duration_since(before).as_micros() as u32);
        }
        l.frames.push_back(Stamps { frame, at: [Some(now), None, None, None, None, None], cycles: [cycles, 0], delayed });
        while l.frames.len() > 16 {
            l.frames.pop_front();
        }
        return;
    }
    let per_us = match l.first {
        Some((at, tsc)) => {
            let us = now.duration_since(at).as_micros() as f64;
            // SAFETY: reads the time-stamp counter.
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            (us > 1e6).then(|| now_tsc.wrapping_sub(tsc) as f64 / us)
        }
        None => None,
    };
    let Some(at) = l.frames.iter().position(|s| s.frame == frame) else { return };
    let s = &mut l.frames[at];
    if s.at[leg as usize].is_some() {
        return;
    }
    s.at[leg as usize] = Some(now);
    if let Leg::Flip = leg {
        s.cycles[1] = cycles;
    }
    if !matches!(leg, Leg::Present) {
        return;
    }
    let s = l.frames.remove(at).expect("found above");
    let us = |a: Option<Instant>, b: Option<Instant>| match (a, b) {
        (Some(a), Some(b)) if b >= a => Some(b.duration_since(a).as_micros() as u32),
        _ => None,
    };
    let [tick, flip, posted, submit, present, read] = s.at;
    *PRESENTED_READ.lock().unwrap_or_else(PoisonError::into_inner) = read.or(tick);
    let set = usize::from(s.delayed);
    let mut push = |i: usize, v: Option<u32>| {
        if let Some(v) = v {
            l.legs[set][i].push(v);
        }
    };
    let to_flip = us(tick, flip);
    push(0, to_flip);
    if let (Some(total), Some(per_us)) = (to_flip, per_us)
        && s.cycles[1] >= s.cycles[0]
    {
        let busy = ((s.cycles[1] - s.cycles[0]) as f64 / per_us).min(f64::from(total)) as u32;
        push(1, Some(busy));
        push(2, Some(total - busy));
    }
    push(3, us(flip, posted));
    push(4, us(posted, submit));
    push(5, us(submit, present));
    push(6, us(tick, present));
    push(8, us(tick, read));
    push(9, us(read, present));
}

/// The legs since the last line ([`latency_times`]), p50 / p90 in ms.
fn latency_line() {
    if !latency_times() {
        return;
    }
    let sets = std::mem::take(&mut latency().legs);
    let q = |v: &Vec<u32>, p: f64| -> f64 {
        if v.is_empty() {
            return f64::NAN;
        }
        let mut v = v.clone();
        v.sort_unstable();
        f64::from(v[((v.len() - 1) as f64 * p) as usize]) / 1e3
    };
    let delays = DELAYS.swap(0, Relaxed);
    let delayed_us = DELAYED_US.swap(0, Relaxed);
    for (set, legs) in sets.iter().enumerate() {
        if set == 1 && legs[6].is_empty() && legs[7].is_empty() {
            continue;
        }
        latency_set_line(legs, set == 1, delays, delayed_us, &q);
    }
    if tick_waits_wanted() {
        let waits = std::mem::take(&mut *tick_waits());
        for (set, s) in waits.iter().enumerate() {
            tick_waits_line(s, set == 1, &q);
        }
        submit_waits_line(&q);
    }
}

/// One state's [`latency_line`].
fn latency_set_line(legs: &[Vec<u32>; 11], delayed: bool, delays: u64, delayed_us: u64, q: &dyn Fn(&Vec<u32>, f64) -> f64) {
    let f = |i: usize| format!("{:.1}/{:.1}", q(&legs[i], 0.5), q(&legs[i], 0.9));
    let delay_mean_ms = if delayed && delays > 0 { delayed_us as f64 / delays as f64 / 1e3 } else { 0.0 };
    tracing::info!(
        delayed,
        delay_mean_ms = format_args!("{delay_mean_ms:.2}"),
        frames = legs[6].len(),
        tick_to_flip = %f(0),
        update_busy = %f(1),
        update_waits = %f(2),
        flip_to_render = %f(3),
        render_to_submit = %f(4),
        submit_to_present = %f(5),
        tick_to_present = %f(6),
        tick_interval = %f(7),
        tick_to_pad_read = %f(8),
        pad_read_to_present = %f(9),
        pad_state_age = %f(10),
        pad_reads_outside_ticks = READS_OUTSIDE.swap(0, Relaxed),
        nvapi_refused = REFUSED.load(Relaxed),
        "  latency legs (LARP_LATENCY_TIMES), p50/p90 ms"
    );
}

/// Counts a sleep before a game tick of `us` microseconds, for [`line`].
fn slept(us: u64) {
    SLEEPS.fetch_add(1, Relaxed);
    SLEPT_US.fetch_add(us, Relaxed);
    LONGEST_US.fetch_max(us, Relaxed);
}

/// The game tick [`tick_begin`] opened has returned.
pub fn tick_end() {
    IN_TICK.set(false);
    let frame = TICK.swap(0, Relaxed);
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::SimulationEnd);
    }
}

/// The update thread flips the frame heaps: the tick it is in has a frame
/// for the render thread. Outside a tick (the title's start and end) and at
/// a tick's second flip, nothing.
pub fn frame_built() {
    let frame = TICK.load(Relaxed);
    if frame != 0 && FLIPPED.swap(frame, Relaxed) != frame {
        waits_at_flip();
        stamp(frame, Leg::Flip);
        if BUILT.swap(frame, Relaxed) != 0 {
            NOT_BEGUN.fetch_add(1, Relaxed);
        }
    }
}

/// The render thread posts a frame's token item, with the token the frame's
/// record has: 0 for a new frame, whose item the submit thread runs as the
/// origin event. A record that has its token is shown again with no origin
/// event; its present takes a number of its own.
pub fn frame_posted(token: u64) {
    let built = BUILT.swap(0, Relaxed);
    if token != 0 {
        NOT_BEGUN.fetch_add(u64::from(built != 0), Relaxed);
        return;
    }
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let frame = if built != 0 { (built, true) } else { (number(), false) };
    if frame.1 {
        stamp(frame.0, Leg::Posted);
    }
    let mut submitting = submitting();
    submitting.posted.push_back(frame);
    while submitting.posted.len() > POSTED {
        submitting.posted.pop_front();
        NOT_RUN.fetch_add(1, Relaxed);
    }
}

/// The title's submit thread begins a frame at the origin event: the oldest
/// posted one, or with none posted one of its own.
pub(crate) fn submit_begin() {
    submit_waits_begin();
    let Some(api) = api() else { return };
    let frame = {
        let mut s = submitting();
        let frame = s.submit_begun(number);
        s.thread = Some(std::thread::current().id());
        drop(s);
        if frame.1 {
            stamp(frame.0, Leg::Submit);
        }
        frame.0
    };
    mark(api, frame, Kind::SubmitStart);
}

/// `LARP_REFLEX_PACE_MARKERS=1`: a frame's submission is marked ended
/// before the title's thread blocks in a pacing wait (its wait for a flip
/// at the frame cap, [`submit_end_before_pace`]), not at its present, so
/// the driver does not count the cap's wait as render submission. After
/// NVIDIA's SDK as vodka v0.8.0 d6d5bbf94 has it (on there, for its
/// Streamline path); off by default here: it changes what the driver's
/// sleep is steered by, and our latency work (tick delay, card pace) was
/// measured with the submission ending at the present.
fn pace_markers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_REFLEX_PACE_MARKERS")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
        if on {
            tracing::info!("Reflex: LARP_REFLEX_PACE_MARKERS=1, a submission ends before the frame cap's wait");
        }
        on
    })
}

/// The title's thread is about to block in a pacing wait for an event
/// other than the origin (`crate::frame`): with [`pace_markers`], the
/// submission it began ends here.
pub(crate) fn submit_end_before_pace() {
    if !pace_markers() {
        return;
    }
    let Some(api) = api() else { return };
    let ended = submitting().end_before_pace(std::thread::current().id());
    if let Some(frame) = ended {
        mark(api, frame, Kind::SubmitEnd);
    }
}

/// The title presents: the frame its submission ends and its present
/// begins with, for [`present_end`]; 0 without the mode.
pub(crate) fn present_begin() -> u64 {
    submit_waits_end();
    let Some(api) = api() else { return 0 };
    let ((frame, ticked), submitted) = submitting().present_begun(number);
    if ticked { &OF_A_TICK } else { &OF_THEIR_OWN }.fetch_add(1, Relaxed);
    *PRESENTED_TICK.lock().unwrap_or_else(PoisonError::into_inner) = ticked
        .then(|| TICKS.lock().unwrap_or_else(PoisonError::into_inner).iter().find(|t| t.0 == frame).map(|t| t.1))
        .flatten();
    if ticked {
        stamp(frame, Leg::Present);
    }
    if submitted {
        mark(api, frame, Kind::SubmitEnd);
    }
    mark(api, frame, Kind::PresentStart);
    PRESENTING.store(frame, Relaxed);
    frame
}

/// The number of the frame being presented (0: none, Reflex inactive), for
/// Streamline's tags of it (`crate::slfg`).
static PRESENTING: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presenting() -> u64 {
    if ACTIVE.load(Relaxed) { PRESENTING.load(Relaxed) } else { 0 }
}

/// The present [`present_begin`] opened has been made.
pub(crate) fn present_end(frame: u64) {
    if frame != 0
        && let Some(api) = api()
    {
        mark(api, frame, Kind::PresentEnd);
    }
}

/// The log's lines of what was counted since the last, while the mode is
/// on, right after the frame line (`crate::host`'s meter): the sleeps for a
/// release build too, indented as that line's continuation, where there
/// were any (none with `LARP_REFLEX_SLEEP=0` or without a game tick).
pub(crate) fn line() {
    // Taken while the mode is off too: sleeps from before it went off are
    // not of the time since the last line once it is on again.
    let sleeps = SLEEPS.swap(0, Relaxed);
    let slept = SLEPT_US.swap(0, Relaxed);
    let longest = LONGEST_US.swap(0, Relaxed);
    if !ACTIVE.load(Relaxed) {
        return;
    }
    latency_line();
    tick_delay_line();
    if sleeps != 0 {
        tracing::info!(
            "  Reflex: {} sleeps before a game tick since the last line, {:.1} ms on average, the longest {:.1} ms",
            sleeps,
            slept as f64 / 1e3 / sleeps as f64,
            longest as f64 / 1e3,
        );
    }
    tracing::debug!(
        "Reflex since the last line: {} sleeps before a game tick, {:.1} ms on average, the longest {:.1} ms; presents with a tick's frame number {} and with one of their own {}; built frames the render thread did not begin {} and posted ones the submit thread did not {}; calls refused {}",
        sleeps,
        slept as f64 / 1e3 / sleeps.max(1) as f64,
        longest as f64 / 1e3,
        OF_A_TICK.swap(0, Relaxed),
        OF_THEIR_OWN.swap(0, Relaxed),
        NOT_BEGUN.swap(0, Relaxed),
        NOT_RUN.swap(0, Relaxed),
        REFUSED.swap(0, Relaxed),
    );
}

/// The sleeps before a game tick of [`tick_delay`] since the last line, for
/// [`line`] (with [`latency_times`], [`latency_line`] reports them).
fn tick_delay_line() {
    if tick_delay().is_none() || latency_times() {
        return;
    }
    let delays = DELAYS.swap(0, Relaxed);
    let delayed_us = DELAYED_US.swap(0, Relaxed);
    if delays != 0 {
        tracing::info!(
            "  tick delay (LARP_TICK_DELAY): {} ticks since the last line, slept {:.1} ms on average before each; auto's sleep now {:.1} ms",
            delays,
            delayed_us as f64 / 1e3 / delays as f64,
            f64::from(AUTO_US.load(Relaxed)) / 1e3,
        );
    }
}

/// For tests of [`line`] through the frame meter (`crate::host`'s
/// `meter_tests`, under their lock: the mode and the counts are
/// process-wide).
#[cfg(test)]
pub(crate) mod testing {
    use super::{ACTIVE, LONGEST_US, Relaxed, SLEEPS, SLEPT_US};

    /// The mode on, as if the driver had taken it, until dropped; then off
    /// with no sleeps counted.
    pub(crate) struct On;

    impl On {
        pub(crate) fn new() -> Self {
            ACTIVE.store(true, Relaxed);
            On
        }
    }

    impl Drop for On {
        fn drop(&mut self) {
            ACTIVE.store(false, Relaxed);
            for count in [&SLEEPS, &SLEPT_US, &LONGEST_US] {
                count.store(0, Relaxed);
            }
        }
    }

    /// A sleep before a game tick of `us` microseconds, counted as
    /// `tick_begin` counts the driver's.
    pub(crate) fn slept(us: u64) {
        super::slept(us);
    }
}

#[cfg(test)]
mod submitting_tests {
    use super::Submitting;

    #[test]
    fn a_present_without_a_begun_submission_marks_no_submission_end() {
        let mut s = Submitting { activation: 1, ..Default::default() };
        let mut next = 10;
        let mut number = || {
            next += 1;
            next
        };
        // A ticked frame: posted, begun at the origin event, presented.
        s.posted.push_back((5, true));
        assert_eq!(s.submit_begun(&mut number), (5, true));
        assert_eq!(s.present_begun(&mut number), ((5, true), true));
        // A record shown again with no origin event: a number of its own,
        // and no submission to end.
        assert_eq!(s.present_begun(&mut number), ((11, false), false));
        // No frame posted (the loading screen): the submit thread's own.
        assert_eq!(s.submit_begun(&mut number), (12, false));
        assert_eq!(s.present_begun(&mut number), ((12, false), true));
    }

    #[test]
    fn frames_of_an_earlier_activation_are_dropped() {
        let mut s = Submitting { activation: 1, ..Default::default() };
        s.posted.push_back((7, true));
        s.posted.push_back((8, true));
        assert_eq!(s.submit_begun(|| unreachable!()), (7, true));
        // The same activation (a change of boost): kept.
        s.renew(1);
        assert_eq!(s.posted.len(), 1);
        assert_eq!(s.current, Some((7, true)));
        // Off and on again: the submission begun before ends unmarked, and
        // the frame posted before is not begun.
        s.renew(2);
        assert!(s.posted.is_empty() && s.current.is_none());
        assert_eq!(s.present_begun(|| 20), ((20, false), false));
        assert_eq!(s.submit_begun(|| 21), (21, false));
    }

    #[test]
    fn a_pacing_wait_ends_the_submission_once_on_its_own_thread() {
        let me = std::thread::current().id();
        let other = std::thread::spawn(|| std::thread::current().id()).join().unwrap();
        let mut s = Submitting { activation: 1, ..Default::default() };
        s.posted.push_back((3, true));
        s.submit_begun(|| unreachable!());
        s.thread = Some(me);
        // Another thread's wait ends nothing.
        assert_eq!(s.end_before_pace(other), None);
        // The first wait ends it, a second wait of the same frame does not.
        assert_eq!(s.end_before_pace(me), Some(3));
        assert_eq!(s.end_before_pace(me), None);
        // Its present: no second end.
        assert_eq!(s.present_begun(|| unreachable!()), ((3, true), false));
        // The next frame, presented with no wait: ended at its present.
        s.submit_begun(|| 4);
        assert_eq!(s.present_begun(|| unreachable!()), ((4, false), true));
        // No frame begun: nothing to end.
        assert_eq!(s.end_before_pace(me), None);
    }
}

#[cfg(test)]
mod tests {
    use super::parse_sleep_enabled;

    #[test]
    fn reflex_sleep_defaults_on_and_honors_disable_values() {
        assert!(parse_sleep_enabled(None));
        assert!(parse_sleep_enabled(Some("")));
        assert!(parse_sleep_enabled(Some("1")));
        assert!(parse_sleep_enabled(Some("true")));
        assert!(!parse_sleep_enabled(Some("0")));
        assert!(!parse_sleep_enabled(Some("off")));
        assert!(!parse_sleep_enabled(Some("FALSE")));
        assert!(!parse_sleep_enabled(Some(" no ")));
    }
}

#[cfg(test)]
mod tick_delay_tests {
    use super::*;

    #[test]
    fn the_tick_delay_reads_a_fixed_time_or_auto_with_a_period() {
        assert_eq!(parse_tick_delay("25"), Some((Delay::Fixed(Duration::from_millis(25)), 0)));
        assert_eq!(parse_tick_delay(" auto , 5"), Some((Delay::Auto, 5)));
        assert_eq!(parse_tick_delay("AUTO"), Some((Delay::Auto, 0)));
        assert_eq!(parse_tick_delay("0"), None);
        assert_eq!(parse_tick_delay("101"), None);
        assert_eq!(parse_tick_delay("x"), None);
    }

    #[test]
    fn auto_goes_up_slowly_while_the_tick_waits_and_down_fast_when_it_does_not() {
        assert_eq!(steer(0, Some(20_000)), AUTO_UP_US);
        assert_eq!(steer(10_000, Some(AUTO_MARGIN_US + 1)), 10_000 + AUTO_UP_US);
        assert_eq!(steer(10_000, Some(AUTO_MARGIN_US)), 10_000 - AUTO_DOWN_US);
        assert_eq!(steer(10_000, None), 10_000 - AUTO_DOWN_US);
        assert_eq!(steer(1_000, None), 0);
        assert_eq!(steer(AUTO_MOST_US, Some(30_000)), AUTO_MOST_US);
    }
}
