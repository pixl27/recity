//! Falling rain in the seasons' wet weather, build 1.0.2.1 only:
//! `LARP_RAIN_FIX=1` (off by default).
//!
//! The title's weather types are records of 0x38 bytes in a table (its
//! pointer at title+0xab45eb8, its count at +0xab45e80). A record points at
//! a sky preset (+0x28) and at the hash of its kind's name (+0x30); a
//! preset's rain is a float at +0x18. On this build the base types that rain
//! (7 drizzle, 8 rain, 10 thunderstorm, 11 hurricane, 12 shower) have rain in
//! their presets, but the season cycles' types (from 17 on: am_rain,
//! am_heavyrain and their kin) point at presets without any: a wet weather
//! of the seasons darkens the sky and drops nothing. That is the weather the
//! weather mod (VarIable Weather Everywhere) holds: am_rain, with "rain at
//! the camera 0.00" in its log and sunny stills (bench rain1, 15/12).
//!
//! While the option is on and no mission or cutscene owns the weather, at
//! each weather update (the hook of [`super`], on the update's own thread):
//!
//! - the types being shown are taken (the override, else the forced type,
//!   else the cycle's previous and next and the blend between them); a wet
//!   kind whose preset has no rain is pointed at its rainy base type's preset,
//!   and pointed back once it is no longer shown. Either way by a
//!   compare-exchange: a pointer the title wrote meanwhile is left alone.
//! - the falling rain's intensity (a float at title+0x9e6ffd0; negative, the
//!   title's own "none" value, and then the title samples the weather at the
//!   camera, which gives no rain here) is set to the blend of the two presets'
//!   rain, at most 1, only over the title's negative value, and given back
//!   when the rain stops or a mission takes the weather.
//!
//! Each pointer the title's globals hold is checked with `VirtualQuery`
//! before it is read; the regions found are kept until the table or the
//! atmosphere manager moves.
//!
//! Credits: the method, the offsets and the wet kinds are vodka v0.7.4's
//! `apps/larp/src/rain.rs` (GPL-3.0-or-later), after kGierek's rebase
//! (vodka #2326, first #1652) of Enlil's rain fix, after KetcappDev's Larp
//! Universal Rain Fix (MIT).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

const TYPE_COUNT: usize = 0xab4_5e80;
const TYPES: usize = 0xab4_5eb8;
const PREV: usize = 0xab4_6190;
const NEXT: usize = 0xab4_6194;
const INTERP: usize = 0xab4_6198;
const FORCED: usize = super::FORCED_TYPE;
const OVERRIDE: usize = 0xab4_6418;
const ON_MISSION: usize = 0x9e4_0e38;
const ATMOS_MANAGER: usize = 0x856_e340;
/// The falling rain's intensity; negative: the title's own.
const FALLING_RAIN: usize = 0x9e6_ffd0;
/// The rain at the camera (`f32`, 0 dry), written by the title's weather
/// update at 0x2371230 + 0x18 (`vmovss [rip+0x87d4fba], xmm1`; VarIable
/// Weather Everywhere's `RAIN_WRITE`).
const RAIN_AT_CAMERA: usize = 0xab4_6204;

/// Rain at the camera above `WET_FROM` for `WET_AFTER` makes it wet for
/// DLSS (`larp_gpu::dlss::set_wet`); at or below `DRY_BELOW` for
/// `DRY_AFTER` dry again: a feature is remade at each change, so a short
/// shelter or a gust keeps it.
const WET_FROM: f32 = 0.05;
const DRY_BELOW: f32 = 0.01;
const WET_AFTER: Duration = Duration::from_secs(3);
const DRY_AFTER: Duration = Duration::from_secs(60);

const STRIDE: usize = 0x38;
const PRESET_AT: usize = 0x28;
const KIND_AT: usize = 0x30;
const RAIN_AT: usize = 0x18;
const FIRST_SEASONAL: usize = 17;
const MAX_TYPES: usize = 512;
const RAINY_BASES: [usize; 5] = [7, 8, 10, 11, 12];

/// The base type whose preset rains for a wet kind (its name's hash).
fn rainy_base(kind: u32) -> Option<usize> {
    Some(match kind {
        0x54a6_9840 => 8,  // rain
        0x7d71_0bf6 => 10, // heavyrain: thunderstorm
        0xe726_79d5 => 12, // shower
        0x031e_5073 => 12, // showers: shower
        0xe7cb_5783 => 10, // heavyshower: thunderstorm
        0x995c_7f44 => 7,  // drizzle
        0x7c1c_4a13 => 10, // thunderstorm
        // tropicalstorm (0x6515_d1fa) is left alone: its preset is dry, yet the
        // title rains at full strength at the camera for it (1.00, 15/12); a
        // hurricane's preset would lower it to 0.80.
        0x320d_0951 => 11, // hurricane
        0xb677_829f => 8,  // thunder: rain (the title's own thunder is dry)
        0x606d_fa69 => 10, // thunderlightning: thunderstorm
        _ => return None,
    })
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static BASE: AtomicUsize = AtomicUsize::new(0);
static STATE: Mutex<State> = Mutex::new(State::new());

/// `LARP_RAIN_FIX` asks for it (1, on, true, yes).
pub(super) fn wanted() -> bool {
    std::env::var("LARP_RAIN_FIX").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Takes the title image at `base` (`size` bytes, build 1.0.2.1, the weather
/// update hooked) when every global above is mapped as used. One log line.
pub(super) fn install(base: usize, size: usize) -> bool {
    let fields = [
        (TYPES, 8, false),
        (TYPE_COUNT, 4, false),
        (PREV, 4, false),
        (NEXT, 4, false),
        (INTERP, 4, false),
        (FORCED, 4, false),
        (OVERRIDE, 4, false),
        (ON_MISSION, 1, false),
        (ATMOS_MANAGER, 8, false),
        (FALLING_RAIN, 4, true),
        (RAIN_AT_CAMERA, 4, false),
    ];
    let bad = fields.iter().find(|&&(rva, len, write)| {
        rva + len > size || !(base + rva).is_multiple_of(len) || region(base + rva, len, write).is_none()
    });
    if let Some(&(rva, _, _)) = bad {
        tracing::warn!(rva = format_args!("{rva:#x}"), "rain fix: a weather global is not mapped as expected, left out");
        return false;
    }
    BASE.store(base, Relaxed);
    ENABLED.store(true, Relaxed);
    tracing::info!(
        "rain fix: on for build 1.0.2.1 (the seasons' wet weather takes its base type's rain; missions and cutscenes keep theirs); LARP_RAIN_FIX=0 turns it off"
    );
    true
}

/// One look, at the entry of the title's weather update, on its thread.
///
/// # Safety
/// [`install`] took the image (its globals checked), and the caller is the
/// title's weather update, which keeps the weather table live meanwhile.
pub(super) unsafe fn tick() {
    if !ENABLED.load(Relaxed) {
        return;
    }
    let Ok(mut guard) = STATE.try_lock() else { return };
    let state = &mut *guard;
    let base = BASE.load(Relaxed);
    // SAFETY (the reads of the image's globals): checked by `install`.
    unsafe {
        let table = pointer(base + TYPES);
        let manager = pointer(base + ATMOS_MANAGER);
        if table == 0 || (table, manager) != state.roots {
            state.regions.clear();
            state.roots = (table, manager);
        }
        let types = Types::checked(table, word(base + TYPE_COUNT), &mut state.regions);
        if !state.census
            && let Some(types) = types
        {
            state.census = true;
            census(types, &mut state.regions);
        }
        let mission = mission_or_cutscene(base, &mut state.regions);
        let blend = if mission { None } else { Some(shown(base)) };
        let fx = AtomicU32::from_ptr((base + FALLING_RAIN) as *mut u32);
        state.update(types, blend, fx);
        // Whether it rains at the camera, for DLSS's rain preset.
        let camera = f32::from_bits(AtomicU32::from_ptr((base + RAIN_AT_CAMERA) as *mut u32).load(Relaxed));
        let was = state.wet.wet;
        let wet = state.wet.step(camera, Instant::now());
        if wet != was {
            larp_gpu::dlss::set_wet(wet);
            tracing::info!(wet, camera, "rain fix: rain at the camera {}", if wet { "held: wet" } else { "gone: dry" });
        }
        let patches = state.patches;
        let now = state.fx.map(|(_, mine)| {
            let b = blend.unwrap_or(Blend { prev: -1, next: -1, interp: 0.0 });
            (b.prev, b.next, patches.iter().flatten().count() as u8, f32::from_bits(mine))
        });
        let key = now.map(|(p, n, c, _)| (p, n, c));
        if key != state.logged {
            state.logged = key;
            match now {
                Some((prev, next, patched, intensity)) => {
                    let seasonal: Vec<String> = patches
                        .iter()
                        .flatten()
                        .map(|p| {
                            let had = preset_rain(p.original, &mut state.regions).unwrap_or(f32::NAN);
                            format!("type {} (kind {:#x}): preset rain {had} -> type {}'s", p.index, p.kind, base_of(p.kind))
                        })
                        .collect();
                    tracing::info!(prev, next, patched, intensity, "rain fix: falling rain driven; {}", seasonal.join(", "));
                }
                None => tracing::info!(mission, "rain fix: released (dry weather, a mission or cutscene, or the title's own intensity)"),
            }
        }
    }
}

/// One log line, once: each distinct preset of the table, the first type
/// on it and how many share it, with its rain.
fn census(types: Types, regions: &mut Regions) {
    let mut seen: Vec<(usize, usize, usize)> = Vec::new();
    for index in 0..types.count {
        let Some(preset) = types.preset(index) else { continue };
        match seen.iter_mut().find(|s| s.0 == preset) {
            Some(s) => s.2 += 1,
            None => seen.push((preset, index, 1)),
        }
    }
    let list: Vec<String> = seen
        .iter()
        .map(|&(preset, first, n)| {
            let kind = types.kind(first, regions).unwrap_or(0);
            match preset_rain(preset, regions) {
                Some(rain) => format!("#{first} ({kind:#x}) x{n}: {rain:.2}"),
                None => format!("#{first} ({kind:#x}) x{n}: unreadable"),
            }
        })
        .collect();
    tracing::info!(types = types.count, presets = seen.len(), "rain fix: the weather table's presets and their rain: {}", list.join(", "));
}

fn base_of(kind: u32) -> usize {
    rainy_base(kind).unwrap_or(0)
}

/// The types being shown.
///
/// # Safety
/// `base` is the checked image.
unsafe fn shown(base: usize) -> Blend {
    // SAFETY: the caller's promise.
    unsafe {
        blend_of(
            word(base + OVERRIDE) as i32,
            word(base + FORCED) as i32,
            word(base + PREV) as i32,
            word(base + NEXT) as i32,
            f32::from_bits(word(base + INTERP)),
        )
    }
}

/// The override, else the forced type, else the cycle's two and the blend
/// between.
fn blend_of(over: i32, forced: i32, prev: i32, next: i32, interp: f32) -> Blend {
    if over >= 0 {
        Blend { prev: over, next: -1, interp: 0.0 }
    } else if forced >= 0 {
        Blend { prev: forced, next: -1, interp: 0.0 }
    } else {
        Blend { prev, next, interp }
    }
}

/// A story mission or a cutscene's atmosphere owns the weather. A weather
/// forced or frozen in free roam (the weather mod's) does not count.
///
/// # Safety
/// `base` is the checked image.
unsafe fn mission_or_cutscene(base: usize, regions: &mut Regions) -> bool {
    // SAFETY: the caller's promise; the manager is checked before it is read.
    unsafe {
        if byte(base + ON_MISSION) != 0 {
            return true;
        }
        let manager = pointer(base + ATMOS_MANAGER);
        manager != 0 && (!manager.is_multiple_of(4) || !regions.check(manager, 8, false) || word(manager + 4) != 0)
    }
}

// ---- the title's memory ----

/// # Safety
/// `at` is aligned and readable.
unsafe fn word(at: usize) -> u32 {
    // SAFETY: the caller's promise.
    unsafe { (at as *const u32).read_volatile() }
}

/// # Safety
/// `at` is aligned and readable.
unsafe fn pointer(at: usize) -> usize {
    // SAFETY: the caller's promise.
    unsafe { (at as *const usize).read_volatile() }
}

/// # Safety
/// `at` is readable.
unsafe fn byte(at: usize) -> u8 {
    // SAFETY: the caller's promise.
    unsafe { (at as *const u8).read_volatile() }
}

/// The committed region holding `len` bytes at `at`, readable (and writable
/// if `write`), no guard page: (start, end, writable).
fn region(at: usize, len: usize, write: bool) -> Option<(usize, usize, bool)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, VirtualQuery};
    const READ: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    const WRITE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
    let end = at.checked_add(len)?;
    if at < 0x10000 || len == 0 {
        return None;
    }
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: VirtualQuery only looks at the address; `info` is its output.
    if unsafe { VirtualQuery(at as *const _, &mut info, size) } != size {
        return None;
    }
    let start = info.BaseAddress as usize;
    let limit = start.checked_add(info.RegionSize)?;
    let writable = info.Protect & WRITE != 0;
    let fits = info.State == MEM_COMMIT
        && info.Protect & PAGE_GUARD == 0
        && (if write { writable } else { info.Protect & READ != 0 })
        && start <= at
        && end <= limit;
    fits.then_some((start, limit, writable))
}

/// Regions found mapped, kept while the title's roots stay.
struct Regions {
    list: [(usize, usize, bool); 16],
    len: usize,
    next: usize,
    #[cfg(test)]
    probes: usize,
}

impl Regions {
    const fn new() -> Self {
        Self {
            list: [(0, 0, false); 16],
            len: 0,
            next: 0,
            #[cfg(test)]
            probes: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    fn check(&mut self, at: usize, len: usize, write: bool) -> bool {
        let Some(end) = at.checked_add(len) else { return false };
        if at < 0x10000 || len == 0 {
            return false;
        }
        if self.list[..self.len].iter().any(|&(s, e, w)| s <= at && end <= e && (!write || w)) {
            return true;
        }
        #[cfg(test)]
        {
            self.probes += 1;
        }
        let Some(found) = region(at, len, write) else { return false };
        if let Some(same) = self.list[..self.len].iter_mut().find(|r| (r.0, r.1) == (found.0, found.1)) {
            same.2 |= found.2;
        } else if self.len < self.list.len() {
            self.list[self.len] = found;
            self.len += 1;
        } else {
            self.list[self.next] = found;
            self.next = (self.next + 1) % self.list.len();
        }
        true
    }
}

/// A preset's rain (none for no preset), if its field is readable and finite.
fn preset_rain(preset: usize, regions: &mut Regions) -> Option<f32> {
    if preset == 0 {
        return Some(0.0);
    }
    if !preset.is_multiple_of(4) || !regions.check(preset, RAIN_AT + 4, false) {
        return None;
    }
    // SAFETY: checked just above; the weather update keeps presets live.
    let rain = f32::from_bits(unsafe { word(preset + RAIN_AT) });
    rain.is_finite().then(|| rain.max(0.0))
}

// ---- what is shown and what is changed ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Types {
    table: usize,
    count: usize,
}

/// A type's preset pointer we changed: from `original` to `replacement`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Patch {
    index: usize,
    kind: u32,
    original: usize,
    replacement: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Blend {
    prev: i32,
    next: i32,
    interp: f32,
}

struct Plan {
    patches: [Option<Patch>; 2],
    intensity: f32,
}

impl Types {
    fn checked(table: usize, count: u32, regions: &mut Regions) -> Option<Self> {
        let count = count as usize;
        if count <= FIRST_SEASONAL || count > MAX_TYPES {
            return None;
        }
        (table.is_multiple_of(align_of::<AtomicUsize>()) && regions.check(table, count * STRIDE, true))
            .then_some(Self { table, count })
    }

    fn record(&self, index: usize) -> Option<usize> {
        (index < self.count).then(|| self.table + index * STRIDE)
    }

    fn kind(&self, index: usize, regions: &mut Regions) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: a record of the checked table.
        let named = unsafe { pointer(record + KIND_AT) };
        if named == 0 {
            // A base type is named by its own first word.
            // SAFETY: as above.
            return Some(if index < FIRST_SEASONAL { unsafe { word(record) } } else { 0 });
        }
        if !named.is_multiple_of(4) || !regions.check(named, 4, false) {
            return None;
        }
        // SAFETY: checked just above.
        Some(unsafe { word(named) })
    }

    fn slot(&self, index: usize) -> Option<&AtomicUsize> {
        let record = self.record(index)?;
        // SAFETY: a record of the table checked for reading and writing,
        // aligned; the reference does not outlive this look.
        Some(unsafe { AtomicUsize::from_ptr((record + PRESET_AT) as *mut usize) })
    }

    fn preset(&self, index: usize) -> Option<usize> {
        Some(self.slot(index)?.load(Relaxed))
    }

    fn restore(&self, patch: Patch, regions: &mut Regions) {
        // A load can rebuild the table in place: only our own pointer, on the
        // same kind, back to a preset still readable.
        if self.kind(patch.index, regions) == Some(patch.kind)
            && let Some(slot) = self.slot(patch.index)
            && slot.load(Relaxed) == patch.replacement
            && preset_rain(patch.original, regions).is_some()
        {
            let _ = slot.compare_exchange(patch.replacement, patch.original, Relaxed, Relaxed);
        }
    }

    /// One shown type: its rain, and the patch it needs (none for a dry
    /// kind or one that rains by itself). None: not readable now, or a wet
    /// kind with nothing to take its rain from.
    fn sample(&self, index: usize, old: &[Option<Patch>; 2], regions: &mut Regions) -> Option<(f32, Option<Patch>)> {
        let current = self.preset(index)?;
        let kind = self.kind(index, regions)?;
        let rain = preset_rain(current, regions)?;
        let Some(base) = rainy_base(kind) else { return Some((rain, None)) };
        let ours = old.iter().flatten().find(|p| p.index == index && p.kind == kind && p.replacement == current);
        if rain > 0.0 && ours.is_none() {
            return Some((rain, None));
        }
        let original = ours.map_or(current, |p| p.original);
        let replacement = self.preset(base)?;
        let amount = if replacement == current { rain } else { preset_rain(replacement, regions)? };
        if amount <= 0.0 || (ours.is_some() && preset_rain(original, regions)? > 0.0) {
            return None;
        }
        Some((amount, Some(Patch { index, kind, original, replacement })))
    }

    /// Both shown types worked out before either is changed: a table being
    /// built is left for the next look, never half changed.
    fn plan(&self, blend: Blend, old: &[Option<Patch>; 2], regions: &mut Regions) -> Option<Plan> {
        let (prev, a) = self.sample(usize::try_from(blend.prev).ok()?, old, regions)?;
        let (next, b) = if blend.next == -1 || blend.next == blend.prev {
            (prev, None)
        } else {
            self.sample(usize::try_from(blend.next).ok()?, old, regions)?
        };
        let interp = if blend.interp.is_finite() { blend.interp.clamp(0.0, 1.0) } else { 0.0 };
        let amount = if blend.next < 0 { prev } else { prev * (1.0 - interp) + next * interp };
        if amount <= 0.0 {
            return None;
        }
        let patches = [a, b];
        // New patches only while every rainy base type has its rain.
        if patches != *old && patches.iter().any(Option::is_some) {
            for base in RAINY_BASES {
                if preset_rain(self.preset(base)?, regions)? <= 0.0 {
                    return None;
                }
            }
        }
        Some(Plan { patches, intensity: amount.min(1.0) })
    }
}

/// Whether it rains at the camera, said only once the rain has held
/// (`WET_FROM`, `WET_AFTER`) or the dry has (`DRY_BELOW`, `DRY_AFTER`).
struct Wet {
    wet: bool,
    /// Since when the rain has stood on the other side.
    since: Option<Instant>,
}

impl Wet {
    /// One look at the rain at the camera (`rain`, a value that is not a
    /// number counting as dry) at `now`: whether it is wet.
    fn step(&mut self, rain: f32, now: Instant) -> bool {
        let other_side = if self.wet { !(rain > DRY_BELOW) } else { rain > WET_FROM };
        if !other_side {
            self.since = None;
            return self.wet;
        }
        let since = *self.since.get_or_insert(now);
        let hold = if self.wet { DRY_AFTER } else { WET_AFTER };
        if now.duration_since(since) >= hold {
            self.wet = !self.wet;
            self.since = None;
        }
        self.wet
    }
}

struct State {
    table: Option<Types>,
    patches: [Option<Patch>; 2],
    /// The title's intensity before ours and ours (the bits), while ours stands.
    fx: Option<(u32, u32)>,
    logged: Option<(i32, i32, u8)>,
    census: bool,
    roots: (usize, usize),
    regions: Regions,
    wet: Wet,
}

impl State {
    const fn new() -> Self {
        Self {
            table: None,
            patches: [None; 2],
            fx: None,
            logged: None,
            census: false,
            roots: (0, 0),
            regions: Regions::new(),
            wet: Wet { wet: false, since: None },
        }
    }

    fn release_fx(&mut self, fx: &AtomicU32) {
        if let Some((original, mine)) = self.fx.take() {
            let _ = fx.compare_exchange(mine, original, Relaxed, Relaxed);
        }
    }

    /// One look: `types` the table now (None: not readable), `blend` what is
    /// shown (None: dry by choice, a mission or a cutscene).
    fn update(&mut self, types: Option<Types>, blend: Option<Blend>, fx: &AtomicU32) {
        let Some(types) = types else {
            // Patches stay remembered, to be put back if the same table returns.
            self.release_fx(fx);
            return;
        };
        if self.table.is_some_and(|old| old.table != types.table) {
            // Another table: nothing of ours is in it.
            self.release_fx(fx);
            self.patches = [None; 2];
        }
        self.table = Some(types);
        let plan = blend.and_then(|b| types.plan(b, &self.patches, &mut self.regions));
        let wanted = plan.as_ref().map_or([None; 2], |p| p.patches);
        let mut hidden = [None; 2];
        let mut hidden_n = 0;
        for &patch in self.patches.iter().flatten() {
            if !wanted.contains(&Some(patch)) {
                if patch.index < types.count {
                    types.restore(patch, &mut self.regions);
                } else if hidden_n < hidden.len() {
                    hidden[hidden_n] = Some(patch);
                    hidden_n += 1;
                }
            }
        }
        if hidden_n != 0 {
            // A count shrunk for a moment hides a patch of ours: put back
            // what can be, keep the hidden ones until the count returns.
            for &patch in self.patches.iter().flatten() {
                if wanted.contains(&Some(patch)) && patch.index < types.count {
                    types.restore(patch, &mut self.regions);
                }
            }
            self.patches = hidden;
            self.release_fx(fx);
            return;
        }
        for (i, change) in wanted.iter().enumerate() {
            let Some(patch) = *change else { continue };
            let Some(slot) = types.slot(patch.index) else { continue };
            if self.patches.contains(&Some(patch)) && slot.load(Relaxed) == patch.replacement {
                continue;
            }
            if slot.compare_exchange(patch.original, patch.replacement, Relaxed, Relaxed).is_err() {
                // The title wrote it meanwhile: back out of ours only.
                for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                    types.restore(p, &mut self.regions);
                }
                self.patches = [None; 2];
                self.release_fx(fx);
                return;
            }
        }
        self.patches = wanted;
        let Some(plan) = plan else {
            self.release_fx(fx);
            return;
        };
        let now = fx.load(Relaxed);
        let owned = self.fx.filter(|&(_, mine)| mine == now);
        if owned.is_none() {
            self.fx = None;
            let current = f32::from_bits(now);
            // Only over the title's own "none" (negative, finite).
            if !(current.is_finite() && current < 0.0) {
                return;
            }
        }
        let original = owned.map_or(now, |(saved, _)| saved);
        let mine = plan.intensity.to_bits();
        if self.fx == Some((original, mine)) && now == mine {
            return;
        }
        if fx.compare_exchange(now, mine, Relaxed, Relaxed).is_ok() {
            self.fx = Some((original, mine));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAIN: u32 = 0x54a6_9840;
    const SUNNY: u32 = 0x614a_1f91;
    const WET: Blend = Blend { prev: 17, next: -1, interp: 1.0 };
    const DRY: Blend = Blend { prev: 0, next: -1, interp: 0.0 };

    /// A weather table of 19 types laid out as the title's: the rainy base
    /// types on a preset with rain 0.75, types 17 and 18 (seasonal, kind
    /// rain) on presets without rain; the title's intensity at -1.
    struct World {
        records: [AtomicUsize; 19 * STRIDE / 8],
        wet: [AtomicU32; 7],
        dry: [AtomicU32; 7],
        kind: AtomicU32,
        fx: AtomicU32,
    }

    impl World {
        fn new() -> Self {
            Self {
                records: std::array::from_fn(|_| AtomicUsize::new(0)),
                wet: std::array::from_fn(|_| AtomicU32::new(0.75f32.to_bits())),
                dry: std::array::from_fn(|_| AtomicU32::new(0)),
                kind: AtomicU32::new(RAIN),
                fx: AtomicU32::new((-1.0f32).to_bits()),
            }
        }

        fn types(&self) -> Types {
            let types = Types::checked(self.records.as_ptr() as usize, 19, &mut Regions::new()).unwrap();
            for i in RAINY_BASES {
                types.slot(i).unwrap().store(self.wet.as_ptr() as usize, Relaxed);
            }
            for i in [17, 18] {
                self.records[(i * STRIDE + KIND_AT) / 8].store(self.kind.as_ptr() as usize, Relaxed);
                types.slot(i).unwrap().store(self.dry.as_ptr() as usize, Relaxed);
            }
            types
        }

        fn intensity(&self) -> f32 {
            f32::from_bits(self.fx.load(Relaxed))
        }
    }

    #[test]
    fn every_wet_kind_takes_a_base_type_that_rains_and_a_dry_one_none() {
        for kind in [RAIN, 0x7d71_0bf6, 0xe726_79d5, 0x995c_7f44, 0x7c1c_4a13, 0xb677_829f, 0x606d_fa69] {
            assert!(rainy_base(kind).is_some_and(|b| RAINY_BASES.contains(&b)), "{kind:#x}");
        }
        assert_eq!(rainy_base(SUNNY), None);
        // The title rains for a tropical storm by itself.
        assert_eq!(rainy_base(0x6515_d1fa), None);
    }

    #[test]
    fn it_is_wet_once_the_rain_has_held_and_dry_once_the_dry_has() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_millis(s);
        let mut w = Wet { wet: false, since: None };
        // A gust shorter than the hold, then a drop to dry, starts nothing.
        assert!(!w.step(1.0, at(0)));
        assert!(!w.step(1.0, at(2_999)));
        assert!(!w.step(0.0, at(3_000)));
        assert!(!w.step(1.0, at(4_000)));
        assert!(w.step(0.6, at(7_000)));
        // Wet: a short shelter and a light rain keep it; a long dry ends it.
        assert!(w.step(0.0, at(8_000)));
        assert!(w.step(0.02, at(30_000)));
        assert!(w.step(0.0, at(31_000)));
        assert!(w.step(f32::NAN, at(90_999)));
        assert!(!w.step(0.0, at(91_000)));
        // Below the wet mark stays dry.
        assert!(!w.step(0.05, at(200_000)));
        assert!(!w.step(0.05, at(300_000)));
    }

    #[test]
    fn a_table_out_of_bounds_or_unaligned_is_never_taken() {
        let world = World::new();
        let types = world.types();
        let mut regions = Regions::new();
        for at in [0, 1, 0x10000 - 8, usize::MAX - 7] {
            assert!(Types::checked(at, 19, &mut regions).is_none());
        }
        assert!(Types::checked(types.table, 17, &mut regions).is_none());
        assert!(Types::checked(types.table, MAX_TYPES as u32 + 1, &mut regions).is_none());
        assert!(Types::checked(types.table + 1, 19, &mut regions).is_none());
        assert!(types.record(19).is_none());
        assert!(preset_rain(usize::MAX - 3, &mut regions).is_none());
    }

    #[test]
    fn a_wet_seasonal_type_rains_from_its_base_type_and_everything_goes_back_when_dry() {
        let world = World::new();
        let types = world.types();
        let mut state = State::new();
        // Half way from the seasonal rain to a dry type: half its rain.
        state.update(Some(types), Some(Blend { next: 0, interp: 0.5, ..WET }), &world.fx);
        assert_eq!(world.intensity(), 0.375);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(types.preset(18), Some(world.dry.as_ptr() as usize));
        // Two seasonal wet types blended: both patched, the whole rain.
        state.update(Some(types), Some(Blend { next: 18, ..WET }), &world.fx);
        assert_eq!(types.preset(18), types.preset(8));
        assert_eq!(world.intensity(), 0.75);
        // Dry (or a mission): both presets and the intensity given back.
        state.update(Some(types), Some(DRY), &world.fx);
        for i in [17, 18] {
            assert_eq!(types.preset(i), Some(world.dry.as_ptr() as usize));
        }
        assert_eq!(world.intensity(), -1.0);
        state.update(Some(types), Some(WET), &world.fx);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn a_value_of_the_titles_own_is_never_overwritten() {
        let world = World::new();
        let types = world.types();
        let mut state = State::new();
        for own in [0.25f32, f32::INFINITY, f32::NAN] {
            world.fx.store(own.to_bits(), Relaxed);
            state.update(Some(types), Some(WET), &world.fx);
            assert_eq!(world.fx.load(Relaxed), own.to_bits());
        }
        world.fx.store((-1.0f32).to_bits(), Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), 0.75);
        // The title writes its own mid-rain: ours yields and is not put back.
        world.fx.store(0.1f32.to_bits(), Relaxed);
        state.update(Some(types), None, &world.fx);
        assert_eq!(world.intensity(), 0.1);
    }

    #[test]
    fn a_preset_the_title_wrote_meanwhile_is_left_alone() {
        let world = World::new();
        let types = world.types();
        let mut state = State::new();
        state.update(Some(types), Some(WET), &world.fx);
        types.slot(17).unwrap().store(0, Relaxed);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.preset(17), Some(0));
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn an_unreadable_type_or_base_never_leaves_half_a_change() {
        let world = World::new();
        let types = world.types();
        let mut state = State::new();
        let bad = usize::MAX - 3;
        for index in [12, 18] {
            types.slot(index).unwrap().store(bad, Relaxed);
            state.update(Some(types), Some(Blend { next: 18, ..WET }), &world.fx);
            assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
            assert_eq!(world.intensity(), -1.0);
            world.types();
        }
        // A base preset without finite rain: nothing patched.
        world.wet[6].store(f32::NAN.to_bits(), Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), -1.0);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
    }

    #[test]
    fn a_type_that_rains_by_itself_is_not_patched_and_the_intensity_is_capped() {
        let world = World::new();
        let types = world.types();
        world.wet[6].store(1.5f32.to_bits(), Relaxed);
        let mut state = State::new();
        state.update(Some(types), Some(Blend { prev: 8, ..WET }), &world.fx);
        assert_eq!(state.patches, [None; 2]);
        assert_eq!(world.intensity(), 1.0);
    }

    #[test]
    fn a_table_rebuilt_elsewhere_gets_nothing_put_back_into_it() {
        let a = World::new();
        let b = World::new();
        let mut state = State::new();
        let first = a.types();
        state.update(Some(first), Some(WET), &a.fx);
        let second = b.types();
        state.update(Some(second), None, &a.fx);
        // The first table keeps what it has; the second was never ours.
        assert_eq!(first.preset(17), first.preset(8));
        assert_eq!(second.preset(17), Some(b.dry.as_ptr() as usize));
        assert_eq!(a.intensity(), -1.0);
    }

    #[test]
    fn the_shown_types_follow_override_then_forced_then_the_cycle() {
        assert_eq!(blend_of(-1, -1, 3, 17, 0.25), Blend { prev: 3, next: 17, interp: 0.25 });
        assert_eq!(blend_of(-1, 36, 3, 17, 0.25), Blend { prev: 36, next: -1, interp: 0.0 });
        assert_eq!(blend_of(18, 36, 3, 17, 0.25), Blend { prev: 18, next: -1, interp: 0.0 });
    }

    #[test]
    fn found_regions_are_kept_and_a_read_only_one_does_not_answer_a_write() {
        let world = World::new();
        let types = world.types();
        let mut state = State::new();
        state.update(Some(types), Some(WET), &world.fx);
        let first = state.regions.probes;
        assert!(first >= 1);
        for _ in 0..10 {
            state.update(Some(types), Some(WET), &world.fx);
            state.update(Some(types), Some(DRY), &world.fx);
        }
        assert_eq!(state.regions.probes, first);
        let mut regions = Regions::new();
        regions.list[0] = (types.table, types.table + 0x1000, false);
        regions.len = 1;
        assert!(regions.check(types.table, 8, false));
        assert_eq!(regions.probes, 0);
        assert!(regions.check(types.table, 8, true));
        assert_eq!(regions.probes, 1);
        assert!(!regions.check(0, 4, false));
    }
}
