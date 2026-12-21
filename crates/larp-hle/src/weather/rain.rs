//! Falling rain in the seasons' wet weather, build 1.0.2.1 only:
//! `LARP_RAIN_FIX` (on by default; `0`, `off` or `false` turns it off).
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
//! - a shown wet type's own `ModAtmosphere` timecycle modifier (the hash of
//!   its name at +0x04; a clear, high-pressure one keeps a sunny sky over the
//!   rain) is swapped for its rainy base type's, and put back with the
//!   preset, also on a type whose own preset rains (only the atmosphere is
//!   changed then). `LARP_RAIN_ATMOSPHERE=0` leaves the atmospheres alone.
//! - opt-in, `LARP_RAIN_TAGS=1`: a type's `ModPrecipitation` modifier
//!   (`w_mod_precip_<percent>_<family>`, one of the record's words +0x08 to
//!   +0x20) is a floor for its rain, and picks a shower's base by its family
//!   and strength (rain from 60 % and heavy rain below 60 %: rain; 40 % rain:
//!   drizzle; heavy rain from 60 %: thunderstorm).
//!
//! Each pointer the title's globals hold is checked with `VirtualQuery`
//! before it is read; the regions found are kept until the table or the
//! atmosphere manager moves.
//!
//! Credits: the method, the offsets and the wet kinds are vodka v0.7.4's
//! `apps/larp/src/rain.rs` (GPL-3.0-or-later), after kGierek's rebase
//! (vodka #2326, first #1652) of Enlil's rain fix, after KetcappDev's Larp
//! Universal Rain Fix (MIT). The atmosphere and the precipitation tags are
//! vodka v0.9.0-rc.3's (3f8b7d785 after CUWF's #4407, 3bfdc0f48).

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
/// The record's `ModAtmosphere` modifier: the hash of its name, 0 for none.
const ATMOSPHERE_AT: usize = 0x04;
/// The record's other `Mod*` modifiers, one word each after the atmosphere.
const OTHER_MODS: std::ops::Range<usize> = 1..8;
const PRESET_AT: usize = 0x28;
const KIND_AT: usize = 0x30;
const RAIN_AT: usize = 0x18;
const FIRST_SEASONAL: usize = 17;
const MAX_TYPES: usize = 512;
const RAINY_BASES: [usize; 5] = [7, 8, 10, 11, 12];
const SHOWER_BASE: usize = 12;

/// A `ModPrecipitation` modifier's family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Dry,
    Drizzle,
    Rain,
    HeavyRain,
}

/// The `ModPrecipitation` modifiers by the hash of their name
/// (`w_mod_precip_0`, `w_mod_precip_<percent>_<family>`): family and the
/// rain the name says.
const PRECIPITATION: [(u32, Family, f32); 16] = [
    (0x03ab_85b6, Family::Dry, 0.0),
    (0xccf4_59bc, Family::Drizzle, 0.2),
    (0x342d_c4b6, Family::Drizzle, 0.4),
    (0x2c20_7b4e, Family::Drizzle, 0.6),
    (0xce5f_f86f, Family::Drizzle, 0.8),
    (0x2add_2736, Family::Drizzle, 1.0),
    (0x2f81_3006, Family::Rain, 0.2),
    (0xdab7_c79c, Family::Rain, 0.4),
    (0x7534_96ae, Family::Rain, 0.6),
    (0x341e_67d4, Family::Rain, 0.8),
    (0x2045_4440, Family::Rain, 1.0),
    (0xf959_e7d1, Family::HeavyRain, 0.2),
    (0xe45b_8e26, Family::HeavyRain, 0.4),
    (0xf10e_1333, Family::HeavyRain, 0.6),
    (0x2574_1297, Family::HeavyRain, 0.8),
    (0x60ce_51bb, Family::HeavyRain, 1.0),
];

/// The family and the rain of a `ModPrecipitation` modifier's hash.
fn precipitation(tag: u32) -> Option<(Family, f32)> {
    PRECIPITATION.iter().find(|p| p.0 == tag).map(|p| (p.1, p.2))
}

/// [`rainy_base`], a shower's by its `ModPrecipitation` tag (`tag`, when
/// [`Options::tags`] reads them): its falling rain then matches the rain the
/// tag names, which its rain sound follows.
fn rainy_base_for(kind: u32, tag: Option<u32>) -> Option<usize> {
    let base = rainy_base(kind)?;
    if base != SHOWER_BASE {
        return Some(base);
    }
    Some(match tag.and_then(precipitation) {
        Some((Family::HeavyRain, s)) if s >= 0.6 => 10,
        Some((Family::HeavyRain, _)) => 8,
        Some((Family::Rain, s)) if s >= 0.6 => 8,
        Some((Family::Rain, s)) if s >= 0.4 => 7,
        _ => base,
    })
}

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

/// `LARP_RAIN_FIX`: on unless it says 0, off or false (vodka v0.9.0-rc.3
/// 6cbc42c89 turned the fix on by default).
pub(super) fn wanted() -> bool {
    default_on(std::env::var("LARP_RAIN_FIX").ok().as_deref())
}

/// A switch on by default: off only for 0, off or false, any case.
fn default_on(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false"))
}

/// A switch off by default: on for 1, on, true or yes, any case.
fn opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// What the fix changes besides the presets and the falling rain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Options {
    /// A shown wet type's `ModAtmosphere` becomes its base type's
    /// (`LARP_RAIN_ATMOSPHERE`, on by default).
    atmosphere: bool,
    /// The `ModPrecipitation` tags pick a shower's base and floor the rain
    /// (`LARP_RAIN_TAGS=1`, off by default).
    tags: bool,
}

impl Options {
    const DEFAULT: Self = Self { atmosphere: true, tags: false };

    fn from_env() -> Self {
        Self {
            atmosphere: default_on(std::env::var("LARP_RAIN_ATMOSPHERE").ok().as_deref()),
            tags: opt_in(std::env::var("LARP_RAIN_TAGS").ok().as_deref()),
        }
    }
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
    let options = Options::from_env();
    if let Ok(mut state) = STATE.lock() {
        state.options = options;
    }
    BASE.store(base, Relaxed);
    ENABLED.store(true, Relaxed);
    tracing::info!(
        atmosphere = options.atmosphere,
        tags = options.tags,
        "rain fix: on for build 1.0.2.1 (the seasons' wet weather takes its base type's rain; missions and cutscenes keep theirs); LARP_RAIN_FIX=0 turns it off, LARP_RAIN_ATMOSPHERE=0 leaves the wet types' atmosphere alone, LARP_RAIN_TAGS=1 reads their precipitation tags"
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
                            let preset = if p.replacement == p.original {
                                format!("own preset rain {had}")
                            } else {
                                format!("preset rain {had} -> type {}'s", base_of(p.kind, p.tag))
                            };
                            let atmosphere = if p.original_atmosphere == p.replacement_atmosphere {
                                String::new()
                            } else {
                                format!(", atmosphere {:#010x} -> {:#010x}", p.original_atmosphere, p.replacement_atmosphere)
                            };
                            let tag = if p.tag == 0 { String::new() } else { format!(", precipitation tag {:#010x}", p.tag) };
                            format!("type {} (kind {:#x}): {preset}{atmosphere}{tag}", p.index, p.kind)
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
    // The rainy base types and every wet type: their atmosphere and
    // precipitation tag, which `LARP_RAIN_ATMOSPHERE` and `LARP_RAIN_TAGS`
    // act on.
    let wet: Vec<String> = (0..types.count)
        .filter_map(|index| {
            let kind = types.kind(index, regions)?;
            (RAINY_BASES.contains(&index) || (index >= FIRST_SEASONAL && rainy_base(kind).is_some())).then(|| {
                let atmosphere = types.atmosphere(index).unwrap_or(0);
                let tag = types.precipitation_tag(index).map_or_else(|| "none".to_owned(), |t| format!("{t:#010x}"));
                format!("#{index} ({kind:#x}) atmosphere {atmosphere:#010x} tag {tag}")
            })
        })
        .collect();
    tracing::info!("rain fix: wet and rainy base types' atmosphere and precipitation tag: {}", wet.join(", "));
}

/// The base type a patch of `kind` took its preset from (`tag`: its
/// precipitation tag read, 0 for none).
fn base_of(kind: u32, tag: u32) -> usize {
    rainy_base_for(kind, (tag != 0).then_some(tag)).unwrap_or(0)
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

/// A type's preset pointer we changed: from `original` to `replacement`
/// (the same when only its atmosphere changes), and its atmosphere: from
/// `original_atmosphere` to `replacement_atmosphere` (the same when it is
/// left alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Patch {
    index: usize,
    kind: u32,
    original: usize,
    replacement: usize,
    original_atmosphere: u32,
    replacement_atmosphere: u32,
    /// The type's precipitation tag that was read (0: none or not read).
    tag: u32,
}

impl Patch {
    fn moves_atmosphere(&self) -> bool {
        self.original_atmosphere != self.replacement_atmosphere
    }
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

    fn atmosphere_slot(&self, index: usize) -> Option<&AtomicU32> {
        let record = self.record(index)?;
        // SAFETY: an aligned word of a record of the table checked for
        // reading and writing; the reference does not outlive this look.
        Some(unsafe { AtomicU32::from_ptr((record + ATMOSPHERE_AT) as *mut u32) })
    }

    fn atmosphere(&self, index: usize) -> Option<u32> {
        Some(self.atmosphere_slot(index)?.load(Relaxed))
    }

    /// The first of the record's `Mod*` words after the atmosphere that is a
    /// `ModPrecipitation` tag (the atmosphere's own word, which this fix may
    /// change, is never read as one).
    fn precipitation_tag(&self, index: usize) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: aligned words of a record of the checked table.
        OTHER_MODS.map(|i| unsafe { word(record + ATMOSPHERE_AT + i * 4) }).find(|&w| precipitation(w).is_some())
    }

    fn restore(&self, patch: Patch, regions: &mut Regions) {
        // A load can rebuild the table in place: only our own pointer, on the
        // same kind, back to a preset still readable.
        if self.kind(patch.index, regions) != Some(patch.kind) {
            return;
        }
        let Some(slot) = self.slot(patch.index) else { return };
        let preset = slot.load(Relaxed);
        if patch.original != patch.replacement && preset == patch.replacement && preset_rain(patch.original, regions).is_some() {
            let _ = slot.compare_exchange(patch.replacement, patch.original, Relaxed, Relaxed);
        }
        // The atmosphere goes back on its own, also when the title already put
        // the preset back, never into a record that holds another preset now.
        if patch.moves_atmosphere()
            && (preset == patch.replacement || preset == patch.original)
            && let Some(atmosphere) = self.atmosphere_slot(patch.index)
        {
            let _ = atmosphere.compare_exchange(patch.replacement_atmosphere, patch.original_atmosphere, Relaxed, Relaxed);
        }
    }

    /// One shown type: its rain, and the patch it needs (none for a dry
    /// kind, or one that rains by itself with nothing else to change). None:
    /// not readable now, or a wet kind with nothing to take its rain from.
    fn sample(&self, index: usize, old: &[Option<Patch>; 2], regions: &mut Regions, options: Options) -> Option<(f32, Option<Patch>)> {
        let current = self.preset(index)?;
        let kind = self.kind(index, regions)?;
        let rain = preset_rain(current, regions)?;
        let tag = if options.tags { self.precipitation_tag(index) } else { None };
        let Some(base) = rainy_base_for(kind, tag) else { return Some((rain, None)) };
        // The title can put back only the preset in the middle of a blend:
        // ours still while our atmosphere stands in the record.
        let ours = old.iter().flatten().find(|p| {
            p.index == index
                && p.kind == kind
                && (p.replacement == current
                    || (options.atmosphere
                        && p.moves_atmosphere()
                        && p.original == current
                        && self.atmosphere(index) == Some(p.replacement_atmosphere)))
        });
        let original = ours.map_or(current, |p| p.original);
        let original_rain = if original == current { rain } else { preset_rain(original, regions)? };
        let floor = |amount: f32| tag.and_then(precipitation).map_or(amount, |(_, s)| amount.max(s));
        let (replacement, amount) = if original_rain > 0.0 {
            if !options.atmosphere {
                // Rains by itself: nothing to change; ours whose own preset
                // rains again is let go.
                return ours.is_none().then(|| (floor(rain), None));
            }
            // Its own preset rains: kept, only the atmosphere follows.
            (original, original_rain)
        } else {
            let replacement = self.preset(base)?;
            (replacement, if replacement == current { rain } else { preset_rain(replacement, regions)? })
        };
        // The tag's rain is a floor: it never lowers the preset's.
        let amount = floor(amount);
        if amount <= 0.0 {
            return None;
        }
        let (original_atmosphere, replacement_atmosphere) = if options.atmosphere {
            let own = match ours {
                Some(p) => p.original_atmosphere,
                None => self.atmosphere(index)?,
            };
            (own, self.atmosphere(base)?)
        } else {
            (0, 0)
        };
        if replacement == original && replacement_atmosphere == original_atmosphere {
            return Some((amount, None));
        }
        let tag = tag.unwrap_or(0);
        Some((amount, Some(Patch { index, kind, original, replacement, original_atmosphere, replacement_atmosphere, tag })))
    }

    /// Both shown types worked out before either is changed: a table being
    /// built is left for the next look, never half changed.
    fn plan(&self, blend: Blend, old: &[Option<Patch>; 2], regions: &mut Regions, options: Options) -> Option<Plan> {
        let (prev, a) = self.sample(usize::try_from(blend.prev).ok()?, old, regions, options)?;
        let (next, b) = if blend.next == -1 || blend.next == blend.prev {
            (prev, None)
        } else {
            self.sample(usize::try_from(blend.next).ok()?, old, regions, options)?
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
    options: Options,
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
            options: Options::DEFAULT,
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
        let options = self.options;
        let plan = blend.and_then(|b| types.plan(b, &self.patches, &mut self.regions, options));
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
            let preset_ours = slot.load(Relaxed) == patch.replacement;
            let atmosphere = if patch.moves_atmosphere() { types.atmosphere_slot(patch.index) } else { None };
            let atmosphere_ours = atmosphere.is_none_or(|a| a.load(Relaxed) == patch.replacement_atmosphere);
            if self.patches.contains(&Some(patch)) && preset_ours && atmosphere_ours {
                continue;
            }
            let wrote_preset = !preset_ours && slot.compare_exchange(patch.original, patch.replacement, Relaxed, Relaxed).is_ok();
            let preset_failed = !preset_ours && !wrote_preset;
            let atmosphere_failed = !preset_failed
                && !atmosphere_ours
                && atmosphere.is_some_and(|a| {
                    a.compare_exchange(patch.original_atmosphere, patch.replacement_atmosphere, Relaxed, Relaxed).is_err()
                });
            if preset_failed || atmosphere_failed {
                // The title wrote it meanwhile: back out of ours only.
                if wrote_preset {
                    let _ = slot.compare_exchange(patch.replacement, patch.original, Relaxed, Relaxed);
                }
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

    const SHOWER: u32 = 0xe726_79d5;
    /// `joaat("w_mod_atmos_hipr")`, a clear sky's atmosphere.
    const CLEAR: u32 = 0x11b4_94d3;
    /// The rain base type's atmosphere in these tests.
    const RAINY: u32 = 0x42;

    fn set_word(types: Types, index: usize, offset: usize, value: u32) {
        // SAFETY: an aligned word of the test's own table.
        unsafe { AtomicU32::from_ptr((types.record(index).unwrap() + offset) as *mut u32) }.store(value, Relaxed);
    }

    /// The title's name hash (Jenkins one-at-a-time over the lower-cased name).
    fn joaat(name: &str) -> u32 {
        let mut h = 0u32;
        for b in name.bytes() {
            h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
            h = h.wrapping_add(h << 10);
            h ^= h >> 6;
        }
        h = h.wrapping_add(h << 3);
        h ^= h >> 11;
        h.wrapping_add(h << 15)
    }

    #[test]
    fn the_fix_is_on_unless_told_off_and_the_tags_only_when_asked() {
        assert!(default_on(None));
        for v in ["", "1", "on", "true", " On ", "yes", "unknown"] {
            assert!(default_on(Some(v)), "{v:?}");
        }
        for v in ["0", "off", "false", " 0 ", " OFF ", " FaLsE "] {
            assert!(!default_on(Some(v)), "{v:?}");
        }
        assert!(!opt_in(None));
        for v in ["1", " on ", "TRUE", "yes"] {
            assert!(opt_in(Some(v)), "{v:?}");
        }
        for v in ["", "0", "off", "2"] {
            assert!(!opt_in(Some(v)), "{v:?}");
        }
    }

    #[test]
    fn the_precipitation_tags_are_their_names_hashes() {
        // Kind hashes of this file are the same function's.
        assert_eq!(joaat("rain"), RAIN);
        assert_eq!(joaat("shower"), SHOWER);
        assert_eq!(joaat("w_mod_atmos_hipr"), CLEAR);
        assert_eq!(joaat("w_mod_precip_0"), PRECIPITATION[0].0);
        for &(hash, family, rain) in &PRECIPITATION[1..] {
            let family = match family {
                Family::Drizzle => "drizzle",
                Family::Rain => "rain",
                Family::HeavyRain => "heavyrain",
                Family::Dry => unreachable!(),
            };
            let name = format!("w_mod_precip_{}_{family}", (rain * 100.0).round() as u32);
            assert_eq!(joaat(&name), hash, "{name}");
        }
    }

    #[test]
    fn a_shower_takes_the_base_its_tag_names_and_other_kinds_keep_theirs() {
        let tag = |name: &str| Some(joaat(name));
        assert_eq!(rainy_base_for(SHOWER, None), Some(12));
        assert_eq!(rainy_base_for(SHOWER, tag("w_mod_precip_100_rain")), Some(8));
        assert_eq!(rainy_base_for(SHOWER, tag("w_mod_precip_60_rain")), Some(8));
        assert_eq!(rainy_base_for(SHOWER, tag("w_mod_precip_40_rain")), Some(7));
        assert_eq!(rainy_base_for(SHOWER, tag("w_mod_precip_20_rain")), Some(12));
        assert_eq!(rainy_base_for(SHOWER, tag("w_mod_precip_60_heavyrain")), Some(10));
        assert_eq!(rainy_base_for(SHOWER, tag("w_mod_precip_40_heavyrain")), Some(8));
        assert_eq!(rainy_base_for(SHOWER, tag("w_mod_precip_100_drizzle")), Some(12));
        assert_eq!(rainy_base_for(SHOWER, Some(0x1234)), Some(12));
        // Not a shower: its base whatever the tag.
        assert_eq!(rainy_base_for(RAIN, tag("w_mod_precip_100_heavyrain")), Some(8));
        assert_eq!(rainy_base_for(SUNNY, tag("w_mod_precip_100_rain")), None);
    }

    #[test]
    fn a_wet_type_takes_its_base_types_atmosphere_and_gets_its_own_back() {
        let world = World::new();
        let types = world.types();
        set_word(types, 17, ATMOSPHERE_AT, CLEAR);
        set_word(types, 8, ATMOSPHERE_AT, RAINY);
        let mut state = State::new();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(types.atmosphere(17), Some(RAINY));
        assert_eq!(world.intensity(), 0.75);
        // The title puts its own atmosphere back: taken again next look.
        set_word(types, 17, ATMOSPHERE_AT, CLEAR);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.atmosphere(17), Some(RAINY));
        state.update(Some(types), Some(DRY), &world.fx);
        assert_eq!(types.atmosphere(17), Some(CLEAR));
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(world.intensity(), -1.0);
        // A third value the title wrote is left alone, and everything let go.
        state.update(Some(types), Some(WET), &world.fx);
        set_word(types, 17, ATMOSPHERE_AT, 0x1234_5678);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.atmosphere(17), Some(0x1234_5678));
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn a_type_whose_own_preset_rains_gets_only_the_atmosphere() {
        let world = World::new();
        let types = world.types();
        let wet = world.wet.as_ptr() as usize;
        types.slot(17).unwrap().store(wet, Relaxed);
        set_word(types, 17, ATMOSPHERE_AT, CLEAR);
        set_word(types, 8, ATMOSPHERE_AT, RAINY);
        let mut state = State::new();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), Some(wet));
        assert_eq!(types.atmosphere(17), Some(RAINY));
        assert_eq!(world.intensity(), 0.75);
        state.update(Some(types), Some(DRY), &world.fx);
        assert_eq!(types.atmosphere(17), Some(CLEAR));
        assert_eq!(types.preset(17), Some(wet));
        // The same atmosphere as its base: nothing to change, the rain driven.
        set_word(types, 17, ATMOSPHERE_AT, RAINY);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(state.patches, [None; 2]);
        assert_eq!(world.intensity(), 0.75);
    }

    #[test]
    fn a_borrowed_preset_whose_own_starts_raining_keeps_only_the_atmosphere() {
        let world = World::new();
        let types = world.types();
        set_word(types, 17, ATMOSPHERE_AT, CLEAR);
        set_word(types, 8, ATMOSPHERE_AT, RAINY);
        let mut state = State::new();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        world.dry[RAIN_AT / 4].store(0.5f32.to_bits(), Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(types.atmosphere(17), Some(RAINY));
        assert_eq!(world.intensity(), 0.5);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.atmosphere(17), Some(CLEAR));
    }

    #[test]
    fn the_rainy_atmosphere_stays_when_the_title_puts_back_only_the_preset() {
        let world = World::new();
        let types = world.types();
        let dry = world.dry.as_ptr() as usize;
        set_word(types, 17, ATMOSPHERE_AT, CLEAR);
        set_word(types, 8, ATMOSPHERE_AT, RAINY);
        let mut state = State::new();
        state.update(Some(types), Some(WET), &world.fx);
        types.slot(17).unwrap().store(dry, Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(types.atmosphere(17), Some(RAINY));
        assert_eq!(world.intensity(), 0.75);
        state.update(Some(types), Some(DRY), &world.fx);
        assert_eq!(types.preset(17), Some(dry));
        assert_eq!(types.atmosphere(17), Some(CLEAR));
        // Put back by the title while dry follows: the atmosphere goes back too.
        state.update(Some(types), Some(WET), &world.fx);
        types.slot(17).unwrap().store(dry, Relaxed);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.atmosphere(17), Some(CLEAR));
        // A record holding another preset keeps the atmosphere it has.
        state.update(Some(types), Some(WET), &world.fx);
        let other = world.wet.as_ptr() as usize + 4;
        types.slot(17).unwrap().store(other, Relaxed);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.atmosphere(17), Some(RAINY));
        assert_eq!(types.preset(17), Some(other));
    }

    #[test]
    fn with_the_atmosphere_off_nothing_but_the_preset_and_the_rain_change() {
        let world = World::new();
        let types = world.types();
        let wet = world.wet.as_ptr() as usize;
        set_word(types, 17, ATMOSPHERE_AT, CLEAR);
        set_word(types, 8, ATMOSPHERE_AT, RAINY);
        let mut state = State::new();
        state.options.atmosphere = false;
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(types.atmosphere(17), Some(CLEAR));
        assert_eq!(world.intensity(), 0.75);
        state.update(Some(types), Some(DRY), &world.fx);
        // A type that rains by itself: no patch.
        types.slot(17).unwrap().store(wet, Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(state.patches, [None; 2]);
        assert_eq!(types.atmosphere(17), Some(CLEAR));
        assert_eq!(world.intensity(), 0.75);
    }

    #[test]
    fn a_precipitation_tag_floors_the_rain_only_when_the_tags_are_read() {
        let world = World::new();
        let types = world.types();
        // 100 % rain in the record's second Mod* word.
        set_word(types, 17, ATMOSPHERE_AT + 4, joaat("w_mod_precip_100_rain"));
        let mut state = State::new();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), 0.75);
        state.options.tags = true;
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), 1.0);
        assert_eq!(state.patches[0].map(|p| p.tag), Some(joaat("w_mod_precip_100_rain")));
        // 20 % asks for less than the preset's 0.75: the preset's stays.
        set_word(types, 17, ATMOSPHERE_AT + 4, joaat("w_mod_precip_20_rain"));
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), 0.75);
        // A tag in the atmosphere's word is not read as one.
        set_word(types, 17, ATMOSPHERE_AT + 4, 0);
        set_word(types, 18, ATMOSPHERE_AT, joaat("w_mod_precip_100_rain"));
        assert_eq!(types.precipitation_tag(18), None);
        state.update(Some(types), None, &world.fx);
        assert_eq!(world.intensity(), -1.0);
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
