//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

pub(crate) mod placeline;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::RayReconstruction
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a sixteenth of
    /// it, at least [`MARGIN_LEAST`].
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 16).max(MARGIN_LEAST))
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the bytes of the streamed textures' heaps then.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    placed: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0, placed: 0 });

/// Looks at the system taken since the start ([`refresh_look`]), apart
/// from [`LOOKS`], which the log line resets.
static SAMPLE: AtomicU64 = AtomicU64::new(0);

/// The number of the last look at the system: tells a newer one apart with
/// no lock (`crate::mips` `Store::trim`, at every kept texture). vodka
/// v0.9.0-rc.3 7b6aca298.
pub(crate) fn sample_id() -> u64 {
    SAMPLE.load(Relaxed)
}

/// [`figures`] with the number of the look that gave them, read together
/// under the look's lock (a look this call takes included).
pub(crate) fn sampled_figures() -> (u64, Option<Figures>) {
    let Some(host) = crate::host::host_if_initialized() else {
        return (sample_id(), None);
    };
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(host, &mut l);
    (sample_id(), l.figures)
}

/// Figures that give a budget to go by: none where the system reports a
/// budget of zero (vodka v0.9.0-rc.3 7b6aca298, for the kept textures).
pub(crate) fn pressure_figures(card: Option<Figures>) -> Option<Figures> {
    card.filter(|f| f.budget != 0)
}

/// The figures of this frame, the streamed textures' heaps' bytes at the
/// look that gave them, and the copies [`may_place`] admitted since that
/// look; the system is asked at the first call of a frame (and after
/// [`HELD`] where none begins). `None`: the system reports none, or no host
/// is made yet (the frame line's telemetry asks too, and must not make one).
fn look() -> (Option<Figures>, u64, u64) {
    // Before the look is kept: a later caller with a host gets its own.
    let Some(host) = crate::host::host_if_initialized() else {
        return (None, 0, 0);
    };
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(host, &mut l);
    (l.figures, l.heaps, l.placed)
}

/// The look of this frame in `l`, asked of the system again where it is
/// older ([`look`]).
fn refresh_look(host: &crate::host::Host, l: &mut Look) {
    let frame = crate::frame::current();
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return;
    }
    let asked = ASKED.load(Relaxed);
    l.figures = host.video_memory().map(|[system, used, ..]| Figures {
        budget: if asked == 0 { system } else { system.min(asked) },
        system,
        used,
    });
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.placed = 0;
    (l.frame, l.at) = (frame, Some(Instant::now()));
    SAMPLE.fetch_add(1, Relaxed);
    add(LOOKS, 1);
    if over_target(l.figures) {
        add(LOOKS_OVER, 1);
    }
}

/// Whether a look counts as over the target ([`LOOKS_OVER`]): a budget of
/// zero gives no pressure signal, so it is not counted (vodka v0.9.0-rc.3
/// 19c68e65a).
fn over_target(card: Option<Figures>) -> bool {
    pressure_figures(card).is_some_and(|f| f.used > f.target())
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// Last available sample for logging. Calling look here could refresh the
/// budget and reset the allocation counters just to produce a report.
pub(crate) fn last_figures() -> Option<Figures> {
    LOOK.try_lock().ok()?.figures
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// what those heaps grew by and the copies [`may_place`] admitted since
/// the frame's look, stays at or under the target. With no figures, they
/// may. (vodka v0.9.0-rc.3 19c68e65a: the copies of a load made between two
/// looks were not counted, so a heap could be made into room they took.)
pub(crate) fn may_grow(bytes: u64) -> bool {
    may_grow_after(look(), crate::texheap::bytes().map(|[heaps, _]| heaps), bytes)
}

/// [`may_grow`] given the look (figures, the heaps' bytes at it, the copies
/// admitted since) and the heaps' bytes now. A budget of zero is no budget
/// ([`pressure_figures`]): the heaps may grow, as with no figures.
fn may_grow_after((figures, at_look, placed): (Option<Figures>, u64, u64), heaps: Option<u64>, bytes: u64) -> bool {
    let Some(f) = pressure_figures(figures) else { return true };
    let grown = heaps.map_or(0, |heaps| heaps.saturating_sub(at_look));
    fits_growth(f.target(), f.used, placed, grown, bytes)
}

/// Whether `used + placed + grown + bytes` stays at or under `target`, with
/// no sum wrapping.
fn fits_growth(target: u64, used: u64, placed: u64, grown: u64, bytes: u64) -> bool {
    u128::from(used) + u128::from(placed) + u128::from(grown) + u128::from(bytes) <= u128::from(target)
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under four fifths of the budget. Copies are made as the world loads,
/// before its textures and targets are on the card: the fifth is theirs.
/// With no figures, or a budget of zero, it may. What was allowed since the
/// frame's look is counted with the use: a load makes many copies between
/// two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(host) = crate::host::host_if_initialized() else { return true };
    // The look and what was allowed since are one lock's: two copies made
    // at once cannot both take the last room (vodka 64253c86).
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(host, &mut look);
    admit_copy(&mut look, bytes)
}

/// [`may_place`] given the frame's look: whether `bytes` fit the room left
/// since it, counted with it where they do. A budget of zero is no budget
/// ([`pressure_figures`]): the copy may, as with no figures, and is not
/// counted.
fn admit_copy(look: &mut Look, bytes: u64) -> bool {
    let Some(f) = pressure_figures(look.figures) else { return true };
    if bytes > placement_room_since(f, look.placed) {
        return false;
    }
    look.placed += bytes;
    true
}

fn placement_room_since(f: Figures, placed: u64) -> u64 {
    (f.budget / 10 * 8).saturating_sub(f.used.saturating_add(placed))
}

/// The bytes [`may_place`] would still allow this frame (`placeline`).
fn placement_room() -> u64 {
    let Some(host) = crate::host::host_if_initialized() else { return 0 };
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(host, &mut look);
    look.figures.map_or(0, |f| placement_room_since(f, look.placed))
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first usable figures, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| cached_tight_budget(&BY_BUDGET, figures))
}

/// Whether the card's budget is under [`SHARE_UNDER`] (e.g. 8 GB GPUs),
/// independent of `LARP_ALIAS_SHARE`: used to pick smaller streamed-texture
/// pool blocks to curb heap slack and WDDM paging near the VRAM budget.
pub(crate) fn tight_budget() -> bool {
    static TIGHT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cached_tight_budget(&TIGHT, figures)
}

/// Whether the first usable budget `sample` gives is under
/// [`SHARE_UNDER`], kept in `cache` for the run. A sample with a budget of
/// 0 (none known yet) says nothing and is not kept: false until one is
/// known. From vodka v0.8.0 25f7ef926 (its host-only upstream ports).
fn cached_tight_budget(cache: &std::sync::OnceLock<bool>, sample: impl FnOnce() -> Option<Figures>) -> bool {
    match cache.get() {
        Some(&tight) => tight,
        None => sample()
            .filter(|f| f.budget != 0)
            .is_some_and(|f| *cache.get_or_init(|| f.budget < SHARE_UNDER)),
    }
}

/// Whether the small host copies are packed into heaps they share
/// (`crate::copyheaps`): on an AMD card whose budget is under
/// [`SHARE_UNDER`], on Windows ([`packs_on`]), where a committed buffer of
/// 64 KiB takes 256 KiB. Packing saves memory and nothing else, so other
/// cards make each copy committed. `LARP_PACK_COPIES=1` or `0` says it for
/// the run, whatever the card.
pub(crate) fn pack_copies() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_PACK_COPIES").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first figures there are, and then for the run, as
    // [`share_pool`].
    static BY_CARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_CARD.get() {
        Some(&pack) => pack,
        None => figures().is_some_and(|f| {
            *BY_CARD.get_or_init(|| {
                packs_on(crate::host::host().is_some_and(|h| h.is_amd()), crate::host::on_wine(), f.budget)
            })
        }),
    })
}

/// [`pack_copies`]' rule by the card: an AMD card's, with a budget under
/// [`SHARE_UNDER`], on Windows' own driver. Under Wine the calls go to
/// vkd3d-proton, whose small committed buffers were not measured, so there
/// each copy stays committed (`LARP_PACK_COPIES=1` still packs them).
fn packs_on(amd: bool, wine: bool, budget: u64) -> bool {
    amd && !wine && budget < SHARE_UNDER
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        format!(
            "; the streamed textures' heaps: {blocks} blocks ({} MB pooled), {} MB in heaps of one texture",
            mb(pooled),
            mb(all.saturating_sub(pooled))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::{Figures, Look, admit_copy, cached_tight_budget, fits_growth, may_grow_after, over_target, packs_on};

    const MIB: u64 = 1 << 20;

    #[test]
    fn growth_counts_the_copies_admitted_since_the_look_and_never_wraps() {
        // 70 used + 10 placed + 15 grown + 5 asked = 100: at the target.
        assert!(fits_growth(100, 70, 10, 15, 5));
        assert!(!fits_growth(100, 70, 10, 15, 6));
        // The same ask without the copies fits.
        assert!(fits_growth(100, 70, 0, 15, 6));
        assert!(!fits_growth(u64::MAX, u64::MAX, 1, 0, 1));
    }

    #[test]
    fn heap_growth_counts_copies_admitted_since_the_look() {
        // A budget of 8 GiB: the target is 8192 - 8192 / 16 = 7680 MiB, so
        // with 6144 MiB used the room is 1536 MiB.
        let f = Figures { budget: 8192 * MIB, system: 8192 * MIB, used: 6144 * MIB };
        let at_look = 1024 * MIB;
        // The heaps grew by 64 MiB since the look: 1472 MiB are left.
        let heaps = Some(at_look + 64 * MIB);
        assert!(may_grow_after((Some(f), at_look, 0), heaps, 1472 * MIB));
        assert!(!may_grow_after((Some(f), at_look, 0), heaps, 1473 * MIB));
        // One MiB of copies admitted since the look takes one MiB of it.
        assert!(!may_grow_after((Some(f), at_look, MIB), heaps, 1472 * MIB));
        assert!(may_grow_after((Some(f), at_look, MIB), heaps, 1471 * MIB));
        // No figures: the system reports none, so the heaps may grow.
        assert!(may_grow_after((None, at_look, u64::MAX), heaps, u64::MAX));
    }

    #[test]
    fn a_zero_budget_bounds_neither_heap_growth_nor_card_copies() {
        // A zero budget would make a target of zero: every heap and every
        // card copy refused. It is no budget, as no figures.
        let zero = Figures { budget: 0, system: 0, used: 4096 * MIB };
        assert!(may_grow_after((Some(zero), 0, 0), Some(64 * MIB), MIB));
        let mut look = Look { frame: 0, at: None, figures: Some(zero), heaps: 0, placed: 0 };
        assert!(admit_copy(&mut look, 64 * MIB));
        // Not counted: nothing goes by it.
        assert_eq!(look.placed, 0);
        // A budget of 8 GiB with 6144 MiB used: four fifths of the budget
        // is 6871947672 bytes (8 GiB / 10, rounded down, times 8), so the
        // room is 429496728 bytes, about 409.6 MiB.
        let f = Figures { budget: 8192 * MIB, system: 8192 * MIB, used: 6144 * MIB };
        let room = (8192 * MIB / 10 * 8) - 6144 * MIB;
        look.figures = Some(f);
        assert!(admit_copy(&mut look, room - MIB));
        assert_eq!(look.placed, room - MIB);
        assert!(!admit_copy(&mut look, MIB + 1));
        assert!(admit_copy(&mut look, MIB));
        assert_eq!(look.placed, room);
    }

    #[test]
    fn a_look_with_a_zero_budget_is_not_counted_over_the_target() {
        assert!(!over_target(Some(Figures { budget: 0, system: 0, used: 4096 * MIB })));
        assert!(!over_target(None));
        // A budget of 8 GiB: the target is 7680 MiB; at it is not over.
        let f = Figures { budget: 8192 * MIB, system: 8192 * MIB, used: 7680 * MIB };
        assert!(!over_target(Some(f)));
        assert!(over_target(Some(Figures { used: 7680 * MIB + 1, ..f })));
    }

    #[test]
    fn only_the_first_known_budget_is_kept() {
        const GIB: u64 = 1 << 30;
        let roomy = Figures { budget: 14 * GIB, system: 14 * GIB, used: 4 * GIB };
        let unknown = Figures { budget: 0, system: 0, ..roomy };
        let tight = Figures { budget: 7 * GIB, system: 7 * GIB, ..roomy };
        for (first, expected) in [(roomy, false), (tight, true)] {
            let cache = std::sync::OnceLock::new();
            assert!(!cached_tight_budget(&cache, || None));
            // A budget of 0 was kept as tight (0 < 10 GiB) for the run before.
            assert!(!cached_tight_budget(&cache, || Some(unknown)));
            assert_eq!(cache.get(), None);
            assert_eq!(cached_tight_budget(&cache, || Some(first)), expected);
            assert_eq!(cached_tight_budget(&cache, || panic!("a known budget is kept")), expected);
        }
    }

    #[test]
    fn copies_are_packed_only_on_an_amd_card_short_of_memory() {
        let gb = |n: u64| n << 30;
        // An 8 GB AMD card (a budget of about 6.5 to 7.4 GB): packed.
        assert!(packs_on(true, false, gb(6) + (512 << 20)));
        assert!(packs_on(true, false, gb(10) - 1));
        // A larger AMD card, and any other vendor's: as before.
        assert!(!packs_on(true, false, gb(10)));
        assert!(!packs_on(true, false, gb(15)));
        assert!(!packs_on(false, false, gb(6)));
        assert!(!packs_on(false, false, gb(23)));
    }

    #[test]
    fn copies_are_not_packed_by_default_under_wine() {
        let gb = |n: u64| n << 30;
        // The same 8 GB AMD card under vkd3d-proton: not measured there, so
        // as before.
        assert!(!packs_on(true, true, gb(6) + (512 << 20)));
        assert!(!packs_on(true, true, gb(10) - 1));
        assert!(!packs_on(false, true, gb(6)));
    }
}
