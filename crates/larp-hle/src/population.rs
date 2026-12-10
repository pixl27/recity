//! Pedestrian and traffic density, game build 1.0.2.1 only: the settings'
//! `pedestrian_density` and `traffic_density` rows (`LARP_PEDESTRIAN_DENSITY`,
//! `LARP_TRAFFIC_DENSITY`). Ported from vodka (225e47f8; G4-1 of the vodka
//! 0.5.1 inventory), placed and checked our way.
//!
//! What is known, and what is not. vodka detours five functions of the
//! title that each return a f32 in xmm0, and multiplies what they return;
//! four of them are hooked here. vodka's names and comments say what they
//! are: the pedestrians' ambient and scenario densities (`CPedPopulation`)
//! and the vehicles' road and parked densities (`CVehiclePopulation`). Its
//! commit cites "larpcity #2563", of which neither tree has a trace, and
//! nothing says how the addresses were found. An independent review read
//! the executable (read-only, 11/12; `larp_game::hooks::Population`): each
//! of the four is a leaf that starts by loading a f32 global, the one
//! instruction its detour moves. vodka's fifth, the desired count of active
//! pedestrians, is left out: it ends with a floor the title puts under that
//! count in some state, which a multiplication on return would cut too.
//!
//! Checked before anything is written: the image is the build the table
//! names (its BLAKE3, `larp_game::hooks::hooks`), and every entry lies inside
//! the image (its size as its mapped headers give it) and starts with the
//! bytes the table gives, the displacement of its load included, so the
//! global each reads is checked too. Not known: whether these are the
//! title's only density inputs, and whether missions or scripts spawn
//! through them; pedestrians go down to a quarter only
//! (`larp_game::settings::PEDESTRIAN_DENSITY_LEAST`), since a scene may count
//! on one. Not tried in game here; the gain is not measured.
//!
//! Nothing at default: with both options at 100% (their default) no hook is
//! placed and no byte of the title is read or written. A density below 100%
//! at start places its group's hooks, after all four entries are compared:
//! one difference anywhere and nothing is placed, with one WARN line, and
//! the option is ignored for the run. A group is all or nothing: when one of
//! its detours cannot be placed, the ones placed before it are taken back
//! out. From then on the group's value changes at once (the thunks read it
//! at every call), back to 100% included, which multiplies by exactly 1. A
//! group not asked for at start stays unhooked until a start asks for it.
//!
//! The thunk, one per function: `sub rsp, 28h; call [original]; vmulss
//! xmm0, xmm0, [scale]; add rsp, 28h; ret`, with unwind data (a stack walk
//! from inside the original passes through it). rcx, rdx, r8, r9 and xmm0
//! to xmm3 reach the original as the title set them and it gets shadow
//! space of its own, so it is right for a function of at most four register
//! arguments; the leaves compute from globals, as the review read them.

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicUsize, Ordering::Relaxed};

use larp_game::hooks::{Function, Population};

/// The two groups of functions, one option each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Pedestrians,
    Traffic,
}

impl Group {
    const ALL: [Group; 2] = [Group::Pedestrians, Group::Traffic];

    fn index(self) -> usize {
        self as usize
    }

    fn name(self) -> &'static str {
        match self {
            Group::Pedestrians => "pedestrian density",
            Group::Traffic => "traffic density",
        }
    }

    /// What the thunks of the group multiply by.
    fn scale(self) -> &'static AtomicU32 {
        match self {
            Group::Pedestrians => &PEDESTRIAN_SCALE,
            Group::Traffic => &TRAFFIC_SCALE,
        }
    }

    /// The least part of the title's own number the group is taken down to:
    /// a quarter for pedestrians (`larp_game::settings`), none for vehicles.
    fn least(self) -> f64 {
        match self {
            Group::Pedestrians => larp_game::settings::PEDESTRIAN_DENSITY_LEAST,
            Group::Traffic => 0.0,
        }
    }
}

/// 1.0 as f32 bits: the title's own number.
const ONE: u32 = 1.0f32.to_bits();

/// The part each group's option asks for, as f32 bits (1.0 = the title's
/// own number, the default).
static ASKED: [AtomicU32; 2] = [const { AtomicU32::new(ONE) }; 2];
/// What the thunks multiply by: what is asked once the group's hooks are
/// all placed, 1.0 until then (a hook placed alone changes nothing).
static PEDESTRIAN_SCALE: AtomicU32 = AtomicU32::new(ONE);
static TRAFFIC_SCALE: AtomicU32 = AtomicU32::new(ONE);
/// How each group's hooks stand: one of the `PLACED_*`.
static PLACED: [AtomicU8; 2] = [const { AtomicU8::new(PLACED_NOT_ASKED) }; 2];
const PLACED_NOT_ASKED: u8 = 0;
const PLACED_YES: u8 = 1;
const PLACED_OTHER_BUILD: u8 = 2;
const PLACED_DIFFERS: u8 = 3;
const PLACED_FAILED: u8 = 4;

/// The original functions, as the detours keep them callable.
static ORIGINAL_PED_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL_PED_SCENARIO_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL_VEHICLE_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL_VEHICLE_PARKED_DENSITY: AtomicUsize = AtomicUsize::new(0);

/// One thunk: the original called with every argument register as the
/// title set it, its f32 result multiplied by the group's scale.
macro_rules! scaled {
    ($name:literal, $original:ident, $scale:ident) => {
        std::arch::global_asm!(
            concat!(
                "
                .globl ", $name, "
                .def ", $name, "; .scl 2; .type 32; .endef
                .seh_proc ", $name, "
            ", $name, ":
                sub rsp, 0x28
                .seh_stackalloc 0x28
                .seh_endprologue
                call qword ptr [rip + {original}]
                vmulss xmm0, xmm0, dword ptr [rip + {scale}]
                add rsp, 0x28
                ret
                .seh_endproc
                "
            ),
            original = sym $original,
            scale = sym $scale,
        );
    };
}

scaled!(
    "larp_population_ped_density",
    ORIGINAL_PED_DENSITY,
    PEDESTRIAN_SCALE
);
scaled!(
    "larp_population_ped_scenario_density",
    ORIGINAL_PED_SCENARIO_DENSITY,
    PEDESTRIAN_SCALE
);
scaled!(
    "larp_population_vehicle_density",
    ORIGINAL_VEHICLE_DENSITY,
    TRAFFIC_SCALE
);
scaled!(
    "larp_population_vehicle_parked_density",
    ORIGINAL_VEHICLE_PARKED_DENSITY,
    TRAFFIC_SCALE
);

unsafe extern "C" {
    fn larp_population_ped_density();
    fn larp_population_ped_scenario_density();
    fn larp_population_vehicle_density();
    fn larp_population_vehicle_parked_density();
}

/// One function of the table: its group, its name for the log, its entry,
/// its thunk and where the detour keeps the original.
type Hooked = (Group, &'static str, Function, usize, &'static AtomicUsize);

fn hooked(p: &Population) -> [Hooked; 4] {
    let at = |thunk: unsafe extern "C" fn()| thunk as *const () as usize;
    [
        (
            Group::Pedestrians,
            "ped density",
            p.ped_density,
            at(larp_population_ped_density),
            &ORIGINAL_PED_DENSITY,
        ),
        (
            Group::Pedestrians,
            "ped scenario density",
            p.ped_scenario_density,
            at(larp_population_ped_scenario_density),
            &ORIGINAL_PED_SCENARIO_DENSITY,
        ),
        (
            Group::Traffic,
            "vehicle density",
            p.vehicle_density,
            at(larp_population_vehicle_density),
            &ORIGINAL_VEHICLE_DENSITY,
        ),
        (
            Group::Traffic,
            "vehicle parked density",
            p.vehicle_parked_density,
            at(larp_population_vehicle_parked_density),
            &ORIGINAL_VEHICLE_PARKED_DENSITY,
        ),
    ]
}

/// A density as the group's thunks take it: from the group's least to the
/// title's own number (1); anything else, and default, is the title's own.
fn part(group: Group, value: Option<f64>) -> f32 {
    match value {
        Some(v) if v.is_finite() => v.clamp(group.least(), 1.0) as f32,
        _ => 1.0,
    }
}

fn percent(v: f32) -> String {
    format!("{}%", (v * 100.0).round() as u32)
}

/// The group's option (`crate::settings`: the file, or the variable, which
/// wins); `None` is its default, the title's own number. Before the run's
/// [`install`] it decides whether the group is hooked; afterwards it
/// changes what the group's hooks multiply by, at once, if they are placed.
pub fn set(group: Group, value: Option<f64>) {
    let v = part(group, value).to_bits();
    ASKED[group.index()].store(v, Relaxed);
    if placed(group) {
        group.scale().store(v, Relaxed);
    }
}

fn asked(group: Group) -> f32 {
    f32::from_bits(ASKED[group.index()].load(Relaxed))
}

/// Whether the group's hooks are placed in this run: a change of its
/// option then takes effect at once.
pub fn placed(group: Group) -> bool {
    PLACED[group.index()].load(Relaxed) == PLACED_YES
}

/// The option's line in the menu.
pub fn status(group: Group) -> String {
    status_of(PLACED[group.index()].load(Relaxed), asked(group)).to_owned()
}

fn status_of(placed: u8, asked: f32) -> &'static str {
    match placed {
        PLACED_YES if asked < 1.0 => "active",
        PLACED_YES => "hooked, at the title's own number",
        PLACED_OTHER_BUILD => "not for this game build (1.0.2.1 only)",
        PLACED_DIFFERS => "left out: the game's code is not as expected (see the log)",
        PLACED_FAILED => "left out: a hook could not be placed (see the log)",
        _ if asked < 1.0 => "not hooked in this run (see the log)",
        _ => "",
    }
}

/// The size of the image mapped at `base`, as its headers give it (a
/// PE32+'s `SizeOfImage`); none when they are not a PE32+'s. Every read
/// stays inside the first page.
///
/// # Safety
/// The first page at `base` is mapped and readable.
unsafe fn image_size(base: usize) -> Option<usize> {
    // SAFETY: inside the first page, by the caller's promise and the bound
    // on the headers' offset below.
    let u16_at = |at: usize| unsafe { ((base + at) as *const u16).read_unaligned() };
    let u32_at = |at: usize| unsafe { ((base + at) as *const u32).read_unaligned() };
    if u16_at(0) != 0x5A4D {
        return None;
    }
    // The PE signature, the file header (20 bytes) and the optional
    // header's first 60, which end with `SizeOfImage` at +56.
    let pe = u32_at(0x3C) as usize;
    if pe.checked_add(4 + 20 + 60)? > 0x1000 || u32_at(pe) != 0x4550 || u16_at(pe + 24) != 0x20B {
        return None;
    }
    Some(u32_at(pe + 24 + 56) as usize)
}

/// The image's `len` bytes at `rva`, when they lie inside its `size`.
///
/// # Safety
/// `size` bytes are mapped and readable at `base` for as long as `'a`.
unsafe fn image_bytes<'a>(base: usize, size: usize) -> impl Fn(usize, usize) -> Option<&'a [u8]> {
    move |rva, len| {
        // SAFETY: inside the mapped image, by the check and the caller's
        // promise.
        (rva.checked_add(len)? <= size)
            .then(|| unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) })
    }
}

/// The first function of `functions` whose first bytes in the image
/// (`bytes(rva, len)`) are not its entry: its name and offset.
fn first_difference<'a>(
    functions: &[Hooked],
    bytes: impl Fn(usize, usize) -> Option<&'a [u8]>,
) -> Option<(&'static str, usize)> {
    functions
        .iter()
        .find(|(_, _, f, _, _)| bytes(f.rva, f.entry.len()) != Some(f.entry))
        .map(|&(_, name, f, _, _)| (name, f.rva))
}

/// How the placing of one group's hooks ended.
#[derive(Debug, PartialEq, Eq)]
enum Placing {
    /// Every function of the group hooked, this many.
    All(usize),
    /// `name` could not be hooked (`why`). Of the ones hooked before it,
    /// `taken_back` were taken back out and `stuck` could not be, and stay
    /// (at x1: a group not placed whole never gets its scale).
    Failed {
        name: &'static str,
        why: String,
        taken_back: usize,
        stuck: usize,
    },
}

/// Hooks `functions` in order with `place`; at the first that cannot be
/// hooked, takes the ones hooked before it back out with `take_back`, last
/// first, so that a group is all or nothing wherever taking back works.
fn place_all<E: std::fmt::Display>(
    functions: &[Hooked],
    mut place: impl FnMut(&Hooked) -> Result<(), E>,
    mut take_back: impl FnMut(&Hooked) -> Result<(), E>,
) -> Placing {
    for (i, f) in functions.iter().enumerate() {
        let Err(why) = place(f) else { continue };
        let mut stuck = 0;
        for done in functions[..i].iter().rev() {
            if let Err(e) = take_back(done) {
                tracing::warn!(
                    "population: the {} function at title+{:#x} could not be taken back ({e}): it stays hooked, at x1",
                    done.1,
                    done.2.rva
                );
                stuck += 1;
            }
        }
        return Placing::Failed {
            name: f.1,
            why: why.to_string(),
            taken_back: i - stuck,
            stuck,
        };
    }
    Placing::All(functions.len())
}

/// Puts the function's first bytes back as the table gives them, over the
/// detour's jump.
///
/// # Safety
/// `base + f.rva` starts with a detour of ours, placed over `f.entry`; no
/// title thread runs yet.
unsafe fn restore(base: usize, f: Function) -> Result<(), larp_loader::DetourError> {
    let at = base + f.rva;
    // SAFETY: the function's first bytes, mapped (compared before the
    // detour was written over them).
    let now = unsafe { std::slice::from_raw_parts(at as *const u8, f.entry.len()) }.to_vec();
    // SAFETY: the table's whole instructions over our own jump, by
    // contract; no title thread runs yet.
    unsafe { larp_loader::patch(at, &now, f.entry) }
}

/// Hooks the density functions of the groups whose option asks for less
/// than the title's own number, in the image at `base` (BLAKE3
/// `blake3_hex`), when it is the build of the table and every function
/// lies in the image and starts as the table says; nothing at all
/// otherwise. One line in the log either way (a debug line when nothing is
/// asked).
///
/// # Safety
/// `base` is the mapped title image, its headers mapped with it; no title
/// thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let wanted = Group::ALL.map(|g| asked(g) < 1.0);
    if wanted == [false; 2] {
        tracing::debug!(
            "population: pedestrian and traffic density at 100% (the title's own), nothing placed"
        );
        return;
    }
    let refuse = |how: u8| {
        for g in Group::ALL.into_iter().filter(|g| wanted[g.index()]) {
            PLACED[g.index()].store(how, Relaxed);
        }
    };
    let Some(table) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.population.as_ref())
    else {
        tracing::warn!(
            "population: pedestrian and traffic density are for game build 1.0.2.1 only; ignored, nothing placed"
        );
        refuse(PLACED_OTHER_BUILD);
        return;
    };
    // SAFETY: the mapped title image, headers included (the caller's
    // promise).
    let Some(size) = (unsafe { image_size(base) }) else {
        tracing::warn!(
            "population: the title image's headers give no size; pedestrian and traffic density ignored, nothing placed"
        );
        refuse(PLACED_DIFFERS);
        return;
    };
    let functions = hooked(table);
    // SAFETY: `size` bytes are the mapped image (its own headers say so).
    if let Some((name, rva)) = first_difference(&functions, unsafe { image_bytes(base, size) }) {
        tracing::warn!(
            "population: the {name} function at title+{rva:#x} is not the code the table was written for; \
             pedestrian and traffic density ignored, nothing placed"
        );
        refuse(PLACED_DIFFERS);
        return;
    }
    let mut hooks = 0;
    let mut stuck = [0usize; 2];
    for group in Group::ALL.into_iter().filter(|g| wanted[g.index()]) {
        let of_group: Vec<Hooked> = functions.iter().copied().filter(|h| h.0 == group).collect();
        let place = |&(_, _, f, thunk, original): &Hooked| {
            // SAFETY: the entry was compared above (whole instructions, the
            // table's), the thunk keeps the function's signature for up to
            // four register arguments, and no title thread runs yet.
            unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, thunk, original) }
        };
        let take_back = |&(_, _, f, _, original): &Hooked| {
            // SAFETY: a detour placed just above over `f.entry`; no title
            // thread runs yet.
            unsafe { restore(base, f) }.map(|()| original.store(0, Relaxed))
        };
        match place_all(&of_group, place, take_back) {
            Placing::All(n) => {
                hooks += n;
                group
                    .scale()
                    .store(ASKED[group.index()].load(Relaxed), Relaxed);
                PLACED[group.index()].store(PLACED_YES, Relaxed);
            }
            Placing::Failed {
                name,
                why,
                taken_back,
                stuck: left,
            } => {
                stuck[group.index()] = left;
                PLACED[group.index()].store(PLACED_FAILED, Relaxed);
                tracing::warn!(
                    "population: the {name} function not hooked ({why}); {} stays the title's own: \
                     {taken_back} of its hooks placed before taken back out, {left} left in place at x1",
                    group.name()
                );
            }
        }
    }
    let said = Group::ALL.map(|g| match PLACED[g.index()].load(Relaxed) {
        PLACED_YES => format!("{} {}", g.name(), percent(asked(g))),
        PLACED_NOT_ASKED => format!("{} 100% (the title's own, not hooked)", g.name()),
        _ if stuck[g.index()] > 0 => {
            format!(
                "{} at the title's own ({} hook(s) left in place at x1)",
                g.name(),
                stuck[g.index()]
            )
        }
        _ => format!("{} not hooked", g.name()),
    });
    tracing::info!(
        "population: {} ({hooks} of the title's functions hooked, build 1.0.2.1); a hooked density changes at once \
         in the menu, the other at the next start",
        said.join(", ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_density_is_a_part_of_the_titles_number_and_default_is_all_of_it() {
        for g in Group::ALL {
            assert_eq!(part(g, None), 1.0);
            assert_eq!(part(g, Some(0.25)), 0.25);
            assert_eq!(part(g, Some(0.5)), 0.5);
            // Never more than the title's own number.
            assert_eq!(part(g, Some(1.5)), 1.0);
            assert_eq!(part(g, Some(f64::NAN)), 1.0);
            assert_eq!(part(g, Some(f64::INFINITY)), 1.0);
        }
        // No vehicles at all can be asked for, never fewer than none; never
        // fewer than a quarter of the pedestrians.
        assert_eq!(part(Group::Traffic, Some(0.0)), 0.0);
        assert_eq!(part(Group::Traffic, Some(-0.5)), 0.0);
        assert_eq!(part(Group::Pedestrians, Some(0.0)), 0.25);
        assert_eq!(part(Group::Pedestrians, Some(0.1)), 0.25);
        assert_eq!(percent(0.25), "25%");
        assert_eq!(percent(1.0), "100%");
    }

    #[test]
    fn the_menu_line_says_how_the_hooks_stand() {
        assert_eq!(status_of(PLACED_NOT_ASKED, 1.0), "");
        assert_eq!(status_of(PLACED_YES, 0.5), "active");
        assert_eq!(
            status_of(PLACED_YES, 1.0),
            "hooked, at the title's own number"
        );
        assert_eq!(
            status_of(PLACED_OTHER_BUILD, 0.5),
            "not for this game build (1.0.2.1 only)"
        );
        assert!(status_of(PLACED_DIFFERS, 0.5).starts_with("left out"));
        assert!(status_of(PLACED_FAILED, 0.5).starts_with("left out"));
        // Asked, and `install` never ran.
        assert_eq!(
            status_of(PLACED_NOT_ASKED, 0.5),
            "not hooked in this run (see the log)"
        );
    }

    /// The table's four functions, two of each group, the desired count of
    /// active pedestrians not among them; each compared whole: an image with
    /// every entry where the table says passes, and one byte changed in any
    /// entry (an operand of a leaf's load too) names that function.
    #[test]
    fn one_differing_byte_in_any_entry_refuses_and_names_the_function() {
        let table = larp_game::hooks::hooks(
            "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
        )
        .and_then(|h| h.population)
        .expect("the build's entry");
        let functions = hooked(&table);
        let names: Vec<(Group, &str)> = functions.iter().map(|h| (h.0, h.1)).collect();
        assert_eq!(
            names,
            [
                (Group::Pedestrians, "ped density"),
                (Group::Pedestrians, "ped scenario density"),
                (Group::Traffic, "vehicle density"),
                (Group::Traffic, "vehicle parked density"),
            ]
        );
        assert!(
            functions.iter().all(|h| h.2.rva != 0x4_0580),
            "the desired count is not hooked"
        );
        // A small image holding the entries at the offsets of a made-up
        // layout, so the image need not be 0x5000000 bytes.
        let at: Vec<usize> = (0..functions.len()).map(|i| 0x40 + i * 0x20).collect();
        let mut image = vec![0xCCu8; 0x200];
        for (&(_, _, f, _, _), &to) in functions.iter().zip(&at) {
            image[to..to + f.entry.len()].copy_from_slice(f.entry);
        }
        let moved: Vec<Hooked> = functions
            .iter()
            .zip(&at)
            .map(|(&(g, n, f, t, o), &to)| (g, n, Function { rva: to, ..f }, t, o))
            .collect();
        assert_eq!(
            first_difference(&moved, |rva, len| image.get(rva..rva + len)),
            None
        );
        for (i, &(_, name, f, _, _)) in moved.iter().enumerate() {
            for byte in [0, f.entry.len() - 1] {
                let mut other = image.clone();
                other[f.rva + byte] ^= 0x01;
                let found = first_difference(&moved, |rva, len| other.get(rva..rva + len));
                assert_eq!(found, Some((name, at[i])), "{name} byte {byte}");
            }
        }
        // An entry past the image's end is no match either.
        assert_eq!(
            first_difference(&moved, |_, _| None),
            Some((moved[0].1, at[0]))
        );
    }

    /// The bytes of an entry are read only inside the image: up to its last
    /// byte, not one past it, and an offset that would wrap is refused.
    #[test]
    fn an_entry_is_read_only_inside_the_image() {
        let image: Vec<u8> = (0..=255u8).collect();
        // SAFETY: `image`, 256 bytes, alive for the reads below.
        let bytes = unsafe { image_bytes(image.as_ptr() as usize, image.len()) };
        assert_eq!(bytes(0, 4), Some(&[0u8, 1, 2, 3][..]));
        assert_eq!(bytes(254, 2), Some(&[254u8, 255][..]));
        assert_eq!(bytes(255, 2), None);
        assert_eq!(bytes(256, 0), Some(&[][..]));
        assert_eq!(bytes(usize::MAX, 2), None);
    }

    /// The size comes from a PE32+'s headers, and from nothing else.
    #[test]
    fn the_images_size_is_its_headers_size_of_image() {
        let headers = |pe: u32, magic: u16| {
            let mut page = vec![0u8; 0x1000];
            page[..2].copy_from_slice(b"MZ");
            page[0x3C..0x40].copy_from_slice(&pe.to_le_bytes());
            let pe = pe as usize;
            if pe + 0x60 <= page.len() {
                page[pe..pe + 4].copy_from_slice(b"PE\0\0");
                page[pe + 24..pe + 26].copy_from_slice(&magic.to_le_bytes());
                page[pe + 80..pe + 84].copy_from_slice(&0x0A2B_C000u32.to_le_bytes());
            }
            page
        };
        let size = |page: &[u8]| unsafe { image_size(page.as_ptr() as usize) };
        assert_eq!(size(&headers(0x80, 0x20B)), Some(0x0A2B_C000));
        // A PE32, not a PE32+.
        assert_eq!(size(&headers(0x80, 0x10B)), None);
        // Headers past the first page are not read.
        assert_eq!(size(&headers(0xFF0, 0x20B)), None);
        assert_eq!(size(&headers(u32::MAX, 0x20B)), None);
        let mut not_mz = headers(0x80, 0x20B);
        not_mz[0] = b'N';
        assert_eq!(size(&not_mz), None);
    }

    /// A group is all or nothing: the second of three that cannot be placed
    /// takes the first back out, and says so; one that cannot be taken back
    /// is counted as left in place.
    #[test]
    fn a_group_that_cannot_be_placed_whole_is_taken_back_out() {
        let table = larp_game::hooks::hooks(
            "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
        )
        .and_then(|h| h.population)
        .expect("the build's entry");
        let mut three = hooked(&table).to_vec();
        three.truncate(3);
        let run = |fail_at: Option<&str>, stuck_at: Option<&str>| {
            let placed = std::cell::RefCell::new(Vec::new());
            let outcome = place_all(
                &three,
                |h: &Hooked| {
                    if Some(h.1) == fail_at {
                        return Err("no room".to_owned());
                    }
                    placed.borrow_mut().push(h.1);
                    Ok(())
                },
                |h: &Hooked| {
                    if Some(h.1) == stuck_at {
                        return Err("cannot write".to_owned());
                    }
                    placed.borrow_mut().retain(|&n| n != h.1);
                    Ok(())
                },
            );
            (outcome, placed.into_inner())
        };
        assert_eq!(
            run(None, None),
            (
                Placing::All(3),
                vec!["ped density", "ped scenario density", "vehicle density"]
            )
        );
        assert_eq!(
            run(Some("ped scenario density"), None),
            (
                Placing::Failed {
                    name: "ped scenario density",
                    why: "no room".into(),
                    taken_back: 1,
                    stuck: 0
                },
                vec![]
            )
        );
        assert_eq!(
            run(Some("vehicle density"), Some("ped density")),
            (
                Placing::Failed {
                    name: "vehicle density",
                    why: "no room".into(),
                    taken_back: 1,
                    stuck: 1
                },
                vec!["ped density"]
            )
        );
        // The first one failing: nothing placed, nothing to take back.
        assert_eq!(
            run(Some("ped density"), None),
            (
                Placing::Failed {
                    name: "ped density",
                    why: "no room".into(),
                    taken_back: 0,
                    stuck: 0
                },
                vec![]
            )
        );
    }

    /// The pedestrian group's option reaches the thunks only once its
    /// hooks are placed, and then at once, never below a quarter.
    #[test]
    fn a_change_reaches_the_thunks_only_while_hooked() {
        let scale = || f32::from_bits(PEDESTRIAN_SCALE.load(Relaxed));
        set(Group::Pedestrians, Some(0.5));
        assert_eq!((asked(Group::Pedestrians), scale()), (0.5, 1.0));
        PLACED[Group::Pedestrians.index()].store(PLACED_YES, Relaxed);
        set(Group::Pedestrians, Some(0.25));
        assert_eq!(scale(), 0.25);
        set(Group::Pedestrians, Some(0.0));
        assert_eq!(scale(), 0.25);
        set(Group::Pedestrians, None);
        assert_eq!(scale(), 1.0);
        PLACED[Group::Pedestrians.index()].store(PLACED_NOT_ASKED, Relaxed);
    }

    /// The thunk itself, called as the title calls it: the original gets
    /// the four argument registers as given (two in xmm, two in general
    /// registers), and its result comes back multiplied by the scale.
    #[test]
    fn the_thunk_passes_the_arguments_and_multiplies_the_result() {
        extern "C" fn original(a: f32, b: u64, c: f32, d: u64) -> f32 {
            a + b as f32 * 10.0 + c * 100.0 + d as f32 * 1000.0
        }
        let original: extern "C" fn(f32, u64, f32, u64) -> f32 = original;
        ORIGINAL_VEHICLE_PARKED_DENSITY.store(original as usize, Relaxed);
        // SAFETY: the thunk's own symbol, called with the original's
        // signature, which it keeps.
        let thunk: extern "C" fn(f32, u64, f32, u64) -> f32 = unsafe {
            std::mem::transmute::<unsafe extern "C" fn(), _>(larp_population_vehicle_parked_density)
        };
        TRAFFIC_SCALE.store(1.0f32.to_bits(), Relaxed);
        assert_eq!(thunk(1.0, 2, 3.0, 4), 4321.0);
        TRAFFIC_SCALE.store(0.5f32.to_bits(), Relaxed);
        assert_eq!(thunk(1.0, 2, 3.0, 4), 2160.5);
        TRAFFIC_SCALE.store(0.0f32.to_bits(), Relaxed);
        assert_eq!(thunk(1.0, 2, 3.0, 4), 0.0);
        TRAFFIC_SCALE.store(1.0f32.to_bits(), Relaxed);
        ORIGINAL_VEHICLE_PARKED_DENSITY.store(0, Relaxed);
    }
}
