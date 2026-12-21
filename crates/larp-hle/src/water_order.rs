//! The order of the title's water disturbers (foam, ripples, wakes on water)
//! against their once-a-frame rotation, build 1.0.2.1 only:
//! `LARP_WATER_DISTURBER_ORDER`, on by default, `=0` turns it off, `=probe`
//! measures without changing anything. Read once at start.
//!
//! **The race.** The title keeps its disturbers in two managers (A at
//! title+0xa4dc080, B at +0xa6fc7e0), each with two banks of records and a
//! selector (0 or 1) naming the bank writers append to; readers use the
//! other. Writers append through +0xed0890, reached by the router's tail
//! jump at +0xed06aa. Once a frame a job worker rotates both managers
//! (+0x395990, through the thunk at +0x395980, a few milliseconds after the
//! engine's frame swap +0x8de430): it flips both selectors, empties the new
//! write banks and returns still holding both managers' locks, which the
//! title releases later. The render side's water pass (the call at
//! +0xa8de37 in +0xa8dde0; it submits through +0x8e0b50 at +0xaa453b,
//! +0xaa49ed and +0xaa4b0a) runs on a recording thread before or after that
//! rotation, nothing ordering the two:
//!
//! 1. a pass that runs before its frame's rotation appends into the bank
//!    about to be published with the previous frame's records: that
//!    generation shows two frames of disturbers, the next one none (foam and
//!    ripples doubling and dropping out from frame to frame);
//! 2. inside one pass the title reads the published bank's count (+0x62b420)
//!    once under the manager's lock (the call at +0x62aef0) and again at seven
//!    sites without it; a rotation in between hands the later reads another
//!    bank's count.
//!
//! **The fix.** (1) The records a water pass submits are copied (the 0xb0
//! bytes the append reads) into a set of the thread's instead of appended.
//! When the pass returns, the set is appended under both managers' locks,
//! taken with the title's own lock routine in the rotation's order (A then
//! B): at once if its frame's rotation has run and the current generation
//! holds no other pass's set, else kept (one set at most) and appended when
//! the next rotation returns, while that one still holds both locks. Every
//! record still goes through the title's own append, which takes or refuses
//! it as always. (2) Inside +0xa8dde0 the count read under the lock is kept
//! per manager on the thread and the unlocked reads after it get that count;
//! anywhere else the title's own count is returned.
//!
//! **Fallbacks**, each counted on the `water order:` line (at most every
//! 10 s, when a count changed): the record past [`SET_CAP`] appends the set
//! as it stands and the rest of the pass takes the title's path; sets before
//! the first rotation, while rotations have stopped (two swaps without one:
//! loads, pauses) or while a set already waits are appended at once, as the
//! title would; a waiting set met by a rotation that did not flip both
//! selectors is appended into the bank it opens. A lock protocol other than
//! the verified one, a reentry or a panic in a hook turns the fix off for the
//! run, after which everything takes the title's path.
//!
//! Before anything is written every hooked branch and every function entry,
//! field and instruction the offsets come from is compared with the image;
//! one difference, or another build, places nothing.
//!
//! Ported from larp-more-better v0.8.0 (`crates/larp-hle/src/water_order.rs`,
//! GPL-3.0-or-later; lmb issue #217, found by Phantom) onto this tree's loader
//! (`larp_loader::call_site`, `jmp_site`, `detour`).

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

/// BLAKE3 of build 1.0.2.1's image, the only build the offsets describe.
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_WATER_DISTURBER_ORDER";

/// The two disturber managers, and the offsets in each.
const MANAGERS: [usize; 2] = [0xa4d_c080, 0xa6f_c7e0];
/// The manager's lock: a 64-bit word whose high half is its owner's id.
const LOCK: usize = 0x40;
/// Which bank writers append to (0 or 1).
const SELECTOR: usize = 0x9_d310;
/// Bank headers, capacity then count (two `u32`), of bank 0 and bank 1.
const BANKS: [usize; 2] = [0x2_d2f0, 0x6_5300];
/// Bytes of a record the append reads (its highest load is 16 bytes at 0xa0).
const RECORD: usize = 0xb0;
/// Records one pass may hold back.
const SET_CAP: usize = 128;
/// In the title's thread-local block: the id its lock routine writes as owner.
const GUEST_ID: usize = 0x1454;
/// Rotations are taken to have stopped once this many swaps pass without one.
const STALL_SWAPS: u64 = 2;
/// The log line, at most this often and only when a count changed.
const LOG_EVERY: Duration = Duration::from_secs(10);

// The fields are read as atomics: each sits at its size's alignment (the
// image base is page aligned).
const _: () = {
    let mut i = 0;
    while i < MANAGERS.len() {
        assert!((MANAGERS[i] + LOCK).is_multiple_of(8));
        assert!((MANAGERS[i] + SELECTOR).is_multiple_of(4));
        assert!((MANAGERS[i] + BANKS[0] + 4).is_multiple_of(4));
        assert!((MANAGERS[i] + BANKS[1] + 4).is_multiple_of(4));
        i += 1;
    }
    assert!(GUEST_ID.is_multiple_of(4));
};

const PASS_FN: usize = 0x262_3bd0;
const SUBMIT_FN: usize = 0x8e_0b50;
const APPEND_FN: usize = 0xed_0890;
const ROTATE_FN: usize = 0x39_5990;
const SWAP_FN: usize = 0x8d_e430;
const LOCK_FN: usize = 0x4b40;
const UNLOCK_FN: usize = 0x4d9_dab0;
/// The water pass's caller, detoured at its entry (`push rbx; sub rsp, 0x20`).
const PASS_OUTER_FN: usize = 0xa8_dde0;
const PASS_OUTER_ENTRY: [u8; 5] = [0x53, 0x48, 0x83, 0xec, 0x20];
const COUNT_FN: usize = 0x62_b420;

/// A five-byte direct call (`E8`) or jump (`E9`) of the title's that a hook
/// takes over: where it is, its bytes, and the function they reach.
#[derive(Clone, Copy, Debug)]
struct Site {
    at: usize,
    bytes: [u8; 5],
    to: usize,
}

impl Site {
    /// Where the branch's displacement takes it.
    const fn reaches(&self) -> usize {
        let b = self.bytes;
        (self.at as i64 + 5 + i32::from_le_bytes([b[1], b[2], b[3], b[4]]) as i64) as usize
    }
}

const fn site(at: usize, bytes: [u8; 5], to: usize) -> Site {
    Site { at, bytes, to }
}

/// The water pass.
const PASS_SITE: Site = site(0xa8_de37, [0xe8, 0x94, 0x5d, 0xb9, 0x01], PASS_FN);
/// The pass's three submissions.
const SUBMIT_SITES: [Site; 3] = [
    site(0xaa_453b, [0xe8, 0x10, 0xc6, 0xe3, 0xff], SUBMIT_FN),
    site(0xaa_49ed, [0xe8, 0x5e, 0xc1, 0xe3, 0xff], SUBMIT_FN),
    site(0xaa_4b0a, [0xe8, 0x41, 0xc0, 0xe3, 0xff], SUBMIT_FN),
];
/// The engine's frame swap.
const SWAP_SITE: Site = site(0x8d_e424, [0xe8, 0x07, 0x00, 0x00, 0x00], SWAP_FN);
/// The router's tail jump into the append (`rcx` manager, `rdx` record).
const ROUTE_TAIL: Site = site(0xed_06aa, [0xe9, 0xe1, 0x01, 0x00, 0x00], APPEND_FN);
/// The rotation thunk's tail jump into the rotation (`rcx` manager A).
const ROTATE_TAIL: Site = site(0x39_5984, [0xe9, 0x07, 0x00, 0x00, 0x00], ROTATE_FN);
/// The count read under the manager's lock (in +0x62ae70).
const COUNT_LOCKED_SITE: Site = site(0x62_aef0, [0xe8, 0x2b, 0x05, 0x00, 0x00], COUNT_FN);
/// The count reads without it.
const COUNT_UNLOCKED_SITES: [Site; 7] = [
    site(0x62_ad32, [0xe8, 0xe9, 0x06, 0x00, 0x00], COUNT_FN),
    site(0x88_cf4a, [0xe8, 0xd1, 0xe4, 0xd9, 0xff], COUNT_FN),
    site(0x153_4db0, [0xe8, 0x6b, 0x66, 0x0f, 0xff], COUNT_FN),
    site(0xaa_3aaa, [0xe8, 0x71, 0x79, 0xb8, 0xff], COUNT_FN),
    site(0x1fe_3b4e, [0xe8, 0xcd, 0x78, 0x64, 0xfe], COUNT_FN),
    site(0xd3_0f0e, [0xe8, 0x0d, 0xa5, 0x8f, 0xff], COUNT_FN),
    site(0xd3_0fcf, [0xe8, 0x4c, 0xa4, 0x8f, 0xff], COUNT_FN),
];

fn sites() -> impl Iterator<Item = Site> {
    [PASS_SITE, SWAP_SITE, ROUTE_TAIL, ROTATE_TAIL, COUNT_LOCKED_SITE]
        .into_iter()
        .chain(SUBMIT_SITES)
        .chain(COUNT_UNLOCKED_SITES)
}

/// The lock routine's `mov rax, gs:[0x58]`, which `larp_loader`'s static TLS
/// redirect turns into `call thunk; nop4` when the image's TLS index is not 0.
const LOCK_TLS_LOAD_AT: usize = 0x4b52;
const LOCK_TLS_LOAD: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00];
const NOP4: [u8; 4] = [0x0f, 0x1f, 0x40, 0x00];

fn tls_load_is_as_verified(got: &[u8], redirected: bool) -> bool {
    if redirected {
        got.len() == LOCK_TLS_LOAD.len() && got[0] == 0xe8 && got[5..] == NOP4
    } else {
        got == LOCK_TLS_LOAD
    }
}

/// The title's code the offsets come from, compared before anything is
/// written.
const VERIFY: [(usize, &[u8], &str); 16] = [
    (0x39_5980, &[0x48, 0x8b, 0x49, 0x38], "the rotation thunk's manager A"),
    (ROTATE_FN, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0x48, 0x83, 0xc1, 0x40], "the rotation's lock of A"),
    (0x39_59b2, &[0x48, 0x8d, 0xbe, 0x60, 0x07, 0x22, 0x00], "the rotation's B = A + 0x220760"),
    (0x39_59e0, &[0x8b, 0x81, 0x10, 0xd3, 0x09, 0x00], "the selector flip"),
    (0x39_5a15, &[0x48, 0x69, 0xc0, 0x10, 0x80, 0x03, 0x00], "the bank stride"),
    (0x39_5a1c, &[0x48, 0xc7, 0x84, 0x06, 0xf0, 0xd2, 0x02, 0x00, 0x00, 0x04, 0x00, 0x00], "the new write bank's reset"),
    (0x39_5a30, &[0x89, 0xc8, 0xc1, 0xe9, 0x1f, 0x01, 0xc1, 0x83, 0xe1, 0xfe, 0x29, 0xc8, 0xc3], "the bank of a selector"),
    (0xed_08fb, &[0x48, 0x8d, 0x71, 0x40], "the append's lock at +0x40"),
    (0xed_0921, &[0x42, 0x8b, 0x84, 0x37, 0xf4, 0xd2, 0x02, 0x00], "the append's count at +4"),
    (
        0xed_0a40,
        &[0x8b, 0x48, 0x04, 0x8d, 0x51, 0x01, 0x48, 0x69, 0xc9, 0xe0, 0x00, 0x00, 0x00, 0x89, 0x50, 0x04],
        "the append's count increment",
    ),
    (LOCK_FN, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53], "the lock routine"),
    (0x4b5b, &[0x48, 0x89, 0xce, 0x48, 0x8b, 0x00, 0x8b, 0xb8, 0x54, 0x14, 0x00, 0x00], "the lock's owner id at TLS +0x1454"),
    (0x4b70, &[0x48, 0x89, 0xd8, 0x48, 0xc1, 0xe8, 0x20, 0x39, 0xc7], "the lock's owner in the high half"),
    (UNLOCK_FN, &[0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a], "the unlock routine"),
    (COUNT_FN, &[0x56, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce], "the count routine"),
    (PASS_OUTER_FN, &PASS_OUTER_ENTRY, "the water pass's caller"),
];

// ---------------------------------------------------------------------------
// The switch.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Mode {
    Off = 0,
    /// Order the writes, hold the counts.
    On = 1,
    /// Change nothing; count how the race falls.
    Probe = 2,
}

/// Unset, empty or an on word: on; an off word: off; `probe`: probe; any
/// other word: on (and `known` false).
fn mode_of(word: Option<&str>) -> (Mode, bool) {
    let Some(word) = word.map(str::trim).filter(|w| !w.is_empty()) else {
        return (Mode::On, true);
    };
    let is = |list: &[&str]| list.iter().any(|w| word.eq_ignore_ascii_case(w));
    if is(&["probe"]) {
        (Mode::Probe, true)
    } else if is(&["0", "off", "false", "no"]) {
        (Mode::Off, true)
    } else {
        (Mode::On, is(&["1", "on", "true", "yes"]))
    }
}

// ---------------------------------------------------------------------------
// The writers' order, free of title memory.

/// What a pass's set does when the pass returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// Append now: the current generation is this pass's.
    Now,
    /// Keep it; append when the next rotation returns.
    Defer,
    /// Append now, as the title would.
    Native(Why),
    /// Rotations have stopped: append now, after the waiting set when there
    /// was one (`flush_waiting`).
    Stalled { flush_waiting: bool },
}

/// Why a set takes the title's own order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Why {
    /// Before the first rotation.
    Unsynced,
    /// The set passed [`SET_CAP`] and was appended during the pass.
    Overflow,
    /// Another pass's set already waits.
    Extra,
    /// The switch went off while the pass ran.
    Off,
}

/// What a rotation's return does with the waiting set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rotated {
    Idle,
    /// Append the waiting set: it owns the generation this rotation opened.
    Replay,
    /// As `Replay`, for a rotation more than one swap after the set's pass
    /// began.
    ReplayLate,
    /// The selectors did not both flip (something else rotated): append the
    /// waiting set into the bank now open without it owning the generation.
    Foreign,
}

/// What an overflowing pass's direct append does (under both locks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OverflowWrite {
    /// The generation (rotation count) that receives it.
    generation: u64,
    /// Rotations had stopped while an older set waited: append that one first.
    flush_waiting: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    pass: u64,
    /// The swap count when its pass began.
    began: u64,
}

/// One generation per rotation, at most one pass's set in each, at most one
/// set waiting.
#[derive(Debug)]
struct Ledger {
    rotations: u64,
    /// The swap count at the last rotation.
    rotated_at: u64,
    /// The pass that owns the current generation (0: none).
    owner: u64,
    waiting: Option<Waiting>,
    selectors: [u32; 2],
}

impl Ledger {
    const fn new() -> Self {
        Self { rotations: 0, rotated_at: 0, owner: 0, waiting: None, selectors: [0; 2] }
    }

    fn stalled(&self, swaps: u64) -> bool {
        swaps >= self.rotated_at.saturating_add(STALL_SWAPS)
    }

    /// Pass `pass` overflows at swap count `swaps` and appends straight into
    /// the bank now open.
    fn overflow_write(&mut self, pass: u64, swaps: u64) -> OverflowWrite {
        if self.rotations == 0 {
            return OverflowWrite { generation: 0, flush_waiting: false };
        }
        if self.stalled(swaps) {
            self.owner = 0;
            return OverflowWrite { generation: self.rotations, flush_waiting: self.waiting.take().is_some() };
        }
        if self.owner == 0 {
            self.owner = pass;
        }
        OverflowWrite { generation: self.rotations, flush_waiting: false }
    }

    /// Pass `pass`, begun at swap count `began`, returned at swap count
    /// `swaps`; `overflowed`: the last generation it appended to during the
    /// pass, if it overflowed.
    fn pass_end(&mut self, pass: u64, began: u64, swaps: u64, overflowed: Option<u64>) -> End {
        if self.rotations == 0 {
            return End::Native(Why::Unsynced);
        }
        if self.stalled(swaps) {
            self.owner = 0;
            return End::Stalled { flush_waiting: self.waiting.take().is_some() };
        }
        if let Some(generation) = overflowed {
            if generation == self.rotations && self.owner == 0 {
                self.owner = pass;
            }
            return End::Native(Why::Overflow);
        }
        // A pass that began before its swap interval's rotation belongs to
        // the generation that rotation opens, never to the current one, even
        // an empty one: else an early pass then a late one leave a
        // generation empty.
        let early = self.rotated_at < began;
        if !early && (self.owner == 0 || self.owner == pass) {
            self.owner = pass;
            return End::Now;
        }
        if self.waiting.is_none() {
            self.waiting = Some(Waiting { pass, began });
            return End::Defer;
        }
        End::Native(Why::Extra)
    }

    /// The rotation ran at swap count `swaps` and left `selectors`.
    fn rotated(&mut self, swaps: u64, selectors: [u32; 2]) -> Rotated {
        let first = self.rotations == 0;
        let flipped = selectors[0] == self.selectors[0] ^ 1 && selectors[1] == self.selectors[1] ^ 1;
        self.rotations = self.rotations.saturating_add(1);
        self.rotated_at = swaps;
        self.selectors = selectors;
        self.owner = 0;
        let Some(waiting) = self.waiting.take() else {
            return Rotated::Idle;
        };
        if !first && !flipped {
            return Rotated::Foreign;
        }
        self.owner = waiting.pass;
        if swaps > waiting.began.saturating_add(1) { Rotated::ReplayLate } else { Rotated::Replay }
    }
}

// ---------------------------------------------------------------------------
// The probe: how passes fall around rotations in the title's own order.

/// A probed pass as it began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ProbeOpen {
    /// The generation it began in (0: before the first rotation).
    generation: u64,
    /// It began before its swap's rotation.
    early: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Probe {
    rotations: u64,
    rotated_at: u64,
    /// Passes begun in the current generation.
    here: u64,
    passes: u64,
    records: u64,
    /// Passes wholly after their frame's rotation.
    late: u64,
    /// Passes wholly before it.
    early: u64,
    /// Passes a rotation ran in the middle of.
    split: u64,
    /// Generations closed by a rotation one swap after the one before.
    closed: u64,
    /// Of those, the ones in which no pass or more than one began.
    anomalous: u64,
}

impl Probe {
    const fn new() -> Self {
        Self { rotations: 0, rotated_at: 0, here: 0, passes: 0, records: 0, late: 0, early: 0, split: 0, closed: 0, anomalous: 0 }
    }

    /// A pass began at swap count `began`; counted in the generation it
    /// began in, once.
    fn begin(&mut self, began: u64) -> ProbeOpen {
        if self.rotations == 0 {
            return ProbeOpen::default();
        }
        self.here = self.here.saturating_add(1);
        ProbeOpen { generation: self.rotations, early: self.rotated_at < began }
    }

    fn end(&mut self, opened: ProbeOpen, records: u64) {
        self.passes = self.passes.saturating_add(1);
        self.records = self.records.saturating_add(records);
        if opened.generation == 0 {
            return;
        }
        if opened.generation != self.rotations {
            self.split = self.split.saturating_add(1);
        } else if opened.early {
            self.early = self.early.saturating_add(1);
        } else {
            self.late = self.late.saturating_add(1);
        }
    }

    fn rotated(&mut self, swaps: u64) {
        if self.rotations != 0 && swaps == self.rotated_at.saturating_add(1) {
            self.closed = self.closed.saturating_add(1);
            if self.here != 1 {
                self.anomalous = self.anomalous.saturating_add(1);
            }
        }
        self.rotations = self.rotations.saturating_add(1);
        self.rotated_at = swaps;
        self.here = 0;
    }
}

// ---------------------------------------------------------------------------
// The readers' counts, free of title memory.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Manager {
    A = 0,
    B = 1,
}

impl Manager {
    const BOTH: [Manager; 2] = [Manager::A, Manager::B];
}

/// The counts one thread's water pass read under each manager's lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Readers {
    /// A water pass's caller runs on this thread.
    active: bool,
    locked: [Option<i32>; 2],
}

/// What an unlocked count read gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Read {
    value: i32,
    /// The pass had read this manager's count under its lock.
    held: bool,
    /// ... and the title's count changed since.
    torn: bool,
}

impl Readers {
    const IDLE: Self = Self { active: false, locked: [None; 2] };
    const ENTERED: Self = Self { active: true, locked: [None; 2] };

    fn locked_read(&mut self, manager: Manager, count: i32) {
        if self.active {
            self.locked[manager as usize] = Some(count);
        }
    }

    /// An unlocked read of `manager`'s count that found `live`: the count
    /// read under the lock if there is one and `hold`, else `live`.
    fn unlocked_read(&self, manager: Manager, live: i32, hold: bool) -> Read {
        match self.locked[manager as usize] {
            Some(locked) if self.active => Read { value: if hold { locked } else { live }, held: true, torn: live != locked },
            _ => Read { value: live, held: false, torn: false },
        }
    }
}

// ---------------------------------------------------------------------------
// Counters (the log line).

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
enum Count {
    /// Pass sets ended under the locks.
    Sets,
    /// Records appended through the title's append.
    Records,
    /// Records the title's append refused (its bank full).
    Refused,
    Now,
    Deferred,
    /// Waiting sets appended at their rotation.
    Replayed,
    Late,
    /// Waiting sets appended early: before a stalled pass's, or by a foreign rotation.
    Recovered,
    Foreign,
    Unsynced,
    Stalled,
    Overflow,
    Extra,
    AfterOff,
    /// Waiting sets left when the switch went off (at most one).
    Dropped,
    ReadsHeld,
    ReadsTorn,
    /// Probe events skipped because another thread held the probe.
    ProbeSkipped,
    Len,
}

/// A counter on a cache line of its own: several threads write them.
#[repr(align(64))]
struct Slot(AtomicU64);

static COUNTS: [Slot; Count::Len as usize] = [const { Slot(AtomicU64::new(0)) }; Count::Len as usize];

fn bump(c: Count) {
    bump_by(c, 1);
}

fn bump_by(c: Count, n: u64) {
    COUNTS[c as usize].0.fetch_add(n, Relaxed);
}

fn counted(c: Count) -> u64 {
    COUNTS[c as usize].0.load(Relaxed)
}

// ---------------------------------------------------------------------------
// The shared state, entered only by a thread that holds both managers' locks.

const ACTIVE: u8 = 1;
const WAITING: u8 = 2;
const DROP_SAID: u8 = 4;

/// What [`Gate`] says when it turns off or finds a waiting set left behind.
trait Say {
    fn off(&self, why: &str);
    fn dropped(&self);
}

struct Log;

impl Say for Log {
    fn off(&self, why: &str) {
        tracing::warn!("water order: {why}; off for the rest of this run, every water disturber takes the title's own path (said once)");
    }

    fn dropped(&self) {
        bump(Count::Dropped);
        tracing::warn!("water order: a held set of water disturbers was dropped when the switch went off; that frame may miss its ripples (said once)");
    }
}

/// The ledger and the buffer of the one waiting set.
struct State {
    ledger: Ledger,
    /// The waiting set while the ledger has one; otherwise a spare buffer.
    spare: Option<Box<Set>>,
}

/// The shared state behind a non-blocking mutex (a thread never waits on
/// it: the title's locks already serialize its users), and a status word of
/// [`ACTIVE`], [`WAITING`] and [`DROP_SAID`] whose one modification order
/// makes "off" and "a set was left waiting" each said once.
struct Gate<S: Say> {
    state: Mutex<State>,
    status: AtomicU8,
    say: S,
}

impl<S: Say> Gate<S> {
    const fn new(say: S) -> Self {
        Self { state: Mutex::new(State { ledger: Ledger::new(), spare: None }), status: AtomicU8::new(0), say }
    }

    fn active(&self) -> bool {
        self.status.load(Acquire) & ACTIVE != 0
    }

    /// Release: publishes the base, the mode and the hooks to hook threads.
    fn activate(&self) {
        self.status.fetch_or(ACTIVE, AcqRel);
    }

    /// The state, for a thread that holds both managers' locks (`owns`);
    /// anything else turns the switch off.
    fn enter(&self, owns: bool) -> Option<Entered<'_, S>> {
        if !owns {
            self.turn_off("the title's manager locks are not held as verified");
            return None;
        }
        match self.state.try_lock() {
            Ok(guard) => Some(Entered { gate: self, guard }),
            Err(TryLockError::WouldBlock) => {
                self.turn_off("its shared state was entered twice");
                None
            }
            Err(TryLockError::Poisoned(_)) => {
                self.turn_off("a hook panicked inside its shared state");
                None
            }
        }
    }

    fn turn_off(&self, why: &str) {
        let (mut was_on, mut say_drop) = (false, false);
        let _ = self.status.fetch_update(AcqRel, Acquire, |status| {
            was_on = status & ACTIVE != 0;
            let next = status & !ACTIVE;
            say_drop = next & WAITING != 0 && next & DROP_SAID == 0;
            Some(if say_drop { next | DROP_SAID } else { next })
        });
        if was_on {
            self.say.off(why);
        }
        if say_drop {
            self.say.dropped();
        }
    }

    /// Hands an emptied buffer back as the spare, never waiting.
    fn give_back(&self, buffer: Box<Set>) {
        if let Ok(mut state) = self.state.try_lock()
            && state.spare.is_none()
        {
            state.spare = Some(buffer);
        }
    }
}

/// The entered state; leaving it records whether a set waits.
struct Entered<'a, S: Say> {
    gate: &'a Gate<S>,
    guard: MutexGuard<'a, State>,
}

impl<S: Say> std::ops::Deref for Entered<'_, S> {
    type Target = State;
    fn deref(&self) -> &State {
        &self.guard
    }
}

impl<S: Say> std::ops::DerefMut for Entered<'_, S> {
    fn deref_mut(&mut self) -> &mut State {
        &mut self.guard
    }
}

impl<S: Say> Drop for Entered<'_, S> {
    fn drop(&mut self) {
        let waiting = self.guard.ledger.waiting.is_some();
        let mut say_drop = false;
        // While the mutex is still held, so no other holder overwrites WAITING.
        let _ = self.gate.status.fetch_update(AcqRel, Acquire, |status| {
            let next = if waiting { status | WAITING } else { status & !WAITING };
            say_drop = waiting && next & ACTIVE == 0 && next & DROP_SAID == 0;
            Some(if say_drop { next | DROP_SAID } else { next })
        });
        if say_drop {
            self.gate.say.dropped();
        }
    }
}

static GATE: Gate<Log> = Gate::new(Log);

/// Runs a hook's own logic without letting a panic unwind into the title's
/// frames; a panic turns the switch off.
fn guarded<R>(f: impl FnOnce() -> R) -> Option<R> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => Some(r),
        Err(_) => {
            GATE.turn_off("a hook panicked");
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Title side.

/// The image's base, stored before the first hook is placed.
static BASE: AtomicUsize = AtomicUsize::new(0);
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
/// The water pass's caller as it was (its detour).
static PASS_OUTER: AtomicUsize = AtomicUsize::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);
/// Frame swaps so far: compared between threads, publishes nothing.
static SWAPS: AtomicU64 = AtomicU64::new(0);
static PROBE: Mutex<Probe> = Mutex::new(Probe::new());

type Title1 = unsafe extern "system" fn(usize) -> usize;
type Title2 = unsafe extern "system" fn(usize, usize) -> usize;
type Title4 = unsafe extern "system" fn(usize, usize, usize, usize) -> usize;
type CountFn = unsafe extern "system" fn(usize) -> i32;

fn base() -> usize {
    // Acquire: pairs with the Release store in `install`, before any hook runs.
    BASE.load(Acquire)
}

fn mode() -> Mode {
    match MODE.load(Relaxed) {
        1 => Mode::On,
        2 => Mode::Probe,
        _ => Mode::Off,
    }
}

fn manager(m: Manager) -> usize {
    base() + MANAGERS[m as usize]
}

fn manager_at(address: usize) -> Option<Manager> {
    Manager::BOTH.into_iter().find(|&m| manager(m) == address)
}

fn lock_of(m: Manager) -> usize {
    manager(m) + LOCK
}

/// Calls the title's function at `rva` with the argument registers a hook got.
fn call4(rva: usize, a: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: `rva` is one of the functions `checks` compared before BASE was
    // stored, called on the thread that reached the hook with the registers
    // it passed; none takes a vector or stack argument.
    unsafe { std::mem::transmute::<usize, Title4>(base() + rva)(a, b, c, d) }
}

fn call1(rva: usize, a: usize) -> usize {
    // SAFETY: as `call4`; the lock and unlock routines take one argument.
    unsafe { std::mem::transmute::<usize, Title1>(base() + rva)(a) }
}

/// The title's append of `record` to the write bank of the manager at `m`.
fn append(m: usize, record: usize) -> usize {
    // SAFETY: as `call4`; the append reads `rcx` (manager) and `rdx`
    // (record), and `record` points at a whole record, 16-byte aligned.
    unsafe { std::mem::transmute::<usize, Title2>(base() + APPEND_FN)(m, record) }
}

/// The title's count of the published bank of the manager at `m`.
fn count_of(m: usize) -> i32 {
    // SAFETY: as `call4`; the count reads `rcx` only.
    unsafe { std::mem::transmute::<usize, CountFn>(base() + COUNT_FN)(m) }
}

fn load_u32(address: usize) -> u32 {
    // SAFETY: a 4-aligned field of the mapped image or of the title's
    // thread-local block (`checks`); title threads write it, so read as an
    // atomic.
    unsafe { AtomicU32::from_ptr(address as *mut u32) }.load(Relaxed)
}

fn load_u64(address: usize) -> u64 {
    // SAFETY: as `load_u32`, 8-aligned (asserted on the offsets).
    unsafe { AtomicU64::from_ptr(address as *mut u64) }.load(Relaxed)
}

fn selector(m: Manager) -> u32 {
    load_u32(manager(m) + SELECTOR)
}

fn write_count(m: Manager) -> u32 {
    load_u32(manager(m) + BANKS[(selector(m) & 1) as usize] + 4)
}

/// This thread's owner id as the title's lock routine writes it; 0 on a
/// thread without the title's TLS block (which never owns a title lock).
fn guest_id() -> u32 {
    larp_loader::title_tls_block().map_or(0, |block| load_u32(block + GUEST_ID))
}

fn owns(m: Manager, id: u32) -> bool {
    id != 0 && id != u32::MAX && (load_u64(lock_of(m)) >> 32) as u32 == id
}

fn enter() -> Option<Entered<'static, Log>> {
    let id = guest_id();
    GATE.enter(owns(Manager::A, id) && owns(Manager::B, id))
}

/// Both managers' locks through the title's own routine, A then B (the
/// rotation's order), released B then A, also on a panic.
struct TitleLocks;

impl TitleLocks {
    fn take() -> Self {
        call1(LOCK_FN, lock_of(Manager::A));
        call1(LOCK_FN, lock_of(Manager::B));
        Self
    }
}

impl Drop for TitleLocks {
    fn drop(&mut self) {
        call1(UNLOCK_FN, lock_of(Manager::B));
        call1(UNLOCK_FN, lock_of(Manager::A));
    }
}

/// A copy of one submitted record; the append reads it with aligned 16-byte
/// loads.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Record([u8; RECORD]);

struct Entry {
    manager: Manager,
    record: Record,
}

const _: () = assert!(std::mem::offset_of!(Entry, record).is_multiple_of(16));

/// One pass's records, in submission order.
struct Set {
    pass: u64,
    began: u64,
    /// Passed [`SET_CAP`] and appended during the pass.
    overflow: bool,
    /// The last generation an overflow append went to.
    overflowed: Option<u64>,
    /// Never past [`SET_CAP`]: allocated once.
    entries: Vec<Entry>,
}

impl Set {
    fn new() -> Box<Self> {
        Box::new(Self { pass: 0, began: 0, overflow: false, overflowed: None, entries: Vec::with_capacity(SET_CAP) })
    }

    fn emptied(mut self: Box<Self>) -> Box<Self> {
        self.entries.clear();
        self.overflow = false;
        self.overflowed = None;
        self
    }
}

/// Appends one record through the title's append (both locks held); counts
/// a refusal.
fn append_one(m: Manager, record: usize) {
    let before = write_count(m);
    append(manager(m), record);
    if write_count(m) == before {
        bump(Count::Refused);
    }
}

/// Appends a set in order (both locks held).
fn commit(set: &Set) {
    for entry in &set.entries {
        append_one(entry.manager, entry.record.0.as_ptr() as usize);
    }
    bump_by(Count::Records, set.entries.len() as u64);
}

/// Appends the waiting set taken out of the state (both locks held, the
/// state not entered) and gives its buffer back.
fn flush_waiting(waiting: Box<Set>) {
    commit(&waiting);
    GATE.give_back(waiting.emptied());
}

thread_local! {
    /// The open pass's set; taken out of the cell while worked on, so no
    /// reference into it lives across a call into the title.
    static STAGE: Cell<Option<Box<Set>>> = const { Cell::new(None) };
    /// A water pass is open on this thread.
    static OPEN: Cell<bool> = const { Cell::new(false) };
    /// The record the pass is submitting on this thread right now.
    static INPUT: Cell<usize> = const { Cell::new(0) };
    /// Records the open pass submitted (the probe).
    static PROBE_RECORDS: Cell<u64> = const { Cell::new(0) };
    static READERS: Cell<Readers> = const { Cell::new(Readers::IDLE) };
}

fn try_probe() -> Option<MutexGuard<'static, Probe>> {
    match PROBE.try_lock() {
        Ok(probe) => Some(probe),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => {
            bump(Count::ProbeSkipped);
            None
        }
    }
}

/// A pass opened on this thread; closing it clears `OPEN`.
struct OpenPass {
    mode: Mode,
    opened: ProbeOpen,
}

impl Drop for OpenPass {
    fn drop(&mut self) {
        OPEN.set(false);
    }
}

fn open_pass() -> Option<OpenPass> {
    if !GATE.active() || OPEN.get() {
        return None;
    }
    let mode = mode();
    let pass = PASSES.fetch_add(1, Relaxed) + 1;
    let began = SWAPS.load(Relaxed);
    let opened = match mode {
        Mode::On => {
            let mut set = STAGE.try_with(Cell::take).ok()?.unwrap_or_else(Set::new);
            set.pass = pass;
            set.began = began;
            set.overflow = false;
            set.overflowed = None;
            set.entries.clear();
            STAGE.try_with(|s| s.set(Some(set))).ok()?;
            ProbeOpen::default()
        }
        Mode::Probe => {
            PROBE_RECORDS.set(0);
            try_probe()?.begin(began)
        }
        Mode::Off => return None,
    };
    OPEN.set(true);
    Some(OpenPass { mode, opened })
}

fn close_pass(open: OpenPass) {
    let (mode, opened) = (open.mode, open.opened);
    // OPEN is false from here: appends, ours included, take the title's path.
    drop(open);
    match mode {
        Mode::On => {
            let Ok(Some(set)) = STAGE.try_with(Cell::take) else {
                return;
            };
            let keep = if set.entries.is_empty() && !set.overflow { Some(set) } else { end(set) };
            let _ = STAGE.try_with(|s| s.set(keep));
        }
        Mode::Probe => {
            if GATE.active()
                && let Some(mut probe) = try_probe()
            {
                probe.end(opened, PROBE_RECORDS.get());
            }
        }
        Mode::Off => {}
    }
}

/// Appends a closed pass's set under both locks as the ledger says; returns
/// the buffer this thread keeps for its next pass.
fn end(set: Box<Set>) -> Option<Box<Set>> {
    let _locks = TitleLocks::take();
    let swaps = SWAPS.load(Relaxed);
    bump(Count::Sets);
    if set.overflow {
        bump(Count::Overflow);
    }
    let Some(mut state) = enter() else {
        // The lock protocol is not as verified (the switch is now off).
        commit(&set);
        return Some(set.emptied());
    };
    let end = if GATE.active() { state.ledger.pass_end(set.pass, set.began, swaps, set.overflowed) } else { End::Native(Why::Off) };
    let (waiting, set, keep) = match end {
        End::Defer => {
            bump(Count::Deferred);
            let spare = state.spare.replace(set).map(Set::emptied);
            (None, None, spare)
        }
        End::Stalled { flush_waiting } => (flush_waiting.then(|| state.spare.take()).flatten(), Some(set), None),
        End::Now | End::Native(_) => (None, Some(set), None),
    };
    // Leave the state before calling into the title; the locks stay held.
    drop(state);
    if let Some(waiting) = waiting {
        flush_waiting(waiting);
        bump(Count::Recovered);
    }
    let Some(set) = set else {
        return keep;
    };
    commit(&set);
    match end {
        End::Now => bump(Count::Now),
        End::Stalled { .. } => bump(Count::Stalled),
        End::Native(Why::Unsynced) => bump(Count::Unsynced),
        End::Native(Why::Extra) => bump(Count::Extra),
        End::Native(Why::Off) => bump(Count::AfterOff),
        End::Native(Why::Overflow) | End::Defer => {}
    }
    Some(set.emptied())
}

/// Keeps a copy of `record` in the open pass's set; past [`SET_CAP`] appends
/// what the set holds and `record` under both locks (after a waiting set
/// when rotations have stopped) and notes the generation they went to.
/// Returns whether the record was taken (kept or appended here).
fn keep(set: &mut Set, m: Manager, record: usize) -> bool {
    if !set.overflow && set.entries.len() < SET_CAP {
        // SAFETY: `record` is the one this thread's water pass is submitting
        // right now (INPUT matched it), which the router hands the append;
        // RECORD covers every byte the append reads.
        let bytes = unsafe { (record as *const [u8; RECORD]).read_unaligned() };
        set.entries.push(Entry { manager: m, record: Record(bytes) });
        return true;
    }
    let _locks = TitleLocks::take();
    let swaps = SWAPS.load(Relaxed);
    let entered = enter();
    let step = match entered {
        Some(mut state) if GATE.active() => {
            let step = state.ledger.overflow_write(set.pass, swaps);
            let waiting = step.flush_waiting.then(|| state.spare.take()).flatten();
            Some((step, waiting))
        }
        _ => None,
    };
    let Some((step, waiting)) = step else {
        // Off: what the set holds goes now, the record takes the title's path.
        if !set.entries.is_empty() {
            commit(set);
            set.entries.clear();
        }
        set.overflow = true;
        return false;
    };
    if let Some(waiting) = waiting {
        flush_waiting(waiting);
        bump(Count::Recovered);
    }
    if !set.entries.is_empty() {
        commit(set);
        set.entries.clear();
    }
    append_one(m, record);
    bump(Count::Records);
    set.overflow = true;
    set.overflowed = Some(step.generation);
    true
}

/// Whether the record the router hands the append was taken here (`true`)
/// or is the title's to append (`false`).
fn stage(m: usize, record: usize) -> bool {
    if record == 0 || !OPEN.get() || INPUT.get() != record || !GATE.active() {
        return false;
    }
    let Some(manager) = manager_at(m) else {
        return false;
    };
    match mode() {
        Mode::Probe => {
            PROBE_RECORDS.set(PROBE_RECORDS.get().saturating_add(1));
            false
        }
        Mode::On => {
            let Ok(Some(mut set)) = STAGE.try_with(Cell::take) else {
                return false;
            };
            let taken = keep(&mut set, manager, record);
            let _ = STAGE.try_with(|s| s.set(Some(set)));
            taken
        }
        Mode::Off => false,
    }
}

fn rotated(m: usize) {
    if !GATE.active() || manager_at(m) != Some(Manager::A) {
        return;
    }
    let swaps = SWAPS.load(Relaxed);
    match mode() {
        Mode::Probe => {
            if let Some(mut probe) = try_probe() {
                probe.rotated(swaps);
            }
        }
        Mode::On => {
            let selectors = [selector(Manager::A), selector(Manager::B)];
            // The rotation returns holding both locks; `enter` checks it.
            let Some(mut state) = enter() else {
                return;
            };
            let action = state.ledger.rotated(swaps, selectors);
            let waiting = (action != Rotated::Idle).then(|| state.spare.take()).flatten();
            drop(state);
            if let Some(waiting) = waiting {
                flush_waiting(waiting);
            }
            match action {
                Rotated::Idle => {}
                Rotated::Replay => bump(Count::Replayed),
                Rotated::ReplayLate => {
                    bump(Count::Replayed);
                    bump(Count::Late);
                }
                Rotated::Foreign => {
                    bump(Count::Recovered);
                    bump(Count::Foreign);
                }
            }
        }
        Mode::Off => {}
    }
}

/// Puts back the thread's readers as they were when the water pass's caller
/// was entered (nested calls included).
struct ReadersScope(Readers);

impl Drop for ReadersScope {
    fn drop(&mut self) {
        READERS.set(self.0);
    }
}

/// Puts back the record an outer submission was submitting.
struct InputScope(usize);

impl Drop for InputScope {
    fn drop(&mut self) {
        INPUT.set(self.0);
    }
}

// ---------------------------------------------------------------------------
// The hooks: each runs the title's function exactly once, outside any
// `catch_unwind`.

/// The water pass (the call at +0xa8de37).
extern "system" fn pass_hook(a: usize, b: usize, c: usize, d: usize) -> usize {
    let open = guarded(open_pass).flatten();
    let r = call4(PASS_FN, a, b, c, d);
    if let Some(open) = open {
        guarded(move || close_pass(open));
    }
    r
}

/// A submission of the water pass (the three calls in +0xaa4300).
extern "system" fn submit_hook(record: usize, b: usize, c: usize, d: usize) -> usize {
    let _input = InputScope(INPUT.replace(record));
    call4(SUBMIT_FN, record, b, c, d)
}

/// The router's tail jump into the append (+0xed06aa).
extern "system" fn route_hook(m: usize, record: usize) -> usize {
    if guarded(|| stage(m, record)).unwrap_or(false) {
        return 0; // the water pass's submissions do not read the result
    }
    append(m, record)
}

/// The rotation (the thunk's tail jump at +0x395984); returns holding both
/// locks, as the title's rotation does.
extern "system" fn rotate_hook(a: usize, b: usize, c: usize, d: usize) -> usize {
    let r = call4(ROTATE_FN, a, b, c, d);
    guarded(|| rotated(a));
    r
}

/// The engine's frame swap (the call at +0x8de424).
extern "system" fn swap_hook(a: usize, b: usize, c: usize, d: usize) -> usize {
    let r = call4(SWAP_FN, a, b, c, d);
    let n = SWAPS.fetch_add(1, Relaxed) + 1;
    if n.is_multiple_of(64) {
        guarded(log_counts);
    }
    r
}

/// The water pass's caller (detoured at +0xa8dde0): the span the readers'
/// counts are held for.
extern "system" fn pass_outer_hook(a: usize) -> usize {
    let scope = GATE.active().then(|| ReadersScope(READERS.replace(Readers::ENTERED)));
    // SAFETY: `detour` stored the original (Release) before it patched the
    // function, so this Acquire load sees it whenever the hook runs; the
    // caller passes one integer argument.
    let r = unsafe { std::mem::transmute::<usize, Title1>(PASS_OUTER.load(Acquire))(a) };
    drop(scope);
    r
}

/// The count read under the manager's lock (the call at +0x62aef0): kept on
/// the thread.
extern "system" fn count_locked_hook(m: usize) -> i32 {
    let count = count_of(m);
    if GATE.active()
        && let Some(manager) = manager_at(m)
    {
        let mut readers = READERS.get();
        readers.locked_read(manager, count);
        READERS.set(readers);
    }
    count
}

/// A count read without the lock (the seven other calls).
extern "system" fn count_unlocked_hook(m: usize) -> i32 {
    let live = count_of(m);
    guarded(|| held_count(m, live)).unwrap_or(live)
}

fn held_count(m: usize, live: i32) -> i32 {
    if !GATE.active() {
        return live;
    }
    let Some(manager) = manager_at(m) else {
        return live;
    };
    let read = READERS.get().unlocked_read(manager, live, mode() == Mode::On);
    if read.held {
        bump(Count::ReadsHeld);
    }
    if read.torn {
        bump(Count::ReadsTorn);
    }
    read.value
}

/// Milliseconds since `START` at the last log line (`u64::MAX`: none yet).
static LOGGED_AT: AtomicU64 = AtomicU64::new(u64::MAX);
/// The counts' sum at the last log line.
static LOGGED_SUM: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();

/// Whether a line is due at `now_ms` after one at `last_ms` (`u64::MAX`: none).
fn line_due(last_ms: u64, now_ms: u64) -> bool {
    last_ms == u64::MAX || now_ms.saturating_sub(last_ms) >= LOG_EVERY.as_millis() as u64
}

fn log_counts() {
    let now_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    if !line_due(LOGGED_AT.load(Relaxed), now_ms) {
        return;
    }
    let probed = if mode() == Mode::Probe {
        let Some(probe) = try_probe() else {
            return;
        };
        Some(*probe)
    } else {
        None
    };
    let sum = COUNTS
        .iter()
        .map(|c| c.0.load(Relaxed))
        .chain(probed.iter().flat_map(|p| [p.passes, p.records, p.closed]))
        .fold(0u64, u64::wrapping_add);
    LOGGED_AT.store(now_ms, Relaxed);
    if LOGGED_SUM.swap(sum, Relaxed) == sum {
        return;
    }
    let state = if GATE.active() { "on" } else { "off for this run" };
    let (held, torn) = (counted(Count::ReadsHeld), counted(Count::ReadsTorn));
    if let Some(p) = probed {
        tracing::info!(
            "water order (probe, {state}): {} passes ({} records, {} skipped): {} after their frame's rotation, {} before it, {} with a rotation inside; generations closed one swap apart {}, {} with no pass or more than one; unlocked count reads after the locked one {held}, {torn} found another count",
            p.passes,
            p.records,
            counted(Count::ProbeSkipped),
            p.late,
            p.early,
            p.split,
            p.closed,
            p.anomalous,
        );
        return;
    }
    tracing::info!(
        "water order ({state}): {} pass sets ({} records, {} refused by the title): {} appended at once, {} held for their rotation, {} replayed at it ({} late); title's order: {} before the first rotation, {} rotations stopped, {} past {SET_CAP} records, {} a set already waiting, {} after off; waiting sets {} appended early, {} after a foreign rotation, {} dropped; unlocked count reads held {held}, {torn} would have read another count",
        counted(Count::Sets),
        counted(Count::Records),
        counted(Count::Refused),
        counted(Count::Now),
        counted(Count::Deferred),
        counted(Count::Replayed),
        counted(Count::Late),
        counted(Count::Unsynced),
        counted(Count::Stalled),
        counted(Count::Overflow),
        counted(Count::Extra),
        counted(Count::AfterOff),
        counted(Count::Recovered),
        counted(Count::Foreign),
        counted(Count::Dropped),
    );
}

// ---------------------------------------------------------------------------
// Placing the hooks.

/// Every byte, branch and field above, compared with the image (`bytes(at,
/// len)`: the image's bytes there, `None` past its `size`).
fn checks<'a>(size: usize, tls_redirected: bool, mut bytes: impl FnMut(usize, usize) -> Option<&'a [u8]>) -> Result<(), String> {
    for (at, want, what) in VERIFY {
        if bytes(at, want.len()) != Some(want) {
            return Err(format!("{what} at title+{at:#x} is not as verified"));
        }
    }
    if !bytes(LOCK_TLS_LOAD_AT, LOCK_TLS_LOAD.len()).is_some_and(|got| tls_load_is_as_verified(got, tls_redirected)) {
        return Err(format!("the lock's TLS load at title+{LOCK_TLS_LOAD_AT:#x} is not as verified"));
    }
    for s in sites() {
        if bytes(s.at, 5) != Some(&s.bytes[..]) || s.reaches() != s.to || s.to >= size {
            return Err(format!("the branch at title+{:#x} is not the one to title+{:#x}", s.at, s.to));
        }
    }
    for m in MANAGERS {
        for (field, len) in [(LOCK, 8), (SELECTOR, 4), (BANKS[0], 8), (BANKS[1], 8)] {
            if m.checked_add(field).and_then(|f| f.checked_add(len)).is_none_or(|end| end > size) {
                return Err(format!("the manager at title+{m:#x} lies past the image"));
            }
        }
    }
    Ok(())
}

/// `len` bytes of the image at `at`, if inside its `size` bytes.
///
/// # Safety
/// `size` bytes are mapped and readable at `base`.
unsafe fn image_bytes<'a>(base: usize, size: usize, at: usize, len: usize) -> Option<&'a [u8]> {
    let end = at.checked_add(len)?;
    // SAFETY: inside the mapped image.
    (end <= size).then(|| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) })
}

/// Takes over `s` (a call or a tail jump, by its opcode) for `hook`.
///
/// # Safety
/// As `larp_loader::call_site` / `jmp_site`; `hook` has the signature of `s.to`.
unsafe fn take_over(base: usize, s: Site, hook: usize) -> Result<(), larp_loader::DetourError> {
    // SAFETY: the caller's.
    unsafe {
        if s.bytes[0] == 0xe9 {
            larp_loader::jmp_site(base + s.at, &s.bytes, hook)
        } else {
            larp_loader::call_site(base + s.at, &s.bytes, hook)
        }
    }
}

/// Places every hook, the readers first; stops at the first failure (those
/// placed pass straight through while the gate is not active).
///
/// # Safety
/// `base` is the image `checks` passed; no title thread runs yet.
unsafe fn place(base: usize) -> Result<(), larp_loader::DetourError> {
    // SAFETY: compared sites of the image, each hook with the signature of
    // the function it stands in for; no title thread runs yet.
    unsafe {
        larp_loader::detour(base + PASS_OUTER_FN, &PASS_OUTER_ENTRY, &[], pass_outer_hook as *const () as usize, &PASS_OUTER)?;
        take_over(base, COUNT_LOCKED_SITE, count_locked_hook as *const () as usize)?;
        for s in COUNT_UNLOCKED_SITES {
            take_over(base, s, count_unlocked_hook as *const () as usize)?;
        }
        take_over(base, PASS_SITE, pass_hook as *const () as usize)?;
        for s in SUBMIT_SITES {
            take_over(base, s, submit_hook as *const () as usize)?;
        }
        take_over(base, SWAP_SITE, swap_hook as *const () as usize)?;
        take_over(base, ROUTE_TAIL, route_hook as *const () as usize)?;
        take_over(base, ROTATE_TAIL, rotate_hook as *const () as usize)
    }
}

/// Hooks the water disturbers' writers and readers in the image (BLAKE3
/// `blake3_hex`, `size` bytes at `base`) unless `LARP_WATER_DISTURBER_ORDER`
/// is an off word, on build 1.0.2.1 with every compared byte as expected.
/// One line in the log either way.
///
/// # Safety
/// `base` is the mapped title image of `size` bytes; no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    let (mode, known) = mode_of(std::env::var(SWITCH).ok().as_deref());
    if !known {
        tracing::warn!("water order: {SWITCH} is not one of 1, on, true, yes, 0, off, false, no, probe; taken as on");
    }
    if mode == Mode::Off {
        tracing::info!("water order: off ({SWITCH}=0), nothing placed");
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        tracing::info!("water order: not for this game build (1.0.2.1 only), nothing placed");
        return;
    }
    let tls_redirected = larp_loader::title_tls_index().is_some_and(|i| i != 0);
    // SAFETY: the caller's image.
    if let Err(why) = checks(size, tls_redirected, |at, len| unsafe { image_bytes(base, size, at, len) }) {
        tracing::warn!("water order: left out, nothing placed: {why}");
        return;
    }
    START.get_or_init(Instant::now);
    // Published to the hooks by the gate's Release below.
    MODE.store(mode as u8, Relaxed);
    // Release: pairs with `base()`; stored before the first hook goes in.
    BASE.store(base, Release);
    // SAFETY: the image `checks` passed; no title thread runs yet.
    match unsafe { place(base) } {
        Ok(()) => {
            GATE.activate();
            match mode {
                Mode::Probe => tracing::info!("water order: probe ({SWITCH}=probe): counts how the water pass falls around its rotation, changes nothing"),
                _ => tracing::info!("water order: on ({SWITCH}, default on; =0 turns it off): water disturbers kept in the frame they were made for, the water pass's count reads held"),
            }
        }
        Err(e) => tracing::warn!("water order: a hook could not be placed ({e}); those placed pass straight through, nothing changes"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_words() {
        assert_eq!(mode_of(None), (Mode::On, true));
        assert_eq!(mode_of(Some("")), (Mode::On, true));
        assert_eq!(mode_of(Some("  ")), (Mode::On, true));
        for on in ["1", "on", "TRUE", " yes "] {
            assert_eq!(mode_of(Some(on)), (Mode::On, true), "{on}");
        }
        for off in ["0", "off", "False", "NO"] {
            assert_eq!(mode_of(Some(off)), (Mode::Off, true), "{off}");
        }
        assert_eq!(mode_of(Some("Probe")), (Mode::Probe, true));
        assert_eq!(mode_of(Some("maybe")), (Mode::On, false));
    }

    #[test]
    fn a_branch_reaches_where_its_displacement_points() {
        // e8 07 00 00 00 at 0x100: 0x100 + 5 + 7.
        assert_eq!(site(0x100, [0xe8, 0x07, 0, 0, 0], 0).reaches(), 0x10c);
        // A negative displacement, -0x10: 0x100 + 5 - 0x10.
        assert_eq!(site(0x100, [0xe8, 0xf0, 0xff, 0xff, 0xff], 0).reaches(), 0xf5);
    }

    #[test]
    fn every_hooked_branch_reaches_its_function() {
        let mut n = 0;
        for s in sites() {
            assert_eq!(s.reaches(), s.to, "the branch at {:#x}", s.at);
            assert!(matches!(s.bytes[0], 0xe8 | 0xe9), "{:#x}", s.at);
            n += 1;
        }
        // The pass, the swap, two tail jumps, the locked read, three submissions, seven unlocked reads.
        assert_eq!(n, 15);
        assert_eq!(ROUTE_TAIL.bytes[0], 0xe9);
        assert_eq!(ROTATE_TAIL.bytes[0], 0xe9);
        // Every site is taken over once.
        let mut at: Vec<usize> = sites().map(|s| s.at).collect();
        at.sort_unstable();
        at.dedup();
        assert_eq!(at.len(), 15);
    }

    /// A fake image holding exactly the compared bytes, for `checks`.
    fn fake_image(redirected: bool) -> Vec<u8> {
        let size = 0xab0_0000;
        let mut image = vec![0u8; size];
        for (at, want, _) in VERIFY {
            image[at..at + want.len()].copy_from_slice(want);
        }
        for s in sites() {
            image[s.at..s.at + 5].copy_from_slice(&s.bytes);
        }
        let load: [u8; 9] = if redirected { [0xe8, 1, 2, 3, 4, 0x0f, 0x1f, 0x40, 0x00] } else { LOCK_TLS_LOAD };
        image[LOCK_TLS_LOAD_AT..LOCK_TLS_LOAD_AT + 9].copy_from_slice(&load);
        image
    }

    fn check(image: &[u8], redirected: bool) -> Result<(), String> {
        checks(image.len(), redirected, |at, len| image.get(at..at.checked_add(len)?))
    }

    #[test]
    fn the_checks_take_the_locks_tls_load_as_mapped_or_redirected() {
        let plain = fake_image(false);
        assert_eq!(check(&plain, false), Ok(()));
        assert!(check(&plain, true).is_err(), "a raw load where a redirect was made");
        let redirected = fake_image(true);
        assert_eq!(check(&redirected, true), Ok(()));
        assert!(check(&redirected, false).is_err());
    }

    #[test]
    fn one_byte_off_or_a_short_image_places_nothing() {
        let image = fake_image(false);
        let mut changed = image.clone();
        changed[ROTATE_FN + 3] ^= 1;
        assert!(check(&changed, false).unwrap_err().contains("rotation's lock of A"));
        let mut changed = image.clone();
        changed[COUNT_UNLOCKED_SITES[6].at + 4] ^= 1;
        assert!(check(&changed, false).unwrap_err().contains("0xd30fcf"));
        // An image whose end cuts manager B's fields (B + SELECTOR + 4 =
        // 0xa799af4), all the code being inside it.
        let short = checks(0xa70_0000, false, |at, len| image.get(at..at + len));
        assert!(short.unwrap_err().contains("0xa6fc7e0 lies past the image"));
    }

    #[test]
    fn image_bytes_stay_inside_the_image() {
        let image = [1u8, 2, 3, 4];
        let base = image.as_ptr() as usize;
        // SAFETY: four readable bytes at `base`.
        unsafe {
            assert_eq!(image_bytes(base, 4, 1, 3), Some(&image[1..4]));
            assert_eq!(image_bytes(base, 4, 2, 3), None);
            assert_eq!(image_bytes(base, 4, usize::MAX, 2), None);
        }
    }

    /// A ledger after its first rotation, at swap 1, selectors 1 and 1.
    fn synced() -> Ledger {
        let mut l = Ledger::new();
        assert_eq!(l.rotated(1, [1, 1]), Rotated::Idle);
        l
    }

    #[test]
    fn the_titles_order_until_the_first_rotation() {
        let mut l = Ledger::new();
        assert_eq!(l.pass_end(1, 0, 0, None), End::Native(Why::Unsynced));
        assert_eq!(l.overflow_write(1, 0), OverflowWrite { generation: 0, flush_waiting: false });
    }

    #[test]
    fn a_pass_after_the_rotation_appends_at_once() {
        let mut l = synced();
        assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
        assert_eq!(l.pass_end(1, 1, 1, None), End::Now, "the same pass again keeps its generation");
    }

    #[test]
    fn a_pass_before_its_rotation_waits_for_it() {
        let mut l = synced();
        assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
        // Pass 2 began at swap 2, the rotation of that swap has not run.
        assert_eq!(l.pass_end(2, 2, 2, None), End::Defer);
        assert_eq!(l.rotated(2, [0, 0]), Rotated::Replay);
        // Pass 2 owns generation 2 now: a later pass of swap 2 waits.
        assert_eq!(l.pass_end(3, 2, 2, None), End::Defer);
    }

    #[test]
    fn one_set_waits_at_most() {
        let mut l = synced();
        assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
        assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
        assert_eq!(l.pass_end(3, 1, 1, None), End::Native(Why::Extra));
        assert_eq!(l.rotated(2, [0, 0]), Rotated::Replay);
    }

    #[test]
    fn a_late_rotation_still_replays_the_waiting_set() {
        let mut l = synced();
        assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
        assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
        // Two swaps after the pass began (1 + 1 < 3).
        assert_eq!(l.rotated(3, [0, 0]), Rotated::ReplayLate);
    }

    #[test]
    fn stopped_rotations_append_the_waiting_set_first() {
        let mut l = synced();
        assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
        assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
        // Swap 3: two swaps since the rotation at swap 1.
        assert_eq!(l.pass_end(3, 3, 3, None), End::Stalled { flush_waiting: true });
        assert_eq!(l.pass_end(4, 3, 3, None), End::Stalled { flush_waiting: false });
        assert_eq!(l.rotated(3, [0, 0]), Rotated::Idle, "nothing waits any more");
    }

    #[test]
    fn a_foreign_rotation_appends_the_waiting_set_without_giving_it_the_generation() {
        let mut l = synced();
        assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
        assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
        // The selectors stay 1, 1: not flipped.
        assert_eq!(l.rotated(2, [1, 1]), Rotated::Foreign);
        assert_eq!(l.pass_end(3, 2, 2, None), End::Now, "the generation is free");
        assert_eq!(l.rotated(3, [1, 1]), Rotated::Idle, "nothing waits: nothing to do");
    }

    #[test]
    fn an_overflowing_pass_owns_the_generation_it_wrote_to() {
        let mut l = synced();
        let step = l.overflow_write(1, 1);
        assert_eq!(step, OverflowWrite { generation: 1, flush_waiting: false });
        assert_eq!(l.pass_end(1, 1, 1, Some(1)), End::Native(Why::Overflow));
        assert_eq!(l.pass_end(2, 1, 1, None), End::Defer, "generation 1 is pass 1's");
        // An overflow write with rotations stopped flushes the waiting set first.
        assert_eq!(l.overflow_write(3, 3), OverflowWrite { generation: 1, flush_waiting: true });
    }

    /// For every history of 10 frames (bit set: that frame's pass runs before
    /// its rotation), the ledger gives every closed generation from the
    /// second rotation on exactly one pass, in order. Derived by hand: a late
    /// pass belongs to the generation its rotation opened, an early one to
    /// the next.
    #[test]
    fn every_history_gives_one_pass_per_generation() {
        const FRAMES: u64 = 10;
        for history in 0u32..(1 << FRAMES) {
            let mut l = Ledger::new();
            let mut selector = 0;
            let mut generations: Vec<Vec<u64>> = vec![Vec::new()];
            let mut waiting = None;
            for frame in 0..FRAMES {
                let (swaps, pass) = (frame + 1, frame + 1);
                let early = history & (1 << frame) != 0;
                let run = |l: &mut Ledger, generations: &mut Vec<Vec<u64>>, waiting: &mut Option<u64>| match l.pass_end(pass, swaps, swaps, None) {
                    End::Defer => *waiting = Some(pass),
                    End::Now | End::Native(Why::Unsynced) => generations.last_mut().unwrap().push(pass),
                    other => panic!("history {history:#b}: {other:?}"),
                };
                if early {
                    run(&mut l, &mut generations, &mut waiting);
                }
                selector ^= 1;
                generations.push(Vec::new());
                match l.rotated(swaps, [selector, selector]) {
                    Rotated::Replay => generations.last_mut().unwrap().push(waiting.take().expect("a waiting set")),
                    Rotated::Idle => {}
                    other => panic!("history {history:#b}: {other:?}"),
                }
                if !early {
                    run(&mut l, &mut generations, &mut waiting);
                }
            }
            let closed = &generations[2..generations.len() - 1];
            let mut last = 0;
            for (i, g) in closed.iter().enumerate() {
                assert_eq!(g.len(), 1, "history {history:#b}: generation {} holds {g:?}", i + 2);
                assert!(g[0] > last, "history {history:#b}: {g:?} out of order");
                last = g[0];
            }
        }
    }

    /// The control: in the title's own order (each pass in whatever
    /// generation is current) late, early, late leaves a doubled and an empty
    /// generation, which the probe counts.
    #[test]
    fn the_probe_counts_the_titles_doubled_and_empty_generations() {
        let mut p = Probe::new();
        p.rotated(1);
        // Frame 2: late (after rotation 2). Frame 3: early. Frame 4: late.
        p.rotated(2);
        let o = p.begin(2);
        p.end(o, 3);
        let o = p.begin(3);
        p.end(o, 3);
        p.rotated(3);
        p.rotated(4);
        let o = p.begin(4);
        p.end(o, 3);
        p.rotated(5);
        assert_eq!((p.passes, p.records, p.late, p.early, p.split), (3, 9, 2, 1, 0));
        // Generations 2 (two passes), 3 (none) and 4 (one) closed one swap apart, plus 1 (none).
        assert_eq!((p.closed, p.anomalous), (4, 3));
    }

    #[test]
    fn the_probe_counts_a_pass_a_rotation_ran_inside() {
        let mut p = Probe::new();
        p.rotated(1);
        let o = p.begin(1);
        p.rotated(2);
        p.end(o, 1);
        assert_eq!((p.split, p.late, p.early), (1, 0, 0));
        // Counted once, in the generation it began in.
        p.rotated(3);
        assert_eq!((p.closed, p.anomalous), (2, 1));
    }

    #[test]
    fn the_readers_hold_each_managers_locked_count() {
        let mut r = Readers::ENTERED;
        r.locked_read(Manager::A, 5);
        r.locked_read(Manager::B, 9);
        assert_eq!(r.unlocked_read(Manager::A, 5, true), Read { value: 5, held: true, torn: false });
        assert_eq!(r.unlocked_read(Manager::B, 2, true), Read { value: 9, held: true, torn: true });
        // Probing: the live count goes on, the tear is still counted.
        assert_eq!(r.unlocked_read(Manager::B, 2, false), Read { value: 2, held: true, torn: true });
        // A second locked read replaces the first.
        r.locked_read(Manager::A, 7);
        assert_eq!(r.unlocked_read(Manager::A, 1, true).value, 7);
    }

    #[test]
    fn outside_a_pass_the_live_count_goes_on() {
        let mut idle = Readers::IDLE;
        idle.locked_read(Manager::A, 5);
        assert_eq!(idle.unlocked_read(Manager::A, 3, true), Read { value: 3, held: false, torn: false });
        let entered = Readers::ENTERED;
        assert_eq!(entered.unlocked_read(Manager::B, 3, true), Read { value: 3, held: false, torn: false });
    }

    #[test]
    fn the_readers_scope_puts_back_an_outer_pass() {
        READERS.set(Readers::IDLE);
        {
            let _outer = ReadersScope(READERS.replace(Readers::ENTERED));
            let mut r = READERS.get();
            r.locked_read(Manager::A, 4);
            READERS.set(r);
            {
                let _inner = ReadersScope(READERS.replace(Readers::ENTERED));
                assert_eq!(READERS.get().unlocked_read(Manager::A, 1, true).value, 1);
            }
            assert_eq!(READERS.get().unlocked_read(Manager::A, 1, true).value, 4, "the outer pass's count is back");
        }
        assert_eq!(READERS.get(), Readers::IDLE);
    }

    #[derive(Default)]
    struct Said {
        off: AtomicU64,
        dropped: AtomicU64,
    }

    impl Say for &Said {
        fn off(&self, _: &str) {
            self.off.fetch_add(1, Relaxed);
        }
        fn dropped(&self) {
            self.dropped.fetch_add(1, Relaxed);
        }
    }

    #[test]
    fn the_gate_turns_off_once_and_says_a_left_set_once() {
        let said = Said::default();
        let gate = Gate::new(&said);
        gate.activate();
        assert!(gate.active());
        {
            let mut state = gate.enter(true).expect("entered");
            state.ledger.waiting = Some(Waiting { pass: 1, began: 1 });
            // A second entry while the first is out turns the gate off.
            assert!(gate.enter(true).is_none());
        }
        assert!(!gate.active());
        assert_eq!(said.off.load(Relaxed), 1);
        // The set left waiting is said once, at the guard's drop after off.
        assert_eq!(said.dropped.load(Relaxed), 1);
        gate.turn_off("again");
        {
            let _state = gate.enter(true);
        }
        assert_eq!((said.off.load(Relaxed), said.dropped.load(Relaxed)), (1, 1));
    }

    #[test]
    fn the_gate_turns_off_when_the_locks_are_not_held() {
        let said = Said::default();
        let gate = Gate::new(&said);
        gate.activate();
        assert!(gate.enter(false).is_none());
        assert!(!gate.active());
        assert_eq!((said.off.load(Relaxed), said.dropped.load(Relaxed)), (1, 0));
    }

    #[test]
    fn a_set_still_waiting_when_turned_off_is_said_by_turn_off() {
        let said = Said::default();
        let gate = Gate::new(&said);
        gate.activate();
        {
            let mut state = gate.enter(true).expect("entered");
            state.ledger.waiting = Some(Waiting { pass: 1, began: 1 });
        }
        assert_eq!(said.dropped.load(Relaxed), 0, "on: a waiting set is normal");
        gate.turn_off("test");
        assert_eq!((said.off.load(Relaxed), said.dropped.load(Relaxed)), (1, 1));
    }

    #[test]
    fn the_line_comes_at_most_every_ten_seconds() {
        assert!(line_due(u64::MAX, 0));
        assert!(!line_due(1_000, 10_999));
        assert!(line_due(1_000, 11_000));
    }

    #[test]
    fn the_hooks_keep_their_title_functions_signatures() {
        let _: extern "system" fn(usize, usize, usize, usize) -> usize = pass_hook;
        let _: extern "system" fn(usize, usize, usize, usize) -> usize = submit_hook;
        let _: extern "system" fn(usize, usize) -> usize = route_hook;
        let _: extern "system" fn(usize, usize, usize, usize) -> usize = rotate_hook;
        let _: extern "system" fn(usize, usize, usize, usize) -> usize = swap_hook;
        let _: extern "system" fn(usize) -> usize = pass_outer_hook;
        let _: extern "system" fn(usize) -> i32 = count_locked_hook;
        let _: extern "system" fn(usize) -> i32 = count_unlocked_hook;
    }
}
