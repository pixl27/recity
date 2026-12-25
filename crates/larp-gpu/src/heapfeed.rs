//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyRef};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: Source,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Number of [`Staging`] arena cuts coalesced into this copy, so
    /// [`Staging::taken`] decrements `waiting` once per cut.
    pieces: u32,
    /// With [`coalescing`]: where the same bytes are in cached memory of
    /// ours (a slot of a [`Chunk`]), for the send to merge this copy with
    /// those it touches ([`merged`]); 0 for none.
    slot: usize,
    /// The first and last of the announcements in it, by [`SEQ`].
    first: u64,
    last: u64,
}

/// The upload buffer a queued copy reads: its own reference to it, or, for a
/// lane's block ([`Lane`]), its arena's, which keeps it until the submission
/// that takes the copy has finished (`crate::staging`: an arena is let go
/// only once nothing waits in it and its last submission has finished).
pub(crate) struct Source {
    buffer: std::mem::ManuallyDrop<ID3D12Resource>,
    own: bool,
}

impl Source {
    fn own(buffer: ID3D12Resource) -> Source {
        Source { buffer: std::mem::ManuallyDrop::new(buffer), own: true }
    }

    /// Without a reference of its own (no call into the runtime, and none of
    /// the count all the announcing threads would write).
    fn of_arena(buffer: &ID3D12Resource) -> Source {
        // SAFETY: a copy of the pointer that is never released (`own`), of an
        // arena's buffer, which outlives the copy (the type's text).
        Source { buffer: unsafe { std::mem::transmute_copy(buffer) }, own: false }
    }

    /// A reference to the buffer, for the caller to keep or let go.
    pub(crate) fn into_inner(self) -> ID3D12Resource {
        (*self.buffer).clone()
    }
}

impl std::ops::Deref for Source {
    type Target = ID3D12Resource;
    fn deref(&self) -> &ID3D12Resource {
        &self.buffer
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        if self.own {
            // SAFETY: its own reference, let go once.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.buffer) };
        }
    }
}

/// Numbers the announcements in the order their copies must land: taken
/// under the feed's lock or a lane's, ahead of the bytes' reading.
static SEQ: AtomicU64 = AtomicU64::new(1);

/// How many [`Lane`]s there are: more than the title's announcing threads
/// (its draw-packet and recording workers, about 25), so that few share one.
const LANES: usize = 32;
/// The upload memory a lane cuts its pieces from, cut from the feed's arenas.
const LANE_BLOCK: u64 = 64 << 10;
/// A larger announcement goes the feed's own way.
const LANE_PIECE_MOST: usize = 8 << 10;
/// Sends in a row a lane's block is kept through with nothing cut from it.
const LANE_IDLE_SENDS: u32 = 64;

/// The announcements of one thread (or of a few: the threads take the lanes
/// in turn), behind a lock no other announcing thread asks for. Under the
/// feed's one lock the title's draw-packet jobs, seven or more at once and
/// 6,400 announcements a frame, spent up to half their time waiting for each
/// other (driving, 25/12). An announcement's bytes are read under its lane's
/// lock, and a send takes every lane's lock before it takes from any
/// ([`gather`]), so it finds whole copies, and no announcement it leaves
/// behind is older than one it takes.
#[repr(align(128))]
struct Lane(Mutex<Held>);

struct Held {
    /// The feed's `cards_own`, kept here too.
    cards_own: Vec<(usize, usize)>,
    block: Option<LaneBlock>,
    /// The arenas of blocks with no room left, whose copies the next send takes.
    spent: Vec<usize>,
    queued: Vec<Queued>,
    /// Per [`Event`], copies queued and their bytes, since the last send.
    counts: [u64; 2 * EVENTS],
    counted: bool,
}

/// A lane's block of upload memory.
struct LaneBlock {
    buffer: ID3D12Resource,
    offset: u64,
    data: *mut u8,
    arena: usize,
    used: u64,
    /// Cut from since the last send; and the sends since it last was.
    fresh: bool,
    idle: u32,
}

// SAFETY: the mapping is written under the lane's lock alone; D3D12 objects
// are free-threaded.
unsafe impl Send for LaneBlock {}

static LANE: [Lane; LANES] = [const {
    Lane(Mutex::new(Held {
        cards_own: Vec::new(),
        block: None,
        spent: Vec::new(),
        queued: Vec::new(),
        counts: [0; 2 * EVENTS],
        counted: false,
    }))
}; LANES];

impl Lane {
    fn lock(&self) -> std::sync::MutexGuard<'_, Held> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// `LARP_HEAP_LANES=0`: every announcement under the feed's one lock, as
/// before. 0 not read yet, 1 off, 2 on.
static LANES_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `lanes=0|1` in `LARP_LIVE_FILE` ([`crate::live`]).
pub(crate) fn live_lanes(on: bool) {
    LANES_ON.store(1 + u8::from(on), Ordering::Relaxed);
}

fn lanes_on() -> bool {
    match LANES_ON.load(Ordering::Relaxed) {
        0 => {
            let on = !std::env::var("LARP_HEAP_LANES").is_ok_and(|v| matches!(v.trim(), "0" | "off"));
            let _ = LANES_ON.compare_exchange(0, 1 + u8::from(on), Ordering::Relaxed, Ordering::Relaxed);
            on
        }
        v => v == 2,
    }
}

/// This thread's lane.
fn lane() -> &'static Lane {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local!(static MINE: usize = NEXT.fetch_add(1, Ordering::Relaxed) % LANES);
    // (A thread at its end, its locals gone: any lane will do.)
    &LANE[MINE.try_with(|&i| i).unwrap_or(0)]
}

/// What [`Held::cut`] made of an announcement.
enum Cut {
    Queued,
    /// The lane needs another block.
    NoRoom,
    /// Bytes of the card's own are among it.
    NotOurs,
}

impl Held {
    /// Title bytes `[from, to)` of the heap (which begins at `start`) into
    /// the lane's block, and their copy queued, under the lane's lock.
    fn cut(&mut self, start: usize, from: usize, to: usize, event: Event) -> Cut {
        if self.cards_own.iter().any(|&(a, b)| a < to && from < b) {
            return Cut::NotOurs;
        }
        let len = (to - from) as u64;
        let room = len.next_multiple_of(16);
        let Some(block) = self.block.as_mut().filter(|b| b.used + room <= LANE_BLOCK) else { return Cut::NoRoom };
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let (offset, at) = (block.offset + block.used, (from - start) as u64);
        // SAFETY: inside the block's mapping, cut for this piece here.
        let data = unsafe { block.data.add(block.used as usize) };
        block.used += room;
        (block.fresh, block.idle) = (true, 0);
        take(from, data, to - from);
        match self.queued.last_mut() {
            Some(prev)
                if prev.last + 1 == seq
                    && *prev.buffer == block.buffer
                    && prev.offset + prev.len == offset
                    && prev.at + prev.len == at =>
            {
                prev.len += len;
                prev.last = seq;
            }
            _ => self.queued.push(Queued {
                buffer: Source::of_arena(&block.buffer),
                offset,
                arena: Some(block.arena),
                at,
                len,
                // (The block is counted in its arena, not its pieces.)
                pieces: 0,
                slot: 0,
                first: seq,
                last: seq,
            }),
        }
        self.counts[2 * event as usize] += 1;
        self.counts[2 * event as usize + 1] += len;
        self.counted = true;
        if !QUEUED.load(Ordering::Relaxed) {
            QUEUED.store(true, Ordering::Release);
        }
        Cut::Queued
    }
}

/// An announcement of title bytes `[from, to)`, all of them the heap's (which
/// begins at `start`) and few, through this thread's lane. False: not taken,
/// the feed's own way has it (bytes of the card's own among them, or no
/// upload memory ready).
fn lane_written(start: usize, from: usize, to: usize, event: Event) -> bool {
    let lane = lane();
    let cut = lane.lock().cut(start, from, to, event);
    match cut {
        Cut::Queued => return true,
        Cut::NotOurs => return false,
        Cut::NoRoom => {}
    }
    // The feed's lock is never asked for with a lane's held: a send holds the
    // feed's and asks for the lanes'.
    let Some(block) = new_block() else { return false };
    let mut held = lane.lock();
    if let Some(old) = held.block.replace(block) {
        held.spent.push(old.arena);
    }
    matches!(held.cut(start, from, to, event), Cut::Queued)
}

/// A lane's next block, if the feed's arenas have room for it.
fn new_block() -> Option<LaneBlock> {
    let piece = feed().staging.cut(LANE_BLOCK).ok()?;
    Some(LaneBlock { buffer: piece.buffer, offset: piece.offset, data: piece.data, arena: piece.arena?, used: 0, fresh: false, idle: 0 })
}

/// Under the feed's lock, for submission `number`: every copy queued, the
/// feed's and the lanes', in the order announced; their upload memory taken
/// by `number`.
fn gather(feed: &mut Feed, number: u64) -> Vec<Queued> {
    let mut lanes: [_; LANES] = std::array::from_fn(|i| LANE[i].lock());
    wait_taken();
    QUEUED.store(false, Ordering::Release);
    let queued = std::mem::take(&mut feed.queued);
    take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| feed.staging.taken(arena, number));
    let mut runs: Vec<Vec<Queued>> = Vec::with_capacity(LANES + 1);
    if !queued.is_empty() {
        runs.push(queued);
    }
    for held in &mut lanes {
        let held = &mut **held;
        for arena in held.spent.drain(..) {
            feed.staging.taken(Some(arena), number);
        }
        if let Some(block) = &mut held.block {
            if block.fresh {
                feed.staging.sent(block.arena, number);
                block.fresh = false;
            } else {
                block.idle += 1;
                if block.idle > LANE_IDLE_SENDS {
                    // (Its copies went with sends noted then.)
                    feed.staging.taken(Some(block.arena), 0);
                    held.block = None;
                }
            }
        }
        if !held.queued.is_empty() {
            let next = Vec::with_capacity(held.queued.len());
            runs.push(std::mem::replace(&mut held.queued, next));
        }
        if std::mem::take(&mut held.counted) {
            for (i, n) in held.counts.iter_mut().enumerate() {
                count(i, std::mem::take(n));
            }
        }
    }
    drop(lanes);
    in_order(runs)
}

/// `runs`, each in the order announced, as one in that order.
fn in_order(mut runs: Vec<Vec<Queued>>) -> Vec<Queued> {
    if runs.len() < 2 {
        return runs.pop().unwrap_or_default();
    }
    let mut out = Vec::with_capacity(runs.iter().map(Vec::len).sum());
    let mut heads: Vec<(u64, std::vec::IntoIter<Queued>)> =
        runs.into_iter().map(|run| (run.first().map_or(u64::MAX, |q| q.first), run.into_iter())).collect();
    while let Some(k) = (0..heads.len()).min_by_key(|&k| heads[k].0) {
        let (first, run) = &mut heads[k];
        match run.next() {
            Some(q) => out.push(q),
            None => break,
        }
        match run.as_slice().first() {
            Some(q) => *first = q.first,
            None => drop(heads.swap_remove(k)),
        }
    }
    out
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    queued: Vec<Queued>,
    staging: Staging,
    /// With [`coalescing`]: the slots of the small pieces queued.
    scratch: Scratch,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    queued: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    scratch: Scratch { used: Vec::new(), room: 0, free: Vec::new(), short: (0, 0) },
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
    // (The feed's lock let go above.)
    crate::host::reap_buffers(released);
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours, or a slot of [`Scratch`]). The source lies in the heap's range,
/// which the runtime's views showed whole when the card buffer was made and
/// which stays reserved for the run, so it is read where it is; a fault all
/// the same goes to the kernel's read, and a range the kernel cannot read
/// either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is memory of ours of `len` bytes (mapped upload memory
    // or a slot), written only by this thread.
    let into = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    if !crate::host::read_title(src as *const u8, into) {
        into.fill(0);
    }
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination. With [`coalescing`], a copy with a
    /// slot folds only into one with a slot that its slot follows in the same
    /// chunk, and one without only into one without ([`slots_follow`]): a
    /// queued copy's bytes are in its slot whole, or it has none.
    fn push_queued(&mut self, buffer: ID3D12Resource, offset: u64, arena: Option<usize>, at: u64, len: u64, slot: usize) {
        // (One a lane was given since lies between the two: not joined.)
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        if let Some(prev) = self.queued.last_mut()
            && prev.last + 1 == seq
            && slots_follow(prev.slot, prev.len, slot, slot != 0 && self.scratch.starts_chunk(slot))
            && *prev.buffer == buffer
            && let Some(merged_len) =
                can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
        {
            prev.len = merged_len;
            prev.pieces += 1;
            prev.last = seq;
            return;
        }
        let was_empty = self.queued.is_empty();
        self.queued.push(Queued { buffer: Source::own(buffer), offset, arena, at, len, pieces: 1, slot, first: seq, last: seq });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Upload memory for title bytes `[from, to)` of the heap; with
    /// [`coalescing`], a piece of at most [`SMALL_MOST`] bytes cut from an
    /// arena also gets a slot of cached memory, which its bytes are taken
    /// into first ([`taken_into`]), or null. (A piece in a buffer of its own
    /// gets none: it is never merged, and its buffer is retired with the
    /// send as before.) Nothing queued. `Err` as [`Feed::queue`].
    fn cut_for(&mut self, from: usize, to: usize, made: &mut Option<Made>) -> Result<(Piece, *mut u8), Want> {
        let len = (to - from) as u64;
        let piece = self.staging.cut_from(len, made)?;
        let slot = if len <= SMALL_MOST && coalescing() && piece.arena.is_some() {
            self.scratch.cut(len as usize)
        } else {
            std::ptr::null_mut()
        };
        Ok((piece, slot))
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<(), Want> {
        let len = (to - from) as u64;
        let (Piece { buffer, offset, data, arena }, slot) = self.cut_for(from, to, made)?;
        // With the check: taken into the model, and from there into the
        // upload memory (write-combined: not read back) and the slot.
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `data` is mapped upload memory of `to - from` bytes,
            // and `slot` (if any) a slot of as many, apart from the model.
            unsafe {
                std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from);
                if !slot.is_null() {
                    std::ptr::copy_nonoverlapping(beside.as_ptr(), slot, to - from);
                }
            }
            self.push_queued(buffer, offset, arena, (from - start) as u64, len, slot as usize);
            return Ok(());
        }
        taken_into(from, data, slot, to - from);
        self.push_queued(buffer, offset, arena, (from - start) as u64, len, slot as usize);
        Ok(())
    }

    /// [`Feed::queue`] for an announcement: the upload memory of title bytes
    /// `[from, to)` cut and their copy queued under the lock, the bytes left
    /// for the caller to take with the lock let go (`takes`, counted in
    /// [`TAKING`] until taken). With the check, or with `takes` full, the
    /// bytes are taken here, as [`Feed::queue`] does.
    fn reserve(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>, takes: &mut Takes) -> Result<(), Want> {
        #[cfg(feature = "diagnostics")]
        if self.model.is_some() {
            return self.queue(start, from, to, made);
        }
        if takes.n == takes.items.len() {
            return self.queue(start, from, to, made);
        }
        let len = (to - from) as u64;
        let (Piece { buffer, offset, data, arena }, slot) = self.cut_for(from, to, made)?;
        TAKING.fetch_add(1, Ordering::Relaxed);
        takes.items[takes.n] = (from, data as usize, slot as usize, to - from);
        takes.n += 1;
        self.push_queued(buffer, offset, arena, (from - start) as u64, len, slot as usize);
        Ok(())
    }
}

/// Whether a piece with slot `slot` (0: none) may fold into the queued copy
/// before it, of slot `prev_slot` and `prev_len` bytes, as far as slots go
/// ([`Feed::push_queued`]): neither has one (as always without
/// [`coalescing`]), or the piece's slot begins where the copy's bytes end in
/// its slot, in the same chunk (`starts_chunk`: the piece's slot begins a
/// chunk, so that no fold reaches over the end of one).
fn slots_follow(prev_slot: usize, prev_len: u64, slot: usize, starts_chunk: bool) -> bool {
    if slot == 0 {
        return prev_slot == 0;
    }
    prev_slot != 0 && prev_slot.checked_add(prev_len as usize) == Some(slot) && !starts_chunk
}

/// Title bytes `[from, from + len)` taken into upload memory `data`; with a
/// slot (not null), into the slot first and from there into `data`, so that
/// both hold the same bytes, taken once.
fn taken_into(from: usize, data: *mut u8, slot: *mut u8, len: usize) {
    if slot.is_null() {
        take(from, data, len);
        return;
    }
    take(from, slot, len);
    // SAFETY: a slot and upload memory of `len` bytes each, apart.
    unsafe { std::ptr::copy_nonoverlapping(slot, data, len) };
}

/// Copies queued whose bytes their announcement takes with the feed's lock
/// let go ([`Feed::reserve`]): a send waits, under the lock, until there are
/// none ([`wait_taken`]). An announcement held all the others while it copied
/// its bytes under the lock (one run's profile: half the time of the
/// announcing threads, the title's draw-packet jobs, in the lock's wait).
static TAKING: AtomicU64 = AtomicU64::new(0);

/// The bytes an announcement takes with the lock let go: (title address,
/// upload memory, slot or 0 ([`Feed::place`]), bytes).
struct Takes {
    items: [(usize, usize, usize, usize); 8],
    n: usize,
}

impl Takes {
    fn new() -> Self {
        Takes { items: [(0, 0, 0, 0); 8], n: 0 }
    }

    /// Takes the bytes, then counts them taken: the release orders the
    /// copies (and drains the write-combined stores) before a send's look.
    fn take_all(&mut self) {
        if self.n == 0 {
            return;
        }
        for &(from, data, slot, len) in &self.items[..self.n] {
            taken_into(from, data as *mut u8, slot as *mut u8, len);
        }
        TAKING.fetch_sub(self.n as u64, Ordering::Release);
        self.n = 0;
    }
}

/// Under the feed's lock, ahead of a send: waits until every copy queued has
/// its bytes ([`TAKING`]). No copy is queued meanwhile (the lock is held),
/// and the announcements that queued them take their bytes with no lock.
fn wait_taken() {
    let mut spins = 0u32;
    while TAKING.load(Ordering::Acquire) != 0 {
        spins += 1;
        if spins < 128 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// A piece of at most this many bytes gets a slot ([`coalescing`]): the
/// announcements' pieces are cache write-backs of about 2 KB on average.
const SMALL_MOST: u64 = 4096;
/// The bytes of one merged copy at most ([`plan`]): its upload memory is
/// always an arena's piece (`crate::staging`, 4 MiB at most), which the copy
/// pump takes too.
const MERGED_MOST: u64 = 256 << 10;
/// The bytes of one send's merged copies at most ([`merged`]): they take
/// upload memory a second time (their pieces' was cut at the announcement)
/// and are copied again on the sending thread, so a send of many touching
/// small pieces (a load) is bounded; the blocks past it leave their copies
/// as they are ([`blocks_within`]).
const MERGED_SEND_MOST: u64 = 1 << 20;
/// Bytes of a [`Chunk`].
const CHUNK: usize = 1 << 20;
/// Chunks made at most ([`CHUNKS`]): 16 MiB of the PC's memory.
const CHUNKS_MOST: usize = 16;

/// `LARP_HEAP_COALESCE=1`: the pieces of at most [`SMALL_MOST`] bytes an
/// announcement queues are also taken into a slot of cached memory of ours
/// ([`Feed::place`]), and at each send those that touch or overlap in the
/// card buffer go up as one copy built from those slots ([`merged`]). No byte
/// the title did not announce is read or copied. Read once. Not with the copy
/// pump ([`copy_pump_asked`]): its sends and the submissions' reach the copy
/// queue in no set order (TASKS.md, `COPY_ORDER`), and merging, which makes
/// the pump's sends longer, would make a late one more likely.
fn coalescing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("LARP_HEAP_COALESCE").is_some_and(|v| v == "1");
        let pump = copy_pump_asked();
        if asked && let Some(us) = pump {
            tracing::warn!(
                "LARP_HEAP_COALESCE=1 is not taken with LARP_COPY_PUMP={us}: the pump's sends and the submissions' reach the \
                 copy queue in no set order, and merging would make a late one more likely; the fed graphics heap's copies \
                 go up as queued"
            );
        }
        let on = asked && pump.is_none();
        if on {
            tracing::info!(
                "the fed graphics heap: pieces of at most {SMALL_MOST} bytes are also taken into cached memory, and at each \
                 send those that touch or overlap in the heap go up as one copy of at most {} KiB, built from those bytes \
                 in the order announced, at most {} KiB of such copies a send; a piece that shares a byte with a copy \
                 that has no cached slot (a larger one, or one that found none) stays as it is (LARP_HEAP_COALESCE=1)",
                MERGED_MOST >> 10,
                MERGED_SEND_MOST >> 10
            );
        }
        on
    })
}

/// What keeps the lanes out: merging by slots ([`coalescing`]) and the
/// diagnostics' model are of the feed's one lock.
fn one_lock() -> bool {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        return true;
    }
    coalescing()
}

/// The copy pump's period where `LARP_COPY_PUMP` asks for it, read as
/// `crate::host::start_copy_pump` reads it (microseconds, 200 or more).
fn copy_pump_asked() -> Option<u64> {
    std::env::var("LARP_COPY_PUMP").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&us| us >= 200)
}

/// `LARP_HEAP_GAP` (vodka's bridging of gaps between small pieces with
/// title memory) is not in this build: said once, so that a run asking for
/// it is not taken for one that had it. A bridged byte is one the title did
/// not announce: the card buffer may hold the card's own write there (what
/// shaders write in the fed heap stays in its card buffer with no record of
/// where, `crate::shadow` `Shadow::gpu_writes`, and the title's copies into
/// the heap are made on the card, `crate::list` `copy_owned`), which title
/// memory never holds.
fn gap_asked() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        if let Some(v) = std::env::var_os("LARP_HEAP_GAP").filter(|v| !v.is_empty() && v != "0") {
            tracing::warn!(
                "LARP_HEAP_GAP={} is ignored: this build never copies a byte of the fed heap the title did not announce (the \
                 card can write the heap outside its own ranges with no record of where); LARP_HEAP_COALESCE=1 merges \
                 touching and overlapping pieces only",
                v.to_string_lossy()
            );
        }
    });
}

/// Cached memory of ours for small pieces' bytes ([`Scratch`]), [`CHUNK`]
/// bytes, never moved while slots of it are queued, written and read through
/// raw pointers alone.
struct Chunk(std::ptr::NonNull<u8>);

// SAFETY: plain memory of ours; its slots are written by the announcement
// that cut them and read by the send that took them, ordered by the feed's
// lock and [`TAKING`] (`wait_taken`).
unsafe impl Send for Chunk {}

const CHUNK_LAYOUT: std::alloc::Layout = match std::alloc::Layout::from_size_align(CHUNK, 64) {
    Ok(layout) => layout,
    Err(_) => panic!("the chunk layout"),
};

/// Chunks made and not dropped (at most [`CHUNKS_MOST`]).
static CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Chunks whose slots a send has read ([`recycle`]), for the next cuts
/// ([`Scratch::cut`] takes them without waiting).
static SPENT: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());

impl Chunk {
    fn new() -> Option<Chunk> {
        // SAFETY: a layout of nonzero size.
        std::ptr::NonNull::new(unsafe { std::alloc::alloc(CHUNK_LAYOUT) }).map(Chunk)
    }

    /// Where offset `at` (below [`CHUNK`]) of it is.
    fn at(&self, at: usize) -> *mut u8 {
        debug_assert!(at < CHUNK);
        // SAFETY: inside the allocation.
        unsafe { self.0.as_ptr().add(at) }
    }
}

impl Drop for Chunk {
    fn drop(&mut self) {
        // SAFETY: allocated by `Chunk::new` with this layout, dropped once.
        unsafe { std::alloc::dealloc(self.0.as_ptr(), CHUNK_LAYOUT) };
        CHUNKS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The slots of the small pieces queued since the last send ([`coalescing`]),
/// cut under the feed's lock; the bytes go in with the lock let go, as into
/// upload memory ([`Takes`]). A send takes the chunks with the copies
/// ([`take_slots`]) and gives them back once it has read them ([`recycle`]).
struct Scratch {
    /// Chunks cut from since the last send; slots are cut from the last.
    used: Vec<Chunk>,
    /// Bytes left in the last of `used`.
    room: usize,
    /// Chunks to cut from next.
    free: Vec<Chunk>,
    /// Small pieces that found no chunk since the last send, and their bytes:
    /// they go up as they are, and the send makes more chunks.
    short: (u64, u64),
}

impl Scratch {
    /// A slot of `len` bytes (at most [`SMALL_MOST`]; cut on 16), or null
    /// where no chunk is free. Makes no chunk: under the feed's lock (the
    /// list of chunks in use may grow, as the queue of copies does).
    fn cut(&mut self, len: usize) -> *mut u8 {
        let need = len.max(1).next_multiple_of(16);
        if need > self.room {
            // (Swapped, not appended: no allocation under the lock.)
            if self.free.is_empty()
                && let Ok(mut spent) = SPENT.try_lock()
            {
                std::mem::swap(&mut self.free, &mut *spent);
            }
            let Some(chunk) = self.free.pop() else {
                self.short.0 += 1;
                self.short.1 += len as u64;
                return std::ptr::null_mut();
            };
            self.used.push(chunk);
            self.room = CHUNK;
        }
        let at = CHUNK - self.room;
        self.room -= need;
        self.used.last().map_or(std::ptr::null_mut(), |chunk| chunk.at(at))
    }

    /// Whether slot `slot` (the last cut) is the first of its chunk.
    fn starts_chunk(&self, slot: usize) -> bool {
        self.used.last().is_some_and(|chunk| chunk.at(0) as usize == slot)
    }
}

/// What a send took of the slots under the feed's lock: the chunks the slots
/// of its copies are in, and the pieces that found none ([`Scratch`]).
struct Slots {
    chunks: Vec<Chunk>,
    short: (u64, u64),
}

/// Under the feed's lock, with the copies queued taken: their slots' chunks
/// (nothing to take without [`coalescing`]).
fn take_slots(feed: &mut Feed) -> Slots {
    feed.scratch.room = 0;
    Slots { chunks: std::mem::take(&mut feed.scratch.used), short: std::mem::take(&mut feed.scratch.short) }
}

/// The chunks of a send whose slots are read go back for the next cuts
/// ([`SPENT`]); where pieces found none, more are made, up to
/// [`CHUNKS_MOST`]. With no lock of the feed's held.
fn recycle(mut chunks: Vec<Chunk>, short: (u64, u64)) {
    if short.0 > 0 {
        for _ in 0..(short.1 as usize).div_ceil(CHUNK).max(1) {
            if CHUNKS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < CHUNKS_MOST).then_some(n + 1)).is_err() {
                break;
            }
            match Chunk::new() {
                Some(chunk) => chunks.push(chunk),
                None => {
                    CHUNKS.fetch_sub(1, Ordering::Relaxed);
                    break;
                }
            }
        }
    }
    if !chunks.is_empty() {
        SPENT.lock().unwrap_or_else(|e| e.into_inner()).append(&mut chunks);
    }
}

/// One copy a send's merging makes ([`plan`]): `[at, at + len)` of the card
/// buffer, from its pieces `members[from..to]` of the [`Plan`]; `overlap`:
/// some of them share bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    at: u64,
    len: u64,
    from: u32,
    to: u32,
    overlap: bool,
}

/// What a send's merging makes of its copies ([`plan`]).
#[derive(Debug, Default)]
struct Plan {
    /// By where they go, apart.
    blocks: Vec<Block>,
    /// The pieces of each block, as indices among the send's copies, in the
    /// order queued.
    members: Vec<u32>,
    /// Copies with a slot kept apart: they share bytes, directly or through
    /// other such copies, with a copy that has none.
    apart: u64,
}

/// Of `n` copies in the order queued (`span(i)`: where in the card buffer,
/// how many bytes, whether its bytes are in a slot), those that go up as one
/// copy each, and of which copies:
///
/// - the copies are grouped by the bytes they share, directly or through
///   others of the group (sorted by where they go, a copy that begins before
///   the furthest byte of those before it is of their group);
/// - a group with a copy that has no slot (a large one, or a small one that
///   found no chunk) stays as it is: merged, its slotted copies would move
///   across that copy, and of a byte both write the later must stay last;
/// - groups of slotted copies that touch are joined while their span stays
///   within `most`; a group alone longer than that is cut in windows of
///   `most` bytes, each built from the copies that lie in it; a lone copy
///   stays as it is.
///
/// A block shares no byte with any copy outside it nor with another block,
/// so where it goes among the send's copies changes no byte; every byte of
/// it lies in one of its copies, so no byte the title did not announce goes
/// up. (vodka's `partition_overlapping_small_writes`, with the order in the
/// queue for its sequence numbers and no epochs: a copy kept apart goes up
/// where it was queued.)
fn plan(n: usize, span: impl Fn(usize) -> (u64, u64, bool), most: u64) -> Plan {
    let mut plan = Plan::default();
    let mut order: Vec<(u64, u64, u32, bool)> = (0..n)
        .filter_map(|i| {
            let (at, len, slot) = span(i);
            (len > 0).then(|| (at, at.saturating_add(len), i as u32, slot))
        })
        .collect();
    if order.iter().filter(|o| o.3).count() < 2 {
        return plan;
    }
    order.sort_unstable_by_key(|&(at, _, i, _)| (at, i));
    // The groups: [first, last) of `order`, where they begin and the
    // furthest byte they reach, and whether every copy of it has a slot.
    let mut groups: Vec<(u64, u64, usize, usize, bool)> = Vec::new();
    let mut k = 0;
    while k < order.len() {
        let (at, mut reach, _, mut slots) = order[k];
        let mut j = k + 1;
        while j < order.len() && order[j].0 < reach {
            reach = reach.max(order[j].1);
            slots &= order[j].3;
            j += 1;
        }
        if !slots {
            plan.apart += order[k..j].iter().filter(|o| o.3).count() as u64;
        }
        groups.push((at, reach, k, j, slots));
        k = j;
    }
    let most = most.max(1);
    let mut g = 0;
    while g < groups.len() {
        let (at, mut end, first, mut last, slots) = groups[g];
        g += 1;
        if !slots {
            continue;
        }
        let mut overlap = last - first > 1;
        while let Some(&(next, reach, a, b, true)) = groups.get(g)
            && next == end
            && reach - at <= most
        {
            end = reach;
            overlap |= b - a > 1;
            last = b;
            g += 1;
        }
        if last - first < 2 {
            continue;
        }
        let mut from = at;
        while from < end {
            let to = end.min(from.saturating_add(most));
            let first_member = plan.members.len();
            plan.members.extend(order[first..last].iter().filter(|o| o.0 < to && o.1 > from).map(|o| o.2));
            plan.members[first_member..].sort_unstable();
            plan.blocks.push(Block {
                at: from,
                len: to - from,
                from: first_member as u32,
                to: plan.members.len() as u32,
                overlap,
            });
            from = to;
        }
    }
    plan
}

/// Writes block `block`'s bytes at `out`: of each of its pieces (`piece(i)`:
/// where it goes, its bytes, its slot), in the order queued, the bytes that
/// lie in the block, so that where two pieces write a byte the later one's
/// is there. Where pieces overlap the block is built in `temp` (cached
/// memory, kept from send to send: only its room is used, neither zeroed nor
/// read before written, as every byte of a block lies in one of its pieces,
/// [`plan`]) and written at `out` in one pass: `out` is upload memory,
/// write-combined, never read.
///
/// # Safety
/// `out` is writable for `block.len` bytes, apart from `temp` and the slots;
/// each piece's slot is readable for its bytes; `members` cover the block.
unsafe fn assemble(
    block: &Block,
    members: &[u32],
    piece: impl Fn(usize) -> (u64, u64, *const u8),
    out: *mut u8,
    temp: &mut Vec<u8>,
) {
    let end = block.at + block.len;
    let into = if block.overlap {
        temp.clear();
        temp.reserve(block.len as usize);
        temp.as_mut_ptr()
    } else {
        out
    };
    for &m in members {
        let (at, len, slot) = piece(m as usize);
        let (from, to) = (at.max(block.at), at.saturating_add(len).min(end));
        if from >= to {
            continue;
        }
        // SAFETY: by the contract; `[from, to)` lies in the piece and in
        // the block.
        unsafe {
            std::ptr::copy_nonoverlapping(
                slot.add((from - at) as usize),
                into.add((from - block.at) as usize),
                (to - from) as usize,
            )
        };
    }
    if block.overlap {
        // SAFETY: by the contract.
        unsafe { std::ptr::copy_nonoverlapping(temp.as_ptr(), out, block.len as usize) };
    }
}

/// Which of `n` copies go up inside the first `made` blocks of `plan` (the
/// others' upload memory could not be cut): a copy goes up inside blocks
/// only if every block it has bytes in was made; otherwise it goes up as it
/// is, and the blocks made, sent after it, hold the last bytes of theirs.
fn absorbed(plan: &Plan, made: usize, n: usize) -> Vec<bool> {
    // 0: in no block; 1: in blocks made alone; 2: in a block not made.
    let mut state = vec![0u8; n];
    for (k, block) in plan.blocks.iter().enumerate() {
        for &m in &plan.members[block.from as usize..block.to as usize] {
            let s = &mut state[m as usize];
            if k >= made {
                *s = 2;
            } else if *s == 0 {
                *s = 1;
            }
        }
    }
    state.into_iter().map(|s| s == 1).collect()
}

/// Of `n` copies in the order queued, how many would go up without
/// [`coalescing`] (the merge line's "copies before"): there, a piece folds
/// into the copy before it wherever both follow in upload memory and in the
/// card buffer; with it, slotted pieces fold only where their slots follow
/// too ([`slots_follow`]), so `joins(a, b)` (copy `b` follows copy `a` in
/// both) finds the folds it gave up. The copy before ends where its last
/// piece does either way, so the test against it is the same.
fn unfolded(n: usize, joins: impl Fn(usize, usize) -> bool) -> u64 {
    (0..n).filter(|&b| b == 0 || !joins(b - 1, b)).count() as u64
}

/// How many of `blocks`, from the first, fit in `most` bytes together
/// ([`MERGED_SEND_MOST`]): those a send makes; the others leave their copies
/// as they are ([`absorbed`] with that many made).
fn blocks_within(blocks: &[Block], most: u64) -> usize {
    let mut sum = 0u64;
    blocks
        .iter()
        .take_while(|block| {
            sum = sum.saturating_add(block.len);
            sum <= most
        })
        .count()
}

/// Since the last line, with [`coalescing`]: sends that took slots, their
/// copies before and after merging, the copies merged and the copies they
/// made, the bytes copied again from slots, the slotted copies kept apart
/// ([`Plan::apart`]), the small pieces that found no slot, the blocks that
/// found no upload memory, the microseconds of the sends' merging, and the
/// blocks past a send's [`MERGED_SEND_MOST`].
static MERGE: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const M_SENDS: usize = 0;
const M_BEFORE: usize = 1;
const M_AFTER: usize = 2;
const M_MERGED: usize = 3;
const M_BLOCKS: usize = 4;
const M_BYTES: usize = 5;
const M_APART: usize = 6;
const M_NO_SLOT: usize = 7;
const M_NO_UPLOAD: usize = 8;
const M_US: usize = 9;
const M_OVER: usize = 10;

/// What goes up of a send, in order ([`merge_send`]): one of its copies as
/// queued (its index among them), or a block put together from some of them,
/// with its upload memory.
#[derive(Debug)]
enum Up<P> {
    Copy(usize),
    Block(Block, P),
}

/// A send's merging ([`merge_send`]): what goes up, in order; the blocks
/// planned, those within the send's limit, and those made; the slotted
/// copies kept apart ([`Plan::apart`]).
struct MergedSend<P> {
    up: Vec<Up<P>>,
    planned: usize,
    within: usize,
    made: usize,
    apart: u64,
}

/// The whole of [`merged`] but the feed's lock and the card's memory, so
/// that a test runs it as it is: of copies `spans` (where in the card buffer,
/// bytes, slot or 0) in the order queued, the plan ([`plan`], blocks of at
/// most `most` bytes); the blocks that fit in `send_most` ([`blocks_within`])
/// given upload memory by `cut` (for each, what the piece is and where its
/// bytes go; for those from the first only, fewer where it ran out); their
/// bytes put together there from the slots ([`assemble`]); and what goes up:
/// the copies not inside blocks made, in the order queued, then the blocks.
///
/// # Safety
/// Each nonzero slot is readable for its copy's bytes; each place `cut` gives
/// is writable for its block's bytes, apart from the slots.
unsafe fn merge_send<P>(
    spans: &[(u64, u64, usize)],
    most: u64,
    send_most: u64,
    cut: impl FnOnce(&[Block]) -> Vec<(P, *mut u8)>,
) -> MergedSend<P> {
    let plan = plan(spans.len(), |i| (spans[i].0, spans[i].1, spans[i].2 != 0), most);
    let within = blocks_within(&plan.blocks, send_most);
    let mut cuts = if within > 0 { cut(&plan.blocks[..within]) } else { Vec::new() };
    cuts.truncate(within);
    // Where overlapping pieces are put together ([`assemble`]): up to
    // [`MERGED_MOST`] bytes, kept on the sending thread.
    thread_local! {
        static TEMP: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    TEMP.with_borrow_mut(|temp| {
        for (block, &(_, out)) in plan.blocks.iter().zip(&cuts) {
            let members = &plan.members[block.from as usize..block.to as usize];
            // SAFETY: by the contract; a block's members cover it ([`plan`]).
            unsafe { assemble(block, members, |i| (spans[i].0, spans[i].1, spans[i].2 as *const u8), out, temp) };
        }
    });
    let made = cuts.len();
    let gone = absorbed(&plan, made, spans.len());
    let mut up = Vec::with_capacity(spans.len() + made);
    up.extend(gone.iter().enumerate().filter(|&(_, &gone)| !gone).map(|(i, _)| Up::Copy(i)));
    up.extend(plan.blocks.iter().zip(cuts).map(|(block, (piece, _))| Up::Block(*block, piece)));
    MergedSend { up, planned: plan.blocks.len(), within, made, apart: plan.apart }
}

/// A send's copies, taken under the feed's lock with their slots' chunks
/// ([`take_slots`]), with the copies that touch or overlap in the card buffer
/// and have slots as one copy each ([`merge_send`]), with no lock held: the
/// blocks' upload memory is cut from the feed's arenas in one short section
/// of the lock, taken by submission `number` there; their bytes are put
/// together from the slots after it. A block whose upload memory is not there
/// (an arena would have to be made, which is not done under the lock) leaves
/// its copies as they are, as do the blocks past [`MERGED_SEND_MOST`]. The
/// copies merged are dropped (their upload memory was taken by `number` with
/// the others); the others keep their order, and the blocks go after them.
fn merged(queued: Vec<Queued>, slots: Slots, number: u64) -> Vec<Queued> {
    let began = std::time::Instant::now();
    let spans: Vec<(u64, u64, usize)> = queued.iter().map(|q| (q.at, q.len, q.slot)).collect();
    // SAFETY: the slots of the send's copies are in `slots.chunks`, held
    // until `recycle` below, and hold their bytes (the send waited for them,
    // `wait_taken`); a piece cut is upload memory for its block's bytes.
    let sent = unsafe {
        merge_send(&spans, MERGED_MOST, MERGED_SEND_MOST, |blocks| {
            let mut cuts = Vec::with_capacity(blocks.len());
            let mut feed = feed();
            for block in blocks {
                let Ok(piece) = feed.staging.cut(block.len) else { break };
                feed.staging.taken(piece.arena, number);
                let data = piece.data;
                cuts.push((piece, data));
            }
            cuts
        })
    };
    let before = queued.len();
    // The copies that would have gone up without the slots.
    let unslotted = unfolded(before, |a, b| {
        let (p, q) = (&queued[a], &queued[b]);
        *p.buffer == *q.buffer
            && can_coalesce_span(p.arena, p.offset, p.at, p.len, p.pieces, q.arena, q.offset, q.at, q.len).is_some()
    });
    let mut out = Vec::with_capacity(sent.up.len());
    let mut bytes = 0;
    let mut queued = queued.into_iter().enumerate();
    for up in sent.up {
        match up {
            Up::Copy(i) => {
                if let Some((_, mut q)) = queued.find(|&(k, _)| k == i) {
                    // Its slot's chunk goes back below (`recycle`): not
                    // pointed at.
                    q.slot = 0;
                    out.push(q);
                }
            }
            Up::Block(block, Piece { buffer, offset, arena, .. }) => {
                bytes += block.len;
                let buffer = Source::own(buffer);
                out.push(Queued { buffer, offset, arena, at: block.at, len: block.len, pieces: 1, slot: 0, first: 0, last: 0 });
            }
        }
    }
    let pieces_merged = before - (out.len() - sent.made);
    let (blocks, within, plan_blocks, apart) = (sent.made, sent.within, sent.planned, sent.apart);
    recycle(slots.chunks, slots.short);
    for (at, n) in [
        (M_SENDS, 1),
        (M_BEFORE, unslotted),
        (M_AFTER, out.len() as u64),
        (M_MERGED, pieces_merged as u64),
        (M_BLOCKS, blocks as u64),
        (M_BYTES, bytes),
        (M_APART, apart),
        (M_NO_SLOT, slots.short.0),
        (M_NO_UPLOAD, (within - blocks) as u64),
        (M_US, began.elapsed().as_micros() as u64),
        (M_OVER, (plan_blocks - within) as u64),
    ] {
        MERGE[at].fetch_add(n, Ordering::Relaxed);
    }
    out
}

/// Behind [`line`], with [`coalescing`]: what the sends' merging did.
fn merge_line(frames: f64) {
    let c = MERGE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if !coalescing() || c[M_SENDS] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's merging (LARP_HEAP_COALESCE) per frame: {:.1} sends of {:.1} copies (as without the switch) \
         sent as {:.1}: {:.1} queued copies that touch or overlap made {:.1} ({:.2} MB put together again from cached memory, \
         {:.0} microseconds); {:.1} \
         kept apart for sharing bytes with a copy that has no cached slot, {:.1} small pieces with no cached slot, {:.2} \
         merged copies with no upload memory, {:.2} past the {} KiB a send",
        c[M_SENDS],
        c[M_BEFORE],
        c[M_AFTER],
        c[M_MERGED],
        c[M_BLOCKS],
        c[M_BYTES] / 1e6,
        c[M_US],
        c[M_APART],
        c[M_NO_SLOT],
        c[M_NO_UPLOAD],
        c[M_OVER],
        MERGED_SEND_MOST >> 10,
    );
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// whole range goes up from title memory, under the feed's lock (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    // The switches read (and said) first, with no lock held: an announcement
    // reads them under the feed's lock once the range is set below.
    coalescing();
    gap_asked();
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        if let Err(want) = feed.queue(start, start, end, &mut made) {
            #[cfg(feature = "diagnostics")]
            {
                feed.model = None;
            }
            drop(feed);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        crate::host::start_copy_pump();
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's copy is queued under
/// the lock and its bytes taken right after the lock is let go
/// ([`Feed::reserve`]); a send waits for them ([`wait_taken`]). Of two
/// announcements of the same bytes the later one's copy lands later and
/// holds bytes taken after its announcement: what the title announced last
/// before a send is what the card has after it.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    if stop != 0 && len <= LANE_PIECE_MOST && address >= start && end <= stop && lanes_on() && !one_lock() {
        if lane_written(start, address, end, event) {
            return;
        }
    }
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    loop {
        let mut feed = feed();
        let held = std::time::Instant::now();
        let Some(heap) = &feed.heap else {
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        let mut takes = Takes::new();
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0;
            for (a, b) in pieces {
                match feed.reserve(start, a, b, &mut made, &mut takes) {
                    Ok(()) => {
                        kept += b - a;
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, (b - a) as u64);
                        // With the check: the differing runs this covers are stated.
                        #[cfg(feature = "diagnostics")]
                        if let Feed { follow, model: Some(model), .. } = &mut *feed {
                            follow.stated(a, b, event, model, start);
                        }
                    }
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused {
                    count(REFUSED, 1);
                    refused = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        drop(feed);
        count(HELD_US, held.elapsed().as_micros() as u64);
        // The bytes of the copies queued, with no lock held.
        takes.take_all();
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    let mut feed = feed();
    if feed.cards_own != joined {
        for lane in &LANE {
            lane.lock().cards_own.clone_from(&joined);
        }
        feed.cards_own = joined;
    }
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    // With `LARP_CARD_TIMES` an INFO line: what each kind of announcement
    // puts on the copy queue.
    macro_rules! feed_say {
        ($($t:tt)*) => {
            if crate::cardzones::times() { tracing::info!($($t)*) } else { tracing::debug!($($t)*) }
        };
    }
    feed_say!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    merge_line(frames);
    lie_line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(*q.buffer == *r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Drains queued fed-heap copies for submission `number` so `Host::submit`
/// can batch them with disjoint `small_send` copies in one `copy_send` call.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let (queued, buffer, slots) = {
        let mut feed = feed();
        let queued = gather(&mut feed, number);
        if queued.is_empty() {
            return None;
        }
        let slots = take_slots(&mut feed);
        let heap = feed.heap.as_ref()?;
        (queued, heap.shadow.buffer.clone(), slots)
    };
    // With `LARP_HEAP_COALESCE`, merged with no lock held.
    let queued = if slots.chunks.is_empty() && slots.short.0 == 0 { queued } else { merged(queued, slots, number) };
    if crate::cardzones::times() {
        lie(&queued);
    }
    Some((queued, buffer))
}

/// The copy pump (`crate::host`, `LARP_COPY_PUMP`): the copies queued so
/// far, for the copy queue ahead of host submission `number` (the next one;
/// the caller holds the submission lock), as [`take_for_send`]. None while a
/// copy queued is of an upload buffer of its own (its retirement is the
/// submission's): those wait for the submission's send.
pub(crate) fn take_for_pump(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let (queued, buffer, slots) = {
        let mut feed = feed();
        if feed.queued.iter().any(|q| q.arena.is_none()) {
            return None;
        }
        let queued = gather(&mut feed, number);
        if queued.is_empty() {
            return None;
        }
        let slots = take_slots(&mut feed);
        let heap = feed.heap.as_ref()?;
        (queued, heap.shadow.buffer.clone(), slots)
    };
    // With `LARP_HEAP_COALESCE`, merged with no lock held (a merged copy's
    // upload memory is an arena's piece).
    let queued = if slots.chunks.is_empty() && slots.short.0 == 0 { queued } else { merged(queued, slots, number) };
    Some((queued, buffer))
}

/// Ahead of host submission `number`'s lists: every copy queued so far goes
/// to the copy queue (`Host::copy_send`), in the order queued, the staging
/// pieces taken by `number`. The submission's queue goes behind them where
/// its lists are sent (`Host::behind_copies`).
pub(crate) fn send(host: &crate::host::Host, number: u64) {
    // From the take to the send, as the copy pump (`Host::pump_heap`): else a
    // pump that has taken earlier copies could send them after these.
    let _order = crate::host::copy_order();
    let (queued, buffer, slots) = {
        let mut feed = feed();
        let queued = gather(&mut feed, number);
        if queued.is_empty() {
            return;
        }
        let slots = take_slots(&mut feed);
        let Some(heap) = &feed.heap else { return };
        (queued, heap.shadow.buffer.clone(), slots)
    };
    // With `LARP_HEAP_COALESCE`, merged with no lock held.
    let queued = if slots.chunks.is_empty() && slots.short.0 == 0 { queued } else { merged(queued, slots, number) };
    if crate::cardzones::times() {
        lie(&queued);
    }
    // Borrow both destination (`&buffer`) and source (`&q.buffer`) via `CopyRef`
    // so `copy_send_refs` performs zero per-copy COM AddRef/Release traffic.
    let copies: Vec<CopyRef<'_>> = queued
        .iter()
        .map(|q| CopyRef {
            class: CopyClass::Heap,
            to: &buffer,
            from: &q.buffer,
            offset: q.offset,
            at: q.at,
            len: q.len,
        })
        .collect();
    host.copy_send_refs(number, &copies);
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    for q in queued {
        if q.arena.is_none() {
            crate::host::retire(q.buffer.into_inner());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Threads write and announce ranges of one heap, some of them the same
    /// ones in turn, while sends are taken: what the sends leave, applied in
    /// order, is the heap.
    #[test]
    fn lanes_leave_the_heap_as_it_was_last_announced() {
        use std::sync::atomic::AtomicUsize;
        let Some(_) = crate::host::host() else { return };
        const CELL: usize = 512;
        const CELLS: usize = 256;
        const THREADS: usize = 12;
        // (Zeros are in no byte announced.)
        let heap = vec![0u8; CELL * CELLS];
        let start = heap.as_ptr() as usize;
        let cells: Vec<Mutex<()>> = (0..CELLS).map(|_| Mutex::new(())).collect();
        let (left, sends) = (AtomicUsize::new(THREADS), AtomicUsize::new(0));
        // An arena of upload memory, for the lanes' blocks.
        let arena = || {
            let want = match feed().staging.cut(LANE_BLOCK) {
                Err(want) => want,
                Ok(piece) => {
                    feed().staging.taken(piece.arena, 0);
                    return;
                }
            };
            let made = want.make().expect("upload memory");
            let piece = feed().staging.cut_with(LANE_BLOCK, made).ok().expect("an arena holds a block");
            feed().staging.taken(piece.arena, 0);
        };
        let mut card = vec![0u8; CELL * CELLS];
        // Never finished: no arena is used again in the test.
        let mut send = || {
            let mut feed = feed();
            let queued = gather(&mut feed, u64::MAX / 2);
            drop(feed);
            for q in &queued {
                let mut data = std::ptr::null_mut();
                // SAFETY: a live upload buffer; the copy's bytes are inside it, written before the send.
                let bytes = unsafe {
                    q.buffer.Map(0, None, Some(&mut data)).unwrap();
                    std::slice::from_raw_parts(data.cast::<u8>().add(q.offset as usize), q.len as usize)
                };
                card[q.at as usize..][..bytes.len()].copy_from_slice(bytes);
                // SAFETY: mapped above (the arena's own mapping stays).
                unsafe { q.buffer.Unmap(0, None) };
            }
            assert!(queued.windows(2).all(|w| w[0].last < w[1].first), "not in the order announced");
            sends.fetch_add(1, Ordering::Relaxed);
        };
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let (cells, left, arena) = (&cells, &left, &arena);
                scope.spawn(move || {
                    let mut seed = 77 + thread as u64;
                    let mut next = move || {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize
                    };
                    for _ in 0..4000 {
                        // Two cells in three are shared by all threads.
                        let cell = if next() % 3 == 0 { thread * 4 + next() % 4 } else { 64 + next() % (CELLS - 64) };
                        let (at, len) = (next() % (CELL / 2), 1 + next() % (CELL / 2));
                        let from = start + cell * CELL + at;
                        let _one = cells[cell].lock().unwrap();
                        // SAFETY: inside the heap, its cell's lock held.
                        unsafe { std::ptr::write_bytes(from as *mut u8, 1 + (next() % 255) as u8, len) };
                        while !lane_written(start, from, from + len, Event::WriteBack) {
                            arena();
                        }
                    }
                    left.fetch_sub(1, Ordering::Release);
                });
            }
            while left.load(Ordering::Acquire) != 0 {
                send();
            }
        });
        send();
        assert!(sends.load(Ordering::Relaxed) > 2);
        // SAFETY: the threads are done.
        let heap = unsafe { std::slice::from_raw_parts(start as *const u8, CELL * CELLS) };
        assert!(card == heap, "the card's bytes are not the heap's");
        assert!(LANE.iter().all(|l| l.lock().queued.is_empty()));
    }

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `take_for_send` and `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    /// A copy of a send for the merge's tests: where it goes, its bytes (a
    /// slot's, or upload memory's), whether it has a slot.
    struct Announced {
        at: u64,
        bytes: Vec<u8>,
        slot: bool,
    }

    /// The byte piece `id` writes at `position` of the card buffer: a hash of
    /// both, so that a byte from the wrong piece or the wrong offset of the
    /// right one shows.
    fn byte_of(id: usize, position: u64) -> u8 {
        let mut x = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ position.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        x ^= x >> 29;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        (x ^ (x >> 32)) as u8
    }

    fn announced(id: usize, at: u64, len: u64, slot: bool) -> Announced {
        Announced { at, bytes: (at..at + len).map(|p| byte_of(id, p)).collect(), slot }
    }

    /// The card buffer after `copies` (where, bytes), applied in the order
    /// given: what the copy queue leaves (`crate::host` `trimmed` and
    /// `copy_runs` keep, of a byte two copies write, the later one's).
    fn applied(size: usize, copies: &[(u64, &[u8])]) -> Vec<u8> {
        let mut heap = vec![0u8; size];
        for &(at, bytes) in copies {
            heap[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        }
        heap
    }

    /// The send `merge_send` (all of `merged` but the feed's lock and the
    /// card's memory) makes of `pieces`, with at most `send_most` bytes of
    /// blocks a send and upload memory for the first `made` of them alone
    /// (each a buffer filled with 0xEE first, so that a byte no piece wrote
    /// shows): what goes up, in order, as (where, bytes). Also the plan.
    fn merged_send_within(
        pieces: &[Announced],
        most: u64,
        send_most: u64,
        made: usize,
    ) -> (Vec<(u64, Vec<u8>)>, Plan) {
        let plan = plan(pieces.len(), |i| (pieces[i].at, pieces[i].bytes.len() as u64, pieces[i].slot), most);
        let spans: Vec<(u64, u64, usize)> = pieces
            .iter()
            .map(|p| (p.at, p.bytes.len() as u64, if p.slot { p.bytes.as_ptr() as usize } else { 0 }))
            .collect();
        let mut uploads: Vec<Vec<u8>> = Vec::new();
        // SAFETY: each slot is its piece's bytes; each upload buffer holds
        // its block's bytes and stays where it is (its Vec is moved, not its
        // bytes).
        let sent = unsafe {
            merge_send(&spans, most, send_most, |blocks| {
                let mut cuts = Vec::new();
                for block in blocks.iter().take(made) {
                    let mut out = vec![0xEEu8; block.len as usize];
                    let at = out.as_mut_ptr();
                    uploads.push(out);
                    cuts.push((uploads.len() - 1, at));
                }
                cuts
            })
        };
        assert_eq!(sent.made, made.min(sent.within));
        assert_eq!(sent.planned, plan.blocks.len());
        let send = sent
            .up
            .into_iter()
            .map(|up| match up {
                Up::Copy(i) => (pieces[i].at, pieces[i].bytes.clone()),
                Up::Block(block, k) => {
                    assert_eq!(uploads[k].len() as u64, block.len);
                    (block.at, uploads[k].clone())
                }
            })
            .collect();
        (send, plan)
    }

    /// [`merged_send_within`] with no limit a send.
    fn merged_send(pieces: &[Announced], most: u64, made: usize) -> (Vec<(u64, Vec<u8>)>, Plan) {
        merged_send_within(pieces, most, u64::MAX, made)
    }

    /// The bytes of the card buffer the copies write, as a set.
    fn covered(size: usize, copies: impl IntoIterator<Item = (u64, usize)>) -> Vec<bool> {
        let mut set = vec![false; size];
        for (at, len) in copies {
            set[at as usize..at as usize + len].fill(true);
        }
        set
    }

    /// Checks one send: the merged send leaves the card buffer as the copies
    /// queued do, writes exactly the bytes they write, its blocks stay within
    /// `most`, are apart, and lie in their pieces whole.
    fn check_send(pieces: &[Announced], size: usize, most: u64, made: usize) -> Plan {
        let unmerged: Vec<(u64, &[u8])> = pieces.iter().map(|p| (p.at, &p.bytes[..])).collect();
        let (send, plan) = merged_send(pieces, most, made);
        let merged: Vec<(u64, &[u8])> = send.iter().map(|(at, b)| (*at, &b[..])).collect();
        assert_eq!(applied(size, &merged), applied(size, &unmerged), "the merged send leaves other bytes");
        assert_eq!(
            covered(size, send.iter().map(|(at, b)| (*at, b.len()))),
            covered(size, pieces.iter().map(|p| (p.at, p.bytes.len()))),
            "the merged send writes bytes none of its copies announced"
        );
        let mut last_end = 0;
        for block in &plan.blocks {
            assert!(block.len <= most.max(1) && block.len > 0);
            assert!(block.at >= last_end, "blocks overlap");
            last_end = block.at + block.len;
            let members = &plan.members[block.from as usize..block.to as usize];
            assert!(members.windows(2).all(|w| w[0] < w[1]), "members not in the order queued");
            assert!(members.iter().all(|&m| pieces[m as usize].slot), "a copy with no slot in a block");
            let inside = covered(size, members.iter().map(|&m| (pieces[m as usize].at, pieces[m as usize].bytes.len())));
            assert!(inside[block.at as usize..last_end as usize].iter().all(|&b| b), "a block byte no piece of it writes");
            // A block shares no byte with a copy outside it.
            for (i, p) in pieces.iter().enumerate() {
                if !members.contains(&(i as u32)) {
                    let (a, b) = (p.at, p.at + p.bytes.len() as u64);
                    assert!(b <= block.at || a >= last_end || !p.slot, "a slotted copy outside a block shares its bytes");
                    if !p.slot {
                        assert!(b <= block.at || a >= last_end, "a block shares bytes with a copy with no slot");
                    }
                }
            }
        }
        plan
    }

    #[test]
    fn merge_joins_touching_overlapping_out_of_order_and_repeated_pieces() {
        // Touching, queued out of order: one block of both.
        let p = [announced(1, 10, 10, true), announced(2, 0, 10, true)];
        let plan = check_send(&p, 64, MERGED_MOST, usize::MAX);
        assert_eq!(plan.blocks, [Block { at: 0, len: 20, from: 0, to: 2, overlap: false }]);
        assert_eq!(plan.members, [0, 1]);
        // Overlapping: the later piece's bytes where both write.
        let p = [announced(1, 0, 10, true), announced(2, 5, 10, true)];
        let plan = check_send(&p, 64, MERGED_MOST, usize::MAX);
        assert_eq!(plan.blocks, [Block { at: 0, len: 15, from: 0, to: 2, overlap: true }]);
        // The same range twice, and the earlier one queued again after: the
        // last one queued wins.
        let p = [announced(1, 8, 8, true), announced(2, 8, 8, true), announced(3, 0, 8, true), announced(4, 8, 8, true)];
        let plan = check_send(&p, 64, MERGED_MOST, usize::MAX);
        assert_eq!(plan.blocks.len(), 1);
        assert_eq!((plan.blocks[0].at, plan.blocks[0].len), (0, 16));
        let (send, _) = merged_send(&p, MERGED_MOST, usize::MAX);
        assert_eq!(send.len(), 1);
        assert_eq!(&send[0].1[8..], &p[3].bytes[..]);
        // A gap of one byte: never bridged.
        let p = [announced(1, 0, 10, true), announced(2, 11, 10, true)];
        let plan = check_send(&p, 64, MERGED_MOST, usize::MAX);
        assert!(plan.blocks.is_empty());
        // A lone piece stays as it is.
        let plan = check_send(&[announced(1, 0, 10, true)], 64, MERGED_MOST, usize::MAX);
        assert!(plan.blocks.is_empty());
    }

    #[test]
    fn merge_keeps_apart_what_shares_bytes_with_a_copy_without_a_slot() {
        // A large copy (no slot) at 10..20; a small one overlapping it, and
        // one overlapping that small one (apart through it); one touching
        // the large copy merges with its own neighbour only.
        let p = [
            announced(1, 0, 6, true),
            announced(2, 10, 10, false),
            announced(3, 5, 7, true),
            announced(4, 20, 10, true),
            announced(5, 30, 10, true),
        ];
        let plan = check_send(&p, 64, MERGED_MOST, usize::MAX);
        assert_eq!(plan.apart, 2);
        assert_eq!(plan.blocks, [Block { at: 20, len: 20, from: 0, to: 2, overlap: false }]);
        assert_eq!(plan.members, [3, 4]);
        // The large copy queued after the small ones that overlap it: they
        // stay before it, and it wins.
        let p = [announced(1, 0, 16, true), announced(2, 8, 16, true), announced(3, 4, 12, false), announced(4, 8, 4, true)];
        let plan = check_send(&p, 64, MERGED_MOST, usize::MAX);
        assert!(plan.blocks.is_empty());
        assert_eq!(plan.apart, 3);
    }

    #[test]
    fn merge_stays_within_its_size_limit() {
        // Touching pieces of 32 bytes with blocks of at most 64: joined two
        // by two, the last one alone.
        let p: Vec<Announced> = (0..5).map(|i| announced(i + 1, i as u64 * 32, 32, true)).collect();
        let plan = check_send(&p, 256, 64, usize::MAX);
        assert_eq!(plan.blocks.iter().map(|b| (b.at, b.len)).collect::<Vec<_>>(), [(0, 64), (64, 64)]);
        // One group of overlapping pieces longer than the limit: windows.
        let p: Vec<Announced> = (0..10).map(|i| announced(i + 1, i as u64 * 10, 20, true)).collect();
        let plan = check_send(&p, 256, 32, usize::MAX);
        assert_eq!(plan.blocks.iter().map(|b| (b.at, b.len)).collect::<Vec<_>>(), [(0, 32), (32, 32), (64, 32), (96, 14)]);
        // The default limit: a block's upload memory is an arena's piece.
        assert!(MERGED_MOST <= 4 << 20);
        // Blocks without upload memory from the second on: their pieces go up
        // as they are, the first block after them.
        for made in 0..=4 {
            check_send(&p, 256, 32, made);
        }
        // A send's limit: the windows above are 32, 32, 32 and 14 bytes; of
        // 80 bytes the first two fit (64), of 110 all four, of 31 none.
        let plan = check_send(&p, 256, 32, usize::MAX);
        assert_eq!(blocks_within(&plan.blocks, 80), 2);
        assert_eq!(blocks_within(&plan.blocks, 96), 3);
        assert_eq!(blocks_within(&plan.blocks, 110), 4);
        assert_eq!(blocks_within(&plan.blocks, 31), 0);
        // And the send leaves the card buffer as the copies queued would with
        // those made alone.
        for most in [0, 31, 32, 80, 96, 110] {
            check_send(&p, 256, 32, blocks_within(&plan.blocks, most));
        }
        // The default: four blocks of the most a block holds fit in a send.
        let big = [Block { at: 0, len: MERGED_MOST, from: 0, to: 0, overlap: false }; 5];
        assert_eq!(blocks_within(&big, MERGED_SEND_MOST), 4);
    }

    #[test]
    fn merge_send_lays_out_the_upload_memory_and_lists_the_copies_in_order() {
        // Queued: 0..8, a large copy 100..200 with no slot, 8..16, 4..12
        // (over the two before it), and 300..308 alone.
        let p = [
            announced(1, 0, 8, true),
            announced(2, 100, 100, false),
            announced(3, 8, 8, true),
            announced(4, 4, 8, true),
            announced(5, 300, 8, true),
        ];
        // The block 0..16, written by hand: piece 1's bytes, then piece 4's
        // over 4..12 (queued last), piece 3's left at 12..16.
        let block: Vec<u8> = (0..16u64)
            .map(|at| match at {
                0..4 => byte_of(1, at),
                4..12 => byte_of(4, at),
                _ => byte_of(3, at),
            })
            .collect();
        let expected = vec![(100, p[1].bytes.clone()), (300, p[4].bytes.clone()), (0, block)];
        let (send, plan) = merged_send_within(&p, MERGED_MOST, MERGED_SEND_MOST, usize::MAX);
        assert_eq!(send, expected);
        assert_eq!(plan.blocks, [Block { at: 0, len: 16, from: 0, to: 3, overlap: true }]);
        assert_eq!(plan.members, [0, 2, 3]);
        // No upload memory for the block: every copy as queued, in order.
        let as_queued: Vec<(u64, Vec<u8>)> = p.iter().map(|p| (p.at, p.bytes.clone())).collect();
        assert_eq!(merged_send_within(&p, MERGED_MOST, MERGED_SEND_MOST, 0).0, as_queued);
        // A send's limit below the block's 16 bytes: the same, and no upload
        // memory asked for.
        let spans: Vec<(u64, u64, usize)> =
            p.iter().map(|p| (p.at, p.bytes.len() as u64, if p.slot { p.bytes.as_ptr() as usize } else { 0 })).collect();
        let mut asked = false;
        // SAFETY: each slot is its piece's bytes; no place is given.
        let sent = unsafe {
            merge_send::<()>(&spans, MERGED_MOST, 15, |_| {
                asked = true;
                Vec::new()
            })
        };
        assert!(!asked);
        assert_eq!((sent.planned, sent.within, sent.made), (1, 0, 0));
        assert!(sent.up.iter().enumerate().all(|(i, up)| matches!(up, Up::Copy(k) if *k == i)));
        assert_eq!(sent.up.len(), 5);
    }

    #[test]
    fn merge_leaves_the_card_buffer_as_the_copies_queued_would() {
        let mut seed = 0x5EED_1234_ABCD_9876u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..3000 {
            let size = 512usize;
            let n = 1 + (next() % 40) as usize;
            let pieces: Vec<Announced> = (0..n)
                .map(|id| {
                    let large = next() % 5 == 0;
                    let len = if large { 33 + next() % 120 } else { 1 + next() % 32 };
                    // Packed (case % 3 == 0) or spread out.
                    let span = if case % 3 == 0 { 160 } else { size as u64 - len };
                    let at = (next() % span).min(size as u64 - len);
                    // A small piece with no slot now and then (no chunk free).
                    announced(id + 1, at, len, !large && next() % 9 != 0)
                })
                .collect();
            let most = [8, 32, 64, MERGED_MOST][case % 4];
            let made = if case % 5 == 0 { (next() % 4) as usize } else { usize::MAX };
            check_send(&pieces, size, most, made);
        }
    }

    #[test]
    fn slotted_pieces_fold_only_where_their_slots_follow_in_one_chunk() {
        // Without slots (the switch off): the fold is decided as it always was.
        assert!(slots_follow(0, 100, 0, false));
        // One with a slot after one without, and the other way: apart.
        assert!(!slots_follow(0, 64, 0x1000, false));
        assert!(!slots_follow(0x1000, 64, 0, false));
        // The slot right where the copy's bytes end: folds; a byte past it,
        // or the first slot of a chunk: not.
        assert!(slots_follow(0x1000, 64, 0x1040, false));
        assert!(!slots_follow(0x1000, 64, 0x1041, false));
        assert!(!slots_follow(0x1000, 64, 0x1040, true));
        // Slots cut one after the other, from chunks of the scratch's own
        // (counted as `recycle` counts them; not through `SPENT`, which
        // another test uses).
        let chunk = || {
            CHUNKS.fetch_add(1, Ordering::Relaxed);
            Chunk::new().expect("a chunk")
        };
        let mut scratch = Scratch { used: Vec::new(), room: 0, free: vec![chunk(), chunk()], short: (0, 0) };
        let a = scratch.cut(64) as usize;
        assert!(scratch.starts_chunk(a));
        // 64 bytes: the next slot follows them, as the next upload piece
        // does (both cut on 16).
        let b = scratch.cut(100) as usize;
        assert_eq!(b, a + 64);
        assert!(slots_follow(a, 64, b, scratch.starts_chunk(b)));
        // 100 bytes take 112: the next slot is 12 bytes past them.
        let c = scratch.cut(16) as usize;
        assert_eq!(c, b + 112);
        assert!(!slots_follow(b, 100, c, scratch.starts_chunk(c)));
        // The chunk filled: the next slot is the first of the other one.
        let mut cut = 64 + 112 + 16;
        while cut + 4096 <= CHUNK {
            assert!(!scratch.cut(4096).is_null());
            cut += 4096;
        }
        let d = scratch.cut(4096) as usize;
        assert!(d != 0 && scratch.starts_chunk(d));
        assert_eq!(scratch.used.len(), 2);
    }

    #[test]
    fn copies_before_count_what_would_go_up_without_slots() {
        assert_eq!(unfolded(0, |_, _| true), 0);
        assert_eq!(unfolded(1, |_, _| true), 1);
        // Copy 2 would have folded into copy 1: three of four.
        assert_eq!(unfolded(4, |a, b| (a, b) == (1, 2)), 3);
        assert_eq!(unfolded(4, |_, _| false), 4);
    }

    #[test]
    fn slots_are_cut_from_free_chunks_and_counted_short_without_one() {
        // One chunk made for a send that found none, as `recycle` makes it.
        recycle(Vec::new(), (1, 100));
        let mut scratch = Scratch { used: Vec::new(), room: 0, free: Vec::new(), short: (0, 0) };
        let a = scratch.cut(100);
        let b = scratch.cut(4096);
        assert!(!a.is_null() && !b.is_null());
        // On 16, one after the other in the chunk.
        assert_eq!(b as usize - a as usize, 112);
        assert_eq!(scratch.used.len(), 1);
        // The chunk filled: no other free, the piece counted short.
        let mut cut = 112 + 4096;
        while cut + 4096 <= CHUNK {
            assert!(!scratch.cut(4096).is_null());
            cut += 4096;
        }
        assert!(scratch.cut(4096).is_null());
        assert_eq!(scratch.short, (1, 4096));
        // A send takes the chunk (`take_slots`) and gives it back once read;
        // the next cut finds it.
        scratch.room = 0;
        let taken = std::mem::take(&mut scratch.used);
        recycle(taken, (0, 0));
        assert!(!scratch.cut(16).is_null());
        assert_eq!(scratch.used.len(), 1);
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }
}
