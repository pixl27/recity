//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and buffer objects'
//! uploaded copies, whose every byte of the object goes up before their
//! first use (`crate::shadow`'s `Shadow::uploaded_copy`). Other host copies
//! of title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary. When memory use
//! reaches the target on a tight-budget card, the sweep can release a card
//! spare that has stayed empty for several seconds. A heap's number stays
//! its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The PC's memory.** The system takes a heap in the PC's memory whole at
//! its making: it finds, zeroes and locks every page before the call
//! returns. At 128 MiB that held the thread that asked for a buffer, and
//! the frame with it, for 100 to 113 ms (24/12/2026, three runs of three:
//! some 35,000 page faults and 128 MB more of shared memory in that one
//! frame), and kept heaps in the PC's memory of which next to nothing was
//! used. There a heap is [`PC_HEAP`], and the next one is made ahead by a
//! thread of its own once less than [`PC_ROOM`] is free ([`ask_ahead`]);
//! a take that finds no room all the same makes one itself, as before.
//! Emptied heaps of the PC's go back once they have stayed empty for
//! several seconds, all but one ([`trim_idle_pc_spares`]).
//! `LARP_PC_HEAPS=whole` goes back to 128 MiB made by the taker.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// The size of a heap in the PC's memory (module comment, "The PC's
/// memory"): it holds the largest piece whole.
const PC_HEAP: u64 = MOST;
/// The free bytes of a PC kind's heaps under which its next heap is made
/// ahead.
const PC_ROOM: u64 = 24 << 20;
/// How long an emptied heap of a PC kind is kept: a flight over the map
/// needs three or four more heaps of upload memory every ten seconds or
/// so, for a moment, and each is 8,000 pages to zero again.
const PC_SPARE_IDLE_MS: u64 = 60_000;
/// Emptied heaps of a PC kind kept that long, at most.
const PC_SPARES: usize = 6;
/// How long a take waits for the heap being made ahead before it makes one
/// itself: the system makes them one after the other all the same.
const PC_WAIT: Duration = Duration::from_millis(60);

/// Whether the PC's heaps are small and made ahead (`LARP_PC_HEAPS=whole`,
/// `0` or `off`: 128 MiB, made by the taker).
fn pc_small() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_PC_HEAPS").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "whole" | "0" | "off"))
    })
}

/// The piece a buffer of `size` bytes takes (whole 64 KiB steps); `None`
/// where it is larger than [`MOST`] (the caller commits it).
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= MOST).then_some(len)
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Let buffers made every frame keep reusing the spare under pressure.
const SPARE_IDLE_MS: u64 = 5_000;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// Its heaps are small and made ahead (module comment, "The PC's memory").
    fn ahead(self) -> bool {
        self != Kind::Card && pc_small()
    }

    /// The size its next heap is made with.
    fn heap_bytes(self) -> u64 {
        if self.ahead() { PC_HEAP } else { HEAP }
    }
}

struct Heap<T = ID3D12Heap> {
    heap: T,
    /// Its bytes ([`Kind::heap_bytes`]).
    size: u64,
    free: Free,
    /// When it became completely free, cleared on reuse (the card's heaps
    /// and the PC's small ones).
    empty_since: Option<u64>,
}

impl<T> Heap<T> {
    fn empty(&self) -> bool {
        self.free.empty(self.size)
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes with nothing taken.
    fn whole(size: u64) -> Free {
        Free { pieces: BTreeMap::from([(0, size)]), bytes: size }
    }

    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first free piece at least `len` long: its offset and length.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.pieces
            .iter()
            .find(|&(_, &n)| n >= len)
            .map(|(&at, &n)| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, at: u64, mut len: u64) {
        self.bytes += len;
        // The right neighbour is taken in, then the left one grown in place:
        // one removal and no reinsertion where a left neighbour joins
        // (vodka v0.8.0 f1540324b).
        if let Some(n) = self.pieces.remove(&(at + len)) {
            len += n;
        }
        if let Some((&before, n)) = self.pieces.range_mut(..at).next_back()
            && before + *n == at
        {
            *n += len;
        } else {
            self.pieces.insert(at, len);
        }
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

/// Give memory pressure time to ease before another 128 MiB allocation.
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool<T = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<T>>>,
    creation: HeapCreation,
    /// The thread that makes heaps ahead was asked for one and has not
    /// answered.
    asked: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

/// The fullest heap with a free piece of `len` bytes (the first of a tie):
/// its number, the piece's offset and length. A heap with no fewer free
/// bytes than the best so far is not searched (vodka v0.8.0 f1540324b).
fn fullest_fit<T>(heaps: &[Option<Heap<T>>], len: u64) -> Option<(usize, u64, u64)> {
    let mut best = None;
    let mut least_free = u64::MAX;
    for (i, h) in heaps.iter().enumerate() {
        let Some(h) = h else { continue };
        if best.is_some() && h.free.bytes >= least_free {
            continue;
        }
        if let Some((at, n)) = h.free.fit(len) {
            best = Some((i, at, n));
            least_free = h.free.bytes;
            if least_free == len {
                break;
            }
        }
    }
    best
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum HeapRequest<T> {
    Existing(T, usize, u64),
    Grow(u64),
}

impl<T: Clone> Pool<T> {
    /// Take an existing fit before consulting the growth cooldown.
    fn request(&mut self, len: u64, now: impl FnOnce() -> Instant) -> Option<HeapRequest<T>> {
        if let Some((i, at, n)) = fullest_fit(&self.heaps, len)
            && let Some(h) = self.heaps[i].as_mut()
        {
            h.free.take(at, n, len);
            h.empty_since = None;
            return Some(HeapRequest::Existing(h.heap.clone(), i, at));
        }
        self.creation.begin(now).map(HeapRequest::Grow)
    }
}

impl<T> Pool<T> {
    /// Whether the next heap should be asked for now: too little room left
    /// and none on its way. Marks it asked.
    fn ask(&mut self) -> bool {
        if self.asked || self.heaps.iter().flatten().map(|h| h.free.bytes).sum::<u64>() >= PC_ROOM {
            return false;
        }
        self.asked = true;
        true
    }

    /// A made heap in the table, in a free number; the number.
    fn install(&mut self, made: Heap<T>) -> usize {
        match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(made);
                i
            }
            None => {
                self.heaps.push(Some(made));
                self.heaps.len() - 1
            }
        }
    }

    /// The heaps empty for long at `now`, but for one empty heap kept, out
    /// of the table.
    fn idle_spares(&mut self, now: u64) -> Vec<Heap<T>> {
        let mut spares = self.heaps.iter().flatten().filter(|h| h.empty()).count();
        let mut out = Vec::new();
        for place in &mut self.heaps {
            if spares > 1 && place.as_ref().is_some_and(|h| h.empty() && h.empty_since.is_some_and(|since| now.saturating_sub(since) >= PC_SPARE_IDLE_MS)) {
                out.extend(place.take());
                spares -= 1;
            }
        }
        out
    }
}

static POOLS: Mutex<[Pool; 4]> = Mutex::new(
    [const { Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0), asked: false } }; 4],
);

/// Buffers placed, buffers given back, buffers that refused the piece that
/// owns them (destroyed at once, the caller committing one instead), heaps
/// released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once can make a heap each.
/// Out of memory pauses growth of that kind and admits one retry at a time.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let (request, short) = {
        let mut pools = pools();
        if kind.ahead() && pools[kind as usize].asked && fullest_fit(&pools[kind as usize].heaps, len).is_none() {
            // The next heap is on its way: it is this take's.
            let began = Instant::now();
            pools = MADE_AHEAD
                .wait_timeout_while(pools, PC_WAIT, |p| {
                    p[kind as usize].asked && fullest_fit(&p[kind as usize].heaps, len).is_none()
                })
                .unwrap_or_else(|e| e.into_inner())
                .0;
            WAITED[0].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
            WAITED[1].fetch_add(1, Ordering::Relaxed);
        }
        let pool = &mut pools[kind as usize];
        let request = pool.request(len, Instant::now)?;
        // Asked for once the first heap stands: the thread makes the next.
        let short = kind.ahead() && matches!(request, HeapRequest::Existing(..)) && pool.ask();
        (request, short)
    };
    if short {
        ask_ahead(device, kind);
    }
    let attempt = match request {
        HeapRequest::Existing(heap, number, at) => return Some((heap, number, at)),
        HeapRequest::Grow(attempt) => attempt,
    };
    let began = Instant::now();
    let heap = make(device, kind, attempt)?;
    let took = began.elapsed();
    WAITED[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    WAITED[1].fetch_add(1, Ordering::Relaxed);
    let size = kind.heap_bytes();
    let made = Heap { heap: heap.clone(), size, free: Free::first_taken(size, len), empty_since: None };
    let (number, recovered, short) = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        let number = pool.install(made);
        (number, pool.creation.succeeded(attempt), kind.ahead() && pool.ask())
    };
    if short {
        ask_ahead(device, kind);
    }
    say_made(kind, size, took, false, recovered);
    Some((heap, number, 0))
}

/// Told when the thread that makes heaps ahead has answered.
static MADE_AHEAD: std::sync::Condvar = std::sync::Condvar::new();

/// The time takers spent making heaps themselves or waiting for one being
/// made ahead, in microseconds, and how many times (`crate::hitch`).
static WAITED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`WAITED`], for the line of a long frame.
pub(crate) fn waited() -> (u64, u64) {
    (WAITED[0].load(Ordering::Relaxed), WAITED[1].load(Ordering::Relaxed))
}

/// The line of a heap made, for the first ones only.
fn say_made(kind: Kind, size: u64, took: Duration, ahead: bool, recovered: bool) {
    if recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers resumed");
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 100 {
        tracing::info!(
            kind = ["card", "upload", "read-back", "shared"][kind as usize],
            mb = size >> 20,
            ms = format_args!("{:.1}", took.as_secs_f64() * 1e3),
            by = if ahead { "the thread that makes them ahead" } else { "the thread that asked for a buffer" },
            "a heap of placed buffers was made (LARP_PC_HEAPS)"
        );
    }
}

/// A new heap of `kind`, made with no lock held; a failure is noted in the
/// kind's [`HeapCreation`] under `attempt`.
#[track_caller]
fn make(device: &ID3D12Device, kind: Kind, attempt: u64) -> Option<ID3D12Heap> {
    let size = kind.heap_bytes();
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        let error = made.err().map(|err| err.code());
        let notice = pools()[kind as usize].creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers; disabling heap creation of this kind"
            ),
            None => (),
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::residency::set_heap(
        device,
        &heap,
        if kind == Kind::Card { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Some(heap)
}

/// Has a heap of `kind` made by the thread that makes them ahead
/// ([`Pool::ask`] marked it asked). With no thread the mark goes, and
/// takers make their heaps themselves.
fn ask_ahead(device: &ID3D12Device, kind: Kind) {
    use std::sync::{OnceLock, mpsc};
    static AHEAD: OnceLock<Option<mpsc::Sender<(ID3D12Device, Kind)>>> = OnceLock::new();
    let thread = AHEAD.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<(ID3D12Device, Kind)>();
        std::thread::Builder::new()
            .name("larp-heap-ahead".into())
            .spawn(move || {
                for (device, kind) in rx {
                    // Again while a burst has taken the room meanwhile.
                    while make_ahead(&device, kind) {}
                }
            })
            .ok()
            .map(|_| tx)
    });
    if !thread.as_ref().is_some_and(|tx| tx.send((device.clone(), kind)).is_ok()) {
        pools()[kind as usize].asked = false;
    }
}

/// One heap of `kind` made ahead and put in the table, empty; whether
/// another is wanted at once.
fn make_ahead(device: &ID3D12Device, kind: Kind) -> bool {
    let attempt = pools()[kind as usize].creation.begin(Instant::now);
    let began = Instant::now();
    let heap = attempt.and_then(|attempt| Some((make(device, kind, attempt)?, attempt)));
    let took = began.elapsed();
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    pool.asked = false;
    let Some((heap, attempt)) = heap else {
        MADE_AHEAD.notify_all();
        return false;
    };
    let size = kind.heap_bytes();
    pool.install(Heap { heap, size, free: Free::whole(size), empty_since: Some(crate::host::now_ms()) });
    let recovered = pool.creation.succeeded(attempt);
    let again = pool.ask();
    drop(pools);
    MADE_AHEAD.notify_all();
    say_made(kind, size, took, true, recovered);
    again
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: Kind, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: Kind, heap: usize, at: u64, len: u64) {
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind as usize];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        if !h.empty() {
            return;
        }
        if kind == Kind::Card || kind.ahead() {
            h.empty_since = Some(crate::host::now_ms());
        }
        if kind.ahead() {
            // Kept for the sweep ([`trim_idle_pc_spares`]) up to a bound.
            if pool.heaps.iter().flatten().filter(|h| h.empty()).count() > PC_SPARES { pool.heaps[heap].take() } else { None }
        } else if pool.heaps.iter().enumerate().any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty)) {
            pool.heaps[heap].take()
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    release(kind, released);
}

fn release(kind: Kind, released: Option<Heap>) {
    if let Some(h) = released {
        crate::hostmem::heap_of_pieces_gone(kind.place(), h.size);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        if let Err(heap) = drop_later(kind, h.heap, h.size) {
            drop(heap);
        }
    }
}

/// Heaps handed to the dropping thread and not dropped yet, at most.
const MAX_DEFERRED_BYTES: u64 = 256 << 20;

/// Whether released heaps are dropped on a thread of their own
/// (`LARP_HEAP_REAPER=0`: on the releasing thread, as before).
fn reaper_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_HEAP_REAPER").map_or(true, |v| v.trim() != "0"))
}

/// Bytes counted against [`MAX_DEFERRED_BYTES`] until the heap is dropped.
struct Reserved(&'static AtomicU64, u64);

/// A released heap on its way to the dropping thread, its reservation
/// dropped after it.
struct Doomed(ID3D12Heap, Reserved);

// SAFETY: a D3D12 heap is free-threaded; the dropping thread only releases
// it, and nothing else holds this reference.
unsafe impl Send for Doomed {}

impl Drop for Reserved {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, Ordering::Relaxed);
    }
}

/// Whether a heap of `size` bytes may wait for the dropping thread: not past
/// [`MAX_DEFERRED_BYTES`] waiting, and not while the card is at its target
/// (`figures` given), where the memory is wanted back now.
fn may_defer(pending: &AtomicU64, size: u64, card: Option<(u64, u64)>) -> bool {
    if card.is_some_and(|(used, target)| target != 0 && used >= target) {
        return false;
    }
    pending
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(size).filter(|&t| t <= MAX_DEFERRED_BYTES))
        .is_ok()
}

/// Hands a released heap to a below-normal thread that drops it: the
/// driver's destruction of a heap (WDDM) can hold the releasing thread for
/// tens of milliseconds, and that thread is often the title's or a list
/// translator's. `Err(heap)` when it is to be dropped by the caller: the
/// switch off, too much waiting already, the card at its target, or no
/// thread (vodka v0.7.3, `larp-heap-release`).
fn drop_later(kind: Kind, heap: ID3D12Heap, size: u64) -> Result<(), ID3D12Heap> {
    use std::sync::{OnceLock, mpsc};
    static PENDING: AtomicU64 = AtomicU64::new(0);
    static REAPER: OnceLock<Option<mpsc::SyncSender<Doomed>>> = OnceLock::new();
    if !reaper_on() {
        return Err(heap);
    }
    // The PC's small heaps are no memory of the card's.
    let card = if kind.ahead() { None } else { crate::cardmem::figures().map(|f| (f.used, f.target())) };
    if !may_defer(&PENDING, size, card) {
        return Err(heap);
    }
    let reserved = Reserved(&PENDING, size);
    let worker = REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<Doomed>(8);
        std::thread::Builder::new()
            .name("larp-heap-release".into())
            .spawn(move || {
                // SAFETY: this thread's own priority only.
                unsafe {
                    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                // The heap first, then its reservation.
                for Doomed(heap, reserved) in rx {
                    drop(heap);
                    drop(reserved);
                }
            })
            .ok()
            .map(|_| tx)
    });
    match worker {
        Some(tx) => tx.try_send(Doomed(heap, reserved)).map_err(|e| match e {
            mpsc::TrySendError::Full(Doomed(heap, _)) | mpsc::TrySendError::Disconnected(Doomed(heap, _)) => heap,
        }),
        None => Err(heap),
    }
}

fn spare_idle(empty_since: Option<u64>, now: u64) -> bool {
    empty_since.is_some_and(|since| now.saturating_sub(since) >= SPARE_IDLE_MS)
}

/// Releases a cold, fully empty DEFAULT heap under local memory pressure.
/// The pool lock covers the age check and removal, so a racing allocation
/// either gets the heap and clears its age or searches for another one.
pub(crate) fn trim_idle_card_spare() {
    if !crate::cardmem::tight_budget() || !crate::cardmem::figures().is_some_and(|f| f.used >= f.target()) {
        return;
    }
    let now = crate::host::now_ms();
    let released = {
        let mut pools = pools();
        pools[Kind::Card as usize].heaps.iter_mut()
            .find(|h| h.as_ref().is_some_and(|h| spare_idle(h.empty_since, now)))
            .and_then(Option::take)
    };
    release(Kind::Card, released);
}

/// Releases the PC kinds' heaps that have stayed empty, all but one each.
pub(crate) fn trim_idle_pc_spares() {
    if !pc_small() {
        return;
    }
    let now = crate::host::now_ms();
    for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
        let idle = pools()[kind as usize].idle_spares(now);
        for heap in idle {
            release(kind, Some(heap));
        }
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer_with`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    buffer_with(device, kind, pool, size, state, flags, |buffer, owner| {
        // SAFETY: a plain call on a live buffer; the host takes a reference
        // of its own, and releases it when it destroys the buffer.
        unsafe { buffer.SetPrivateDataInterface(&KEY, owner) }
    })
}

/// [`buffer`], `attach` handing the buffer the piece that owns it (a
/// test refuses it). vodka v0.9.0-rc.3 d5800d053: a refused piece used to
/// be kept out of its heap for good and the buffer handed out; now the
/// buffer, which no caller has seen, is destroyed before the piece's last
/// reference gives the range back, and the caller commits one instead.
#[track_caller]
fn buffer_with(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    attach: impl FnOnce(&ID3D12Resource, &IUnknown) -> windows::core::Result<()>,
) -> Option<ID3D12Resource> {
    let len = piece_len(size)?;
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // Counted while taken, from before the attach: the piece's last release
    // takes both counts back, on a refusal too.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    if let Err(error) = attach(&buffer, &unknown) {
        // No caller has seen this buffer and nothing was recorded with it:
        // destroy it first, then drop the piece's last reference, which
        // gives the range back to the heap for the next buffer.
        drop(buffer);
        drop(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                %error,
                size,
                kind = kind as usize,
                "a placed buffer refused the piece that owns it: destroyed, committed instead (said once)"
            );
        });
        return None;
    }
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, buffers that refused their piece, heaps held, heaps released since
/// the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: Option<HRESULT> = Some(HRESULT(crate::object::E_OUTOFMEMORY));

    fn heap_with(size: u64, free: &[(u64, u64)]) -> Option<Heap<()>> {
        let pieces: BTreeMap<u64, u64> = free.iter().copied().collect();
        let bytes = pieces.values().sum();
        assert!(bytes <= size);
        Some(Heap { heap: (), size, free: Free { pieces, bytes }, empty_since: None })
    }

    /// What the old selection chose: the least free bytes among the heaps
    /// with a fit, the first of a tie.
    fn fullest_by_scan(heaps: &[Option<Heap<()>>], len: u64) -> Option<(usize, u64, u64)> {
        heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free)
            .map(|(_, i, at, n)| (i, at, n))
    }

    #[test]
    fn the_fullest_fit_is_the_one_the_full_scan_chose() {
        let heaps = [
            None,
            heap_with(64, &[(0, 48)]),
            heap_with(64, &[(0, 8), (16, 8)]),
            heap_with(64, &[(0, 8), (24, 16)]),
            heap_with(64, &[(0, 24)]),
            heap_with(64, &[(32, 16)]),
            heap_with(64, &[(0, 4), (40, 16)]),
        ];
        assert_eq!(fullest_fit(&heaps[..5], 16), Some((3, 24, 16)));
        assert_eq!(fullest_fit(&heaps[..6], 16), Some((5, 32, 16)), "exact free bytes stop the search");
        assert_eq!(fullest_fit(&heaps, 49), None);
        for len in [1, 4, 8, 9, 16, 17, 24, 25, 48] {
            for n in 0..=heaps.len() {
                assert_eq!(fullest_fit(&heaps[..n], len), fullest_by_scan(&heaps[..n], len), "len {len}, {n} heaps");
            }
        }
    }

    #[test]
    fn pieces_given_back_join_both_neighbours() {
        let mut f = Free { pieces: BTreeMap::from([(2, 3), (14, 4)]), bytes: 7 };
        f.give_back(5, 3);
        assert_eq!(f.pieces, BTreeMap::from([(2, 6), (14, 4)]));
        f.give_back(10, 4);
        assert_eq!(f.pieces, BTreeMap::from([(2, 6), (10, 8)]));
        f.give_back(8, 2);
        assert_eq!(f.pieces, BTreeMap::from([(2, 16)]));
        f.give_back(0, 1);
        assert_eq!(f.pieces, BTreeMap::from([(0, 1), (2, 16)]));
        assert_eq!(f.bytes, 17);
    }

    fn unexpected_clock() -> Instant {
        panic!("this creation state should not need the clock");
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(creation.begin(unexpected_clock), Some(attempt));
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );

        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);

        let failed_at = due + HEAP_RETRY_DELAY;
        assert_eq!(creation.failed(retry, OOM, || failed_at), None);
        let next_due = failed_at + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| next_due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| next_due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));

        let successful = creation.begin(unexpected_clock).unwrap();
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(successful, attempt);
        assert!(!creation.succeeded(successful));
        assert_eq!(
            creation.failed(attempt, OOM, || next_due),
            Some(CreationNotice::OutOfMemory)
        );
    }

    #[test]
    fn outstanding_creations_cannot_change_a_newer_retry_epoch() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        let early_oom = creation.begin(unexpected_clock).unwrap();
        let early_ok = creation.begin(unexpected_clock).unwrap();
        let late_ok = creation.begin(unexpected_clock).unwrap();
        let late_oom = creation.begin(unexpected_clock).unwrap();
        let after_recovery_oom = creation.begin(unexpected_clock).unwrap();
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert_eq!(creation.failed(early_oom, OOM, unexpected_clock), None);
        assert!(!creation.succeeded(early_ok));

        let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
        assert!(!creation.succeeded(late_ok));
        assert_eq!(creation.failed(late_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));
        assert_eq!(creation.failed(after_recovery_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), Some(retry));
    }

    #[test]
    fn a_freed_range_bypasses_growth_during_cooldown_and_retry() {
        let start = Instant::now();
        let mut pool = Pool {
            heaps: vec![Some(Heap { heap: 17u8, size: HEAP, free: Free::first_taken(HEAP, HEAP), empty_since: None })],
            creation: HeapCreation::Ready(0),
            asked: false,
        };
        let growth = |pool: &mut Pool<u8>, now| match pool.request(STEP, || now) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            _ => panic!("expected to begin a heap creation"),
        };
        let initial_oom = growth(&mut pool, start);
        let old_oom = growth(&mut pool, start);
        let old_success = growth(&mut pool, start);
        assert_eq!(pool.creation.failed(initial_oom, OOM, || start), Some(CreationNotice::OutOfMemory));

        let first_due = start + HEAP_RETRY_DELAY;
        let failed_retry = growth(&mut pool, first_due);
        assert_eq!(pool.creation.failed(failed_retry, OOM, || first_due), None);
        assert_eq!(pool.creation.failed(old_oom, OOM, unexpected_clock), None);

        let reuse = |pool: &mut Pool<u8>| {
            pool.heaps[0].as_mut().unwrap().free.give_back(STEP, STEP);
            assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(17, 0, STEP)));
        };
        reuse(&mut pool);
        let next_due = first_due + HEAP_RETRY_DELAY;
        assert_eq!(pool.request(STEP, || next_due - Duration::from_millis(1)), None);
        let active = growth(&mut pool, next_due);
        assert!(!pool.creation.succeeded(old_success));
        reuse(&mut pool);
        assert_eq!(pool.request(STEP, unexpected_clock), None);
        assert!(pool.creation.succeeded(active));
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Grow(active)));
    }

    #[test]
    fn a_permanent_failure_wins_over_an_outstanding_retry_for_its_kind() {
        let start = Instant::now();
        let invalid = Some(HRESULT(crate::object::E_INVALIDARG));
        for failure in [invalid, None] {
            let [mut creation, mut other_kind] = [HeapCreation::Ready(0), HeapCreation::Ready(0)];
            let attempt = creation.begin(unexpected_clock).unwrap();
            let will_refuse = creation.begin(unexpected_clock).unwrap();
            let second_refusal = creation.begin(unexpected_clock).unwrap();
            assert_eq!(
                creation.failed(attempt, OOM, || start),
                Some(CreationNotice::OutOfMemory)
            );
            let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
            assert_eq!(
                creation.failed(will_refuse, failure, unexpected_clock),
                Some(CreationNotice::Refused)
            );
            assert!(!creation.succeeded(retry));
            assert_eq!(creation.failed(second_refusal, failure, unexpected_clock), None);
            assert_eq!(creation.begin(unexpected_clock), None);
            assert_eq!(other_kind.begin(unexpected_clock), Some(0));
        }
    }

    /// A buffer object's uploaded copy (`crate::shadow`'s
    /// `Shadow::uploaded_copy`) as it asks for it: a card-heap piece in the
    /// copies' pool with unordered access, of the asked width, given back
    /// when the host destroys it and then taken by the next one; a copy past
    /// the largest piece is left to the caller, which commits it. Skipped
    /// without a D3D12 device.
    #[test]
    fn uploaded_copies_are_card_heap_pieces_up_to_the_largest() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12CreateDevice,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("a device");
        let copy = |size| {
            buffer(
                &device,
                Kind::Card,
                crate::hostmem::Pool::Copies,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        };
        for size in [STEP, 3 * STEP, MOST] {
            let placed = copy(size).expect("placed in a card heap");
            // SAFETY: a live buffer.
            let desc = unsafe { placed.GetDesc() };
            assert_eq!(desc.Width, size);
            assert!(desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
            // SAFETY: as above.
            let at = unsafe { placed.GetGPUVirtualAddress() };
            drop(placed);
            let again = copy(size).expect("placed again");
            // SAFETY: as above.
            assert_eq!(unsafe { again.GetGPUVirtualAddress() }, at, "the piece given back is taken again");
        }
        assert!(copy(MOST + STEP).is_none(), "past the largest piece: committed by the caller");
    }

    /// vodka v0.9.0-rc.3 d5800d053: a buffer that refuses the piece that
    /// owns it is destroyed while that piece is still counted and taken,
    /// then the piece goes back: the caller gets `None` (and commits one),
    /// the pool's count is where it was, and the next buffer is placed at
    /// the same address. An upload piece in a pool no other test places
    /// in; skipped without a D3D12 device.
    #[test]
    fn a_buffer_that_refuses_its_piece_is_destroyed_before_the_piece_goes_back() {
        use windows::Win32::Foundation::E_FAIL;
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DDestructionNotifier};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12CreateDevice,
        };
        const POOL: crate::hostmem::Pool = crate::hostmem::Pool::Sharpen;
        fn charged() -> u64 {
            crate::hostmem::now().pools[POOL as usize][Kind::Upload.place() as usize]
        }
        static CHARGED_AT_DESTRUCTION: AtomicU64 = AtomicU64::new(u64::MAX);
        unsafe extern "system" fn destroyed(_: *mut c_void) {
            CHARGED_AT_DESTRUCTION.store(charged(), Ordering::Relaxed);
        }
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("a device");
        let (kind, state, flags) = (Kind::Upload, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        let before = charged();
        let refused = COUNT[2].load(Ordering::Relaxed);
        let mut address = 0;
        let failed = buffer_with(&device, kind, POOL, STEP, state, flags, |buffer, _| {
            assert_eq!(charged(), before + STEP, "the piece is counted before the attach");
            let notifier = buffer.cast::<ID3DDestructionNotifier>().expect("a destruction notifier");
            // SAFETY: a live buffer and a static callback that takes no context.
            unsafe {
                address = buffer.GetGPUVirtualAddress();
                notifier.RegisterDestructionCallback(Some(destroyed), std::ptr::null()).expect("registered");
            }
            Err(E_FAIL.into())
        });
        assert!(failed.is_none(), "the caller commits a buffer instead");
        assert_eq!(
            CHARGED_AT_DESTRUCTION.load(Ordering::Relaxed),
            before + STEP,
            "the buffer is destroyed while its piece is still taken"
        );
        assert_eq!(charged(), before, "the piece's last release takes its count back");
        assert_eq!(COUNT[2].load(Ordering::Relaxed), refused + 1);
        let again = buffer(&device, kind, POOL, STEP, state, flags).expect("placed");
        // SAFETY: a live buffer.
        assert_eq!(unsafe { again.GetGPUVirtualAddress() }, address, "the piece given back is taken again");
        assert_eq!(charged(), before + STEP);
        drop(again);
        assert_eq!(charged(), before, "and given back with its buffer");
    }

    #[test]
    fn released_heaps_wait_for_the_dropping_thread_within_a_bound_and_never_at_the_cards_target() {
        let pending = AtomicU64::new(0);
        assert!(may_defer(&pending, HEAP, None));
        assert!(may_defer(&pending, HEAP, Some((1000, 2000))));
        assert_eq!(pending.load(Ordering::Relaxed), 2 * HEAP);
        // 256 MiB: two 128 MiB heaps waiting, a third is dropped by its caller.
        assert!(!may_defer(&pending, HEAP, None));
        assert_eq!(pending.load(Ordering::Relaxed), 2 * HEAP);
        let pending = AtomicU64::new(0);
        assert!(!may_defer(&pending, HEAP, Some((2000, 2000))));
        assert_eq!(pending.load(Ordering::Relaxed), 0);
        // No budget known yet (target 0): not pressure.
        assert!(may_defer(&pending, HEAP, Some((5, 0))));
    }

    #[test]
    fn a_pc_heap_is_asked_for_once_while_room_is_short() {
        let mut pool = Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0), asked: false };
        assert_eq!(pool.install(Heap { heap: 1u8, size: PC_HEAP, free: Free::first_taken(PC_HEAP, STEP), empty_since: None }), 0);
        assert!(!pool.ask(), "a heap all but free has room");
        let len = PC_HEAP - PC_ROOM;
        assert_eq!(pool.request(len, unexpected_clock), Some(HeapRequest::Existing(1, 0, STEP)));
        assert!(pool.ask(), "a step under the room wanted");
        assert!(!pool.ask(), "one on its way already");
        assert_eq!(pool.install(Heap { heap: 2, size: PC_HEAP, free: Free::whole(PC_HEAP), empty_since: Some(0) }), 1);
        pool.asked = false;
        assert!(!pool.ask(), "the heap made ahead is room");
        // The fuller heap is taken from first, the one made ahead after it.
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(1, 0, STEP + len)));
        assert_eq!(pool.request(PC_HEAP, unexpected_clock), Some(HeapRequest::Existing(2, 1, 0)));
        assert_eq!(pool.heaps[1].as_ref().unwrap().empty_since, None);
        assert!(pool.ask());
    }

    #[test]
    fn the_sweep_keeps_one_empty_pc_heap() {
        let empty = |since| Some(Heap { heap: (), size: PC_HEAP, free: Free::whole(PC_HEAP), empty_since: Some(since) });
        let mut pool = Pool { heaps: vec![empty(0), None, empty(0), empty(4_000)], creation: HeapCreation::Ready(0), asked: false };
        assert_eq!(pool.idle_spares(PC_SPARE_IDLE_MS - 1).len(), 0, "none for long yet");
        assert_eq!(pool.idle_spares(PC_SPARE_IDLE_MS).len(), 2, "the two idle ones: the third is the spare kept");
        assert_eq!(pool.idle_spares(10 * PC_SPARE_IDLE_MS).len(), 0, "the last empty heap stays");
        assert_eq!(pool.heaps.iter().flatten().count(), 1);
    }

    #[test]
    fn trim_requires_a_continuously_empty_spare() {
        assert!(!spare_idle(None, 20_000));
        assert!(!spare_idle(Some(1_000), 999));
        assert!(!spare_idle(Some(1_000), 1_000 + SPARE_IDLE_MS - 1));
        assert!(spare_idle(Some(1_000), 1_000 + SPARE_IDLE_MS));
        assert!(!spare_idle(Some(6_001), 6_001));
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }
}
