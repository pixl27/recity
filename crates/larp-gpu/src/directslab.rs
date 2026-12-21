//! Small host copies packed as slices of shared buffers in the card's
//! memory the CPU maps (`GPU_UPLOAD`): `LARP_FED_DIRECT`, on by default on
//! a card with less than 10 GiB of memory of its own, `=0` turns it off.
//!
//! Ported from vodka v0.8.0 (82200c576, `crates/larp-gpu/src/directslab.rs`,
//! which vodka adapted from larp-more-better v0.6.3) onto this tree's
//! copies (`crate::shadow`). A buffer object's copy (`Shadow::uploaded_copy`)
//! and a taken buffer's copy (`Shadow::owned_copy`) of up to [`MAX_PAYLOAD`]
//! bytes take a slice of a 4 MiB buffer instead of 64 KiB of their own (a
//! committed buffer, or a piece of one of the layer's heaps): a copy of a
//! few hundred bytes, as most are, holds 4.5 KiB instead of 64 KiB.
//!
//! - Every slice starts and ends on [`ALIGN`] = 1,536 bytes, the least
//!   common multiple of 512 (a placed footprint), 256 (a constant view),
//!   16 (a raw view's window), 12 (a typed view of three 32-bit words) and
//!   8, 4, 2, 1: a view or copy that was on its element in a buffer of its
//!   own is on it in the slice. Each slice has [`VIEW_SLACK`] bytes past
//!   its copy's, the slack a typed view reaches past the title's elements
//!   (`crate::descriptor::host`).
//! - Buffer objects' copies and taken buffers' copies have pools of their
//!   own, so that copies of different lifetimes do not pin each other's
//!   slabs.
//! - A slice let go (its last [`DirectLease`]: the copy's, and those of the
//!   descriptors made on it) goes back through `crate::host::retire`, the
//!   wait every resource a descriptor kept goes through: its range is free
//!   again once every submission running or being registered when it was
//!   let go has finished. Until then no other copy is placed there.
//! - A slice used again is zeroed by the CPU before it is handed out
//!   (write-combined stores, then a store fence), so a copy reads zeros
//!   where nothing was written, as a committed buffer does. A new slab is
//!   zeroed by its creation.
//! - A slab no slice uses is kept while it is its pool's only such slab
//!   (a spare); another one goes at once, released with no lock held. Copies
//!   that come and go at a slab's edge then do not make and release a 4 MiB
//!   buffer each time (vodka releases every empty slab at once).
//! - `LARP_FED_DIRECT_PACK` (on by default; vodka v0.9.0-rc.3 c68d37df1,
//!   with 2d2073bad's removal of its over-budget refusal): a slice goes in
//!   the fullest slab that has one free run it fits, so that the sparser
//!   slabs empty out; and a new slab is made only while the slabs of both
//!   pools together, it included, stay within a sixteenth of the card's
//!   budget (64 to 256 MiB) and within twice the live slices' bytes plus
//!   32 MiB. A copy refused a slab is made as before. `=0`: the oldest
//!   slab with room, and no bound.
//!
//! The copies hold their slice's lease, and so do the host descriptors made
//! on it (`crate::descriptor::host::KeptResource`, by
//! [`capture_view_lease`] around their making), as a descriptor holds the
//! buffer it views: two slices share one `ID3D12Resource`, so holding the
//! resource no longer keeps a copy's bytes.
//!
//! Lock order: a pool's lock is taken with no other lock of this module
//! held, and nothing under it calls the host or another module (slabs are
//! made and released outside it).
//!
//! [`VIEW_SLACK`]: crate::descriptor::host::VIEW_SLACK

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The step of every slice's start and length: `lcm(512, 256, 16, 12, 8,
/// 4, 2, 1)`.
pub(crate) const ALIGN: u64 = 1536;

/// A slab's bytes: one committed buffer of the card's memory the CPU maps.
const SLAB_SIZE: u64 = 4 << 20;

/// The bytes of a slab slices are cut from: the whole steps of [`ALIGN`] in
/// it (the last 1,024 bytes are no slice's).
const USABLE: u64 = (SLAB_SIZE / ALIGN) * ALIGN;

/// The largest slice, its copy's bytes and their slack together. A larger
/// copy is at least 75 % of the 64 KiB it takes alone, and would cut the
/// slabs into pieces too large to place again.
const MAX_SLICE: u64 = 48 << 10;

/// The largest copy that takes a slice.
pub(crate) const MAX_PAYLOAD: u64 = MAX_SLICE - crate::descriptor::host::VIEW_SLACK;

/// What a copy takes without a slice: 64 KiB, a committed buffer's or a
/// heap piece's least (`Shadow::uploaded_copy`, `Shadow::owned_copy`).
const ALONE: u64 = 64 << 10;

// A page of `crate::memory`'s views is a copy's from its start, with
// nothing below: never a slice.
const _: () = assert!(MAX_SLICE < crate::pager::PAGE as u64);
const _: () = assert!(MAX_SLICE % ALIGN == 0 && USABLE % ALIGN == 0);

/// The pools: copies of different lifetimes apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolKind {
    /// Buffer objects' copies (`crate::bufobj`).
    Uploaded,
    /// Taken buffers' copies (`crate::wcheap`, `crate::regions::in_taken`).
    Taken,
}

/// The free ranges of one slab, by offset, none touching another: joined
/// with their neighbours as they come back.
#[derive(Default)]
struct FreeRuns {
    spans: BTreeMap<u64, u64>,
    bytes: u64,
}

impl FreeRuns {
    /// The lowest free range of `len` bytes or more: its first `len` bytes'
    /// offset, the rest left free.
    fn take(&mut self, len: u64) -> Option<u64> {
        if self.bytes < len {
            return None;
        }
        let (&at, &span) = self.spans.iter().find(|&(_, &n)| n >= len)?;
        self.spans.remove(&at);
        if span > len {
            self.spans.insert(at + len, span - len);
        }
        self.bytes -= len;
        Some(at)
    }

    /// `[at, at + len)` free again, joined with the free ranges it touches.
    fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut bytes) = (at, len);
        if let Some((&before, &before_len)) = self.spans.range(..at).next_back()
            && before + before_len == at
        {
            self.spans.remove(&before);
            from = before;
            bytes += before_len;
        }
        if let Some(after_len) = self.spans.remove(&(at + len)) {
            bytes += after_len;
        }
        self.spans.insert(from, bytes);
        self.bytes += len;
    }
}

/// What of one slab is used.
#[derive(Default)]
struct SlabRanges {
    /// Bytes from here on were never handed out (and are still zero).
    bump: u64,
    free: FreeRuns,
    /// Slices handed out and not let go.
    live: u32,
    /// Slices let go whose range waits for the card.
    retiring: u32,
}

impl SlabRanges {
    /// A slice of `len` bytes (a multiple of [`ALIGN`]): its offset, and
    /// whether it was used before (and must be zeroed).
    fn take(&mut self, len: u64) -> Option<(u64, bool)> {
        let slice = if let Some(at) = self.free.take(len) {
            (at, true)
        } else if self.bump + len <= USABLE {
            let at = self.bump;
            self.bump += len;
            (at, false)
        } else {
            return None;
        };
        self.live += 1;
        Some(slice)
    }

    /// A slice let go: its range waits for the card.
    fn retire(&mut self) {
        self.live -= 1;
        self.retiring += 1;
    }

    /// The range of a slice let go is free again; whether the slab is
    /// unused then.
    fn reclaim(&mut self, at: u64, len: u64) -> bool {
        self.retiring -= 1;
        self.free.give(at, len);
        self.unused()
    }

    fn unused(&self) -> bool {
        self.live == 0 && self.retiring == 0
    }
}

/// One slab: its buffer, where the CPU maps it and where the card sees it.
struct Slab<B> {
    buffer: B,
    data: usize,
    gpu: u64,
    ranges: SlabRanges,
    /// Its bytes in [`BACKING`], given back after the buffer (dropped
    /// last); none in tests of the pool alone.
    _charge: Option<SlabCharge>,
}

/// The bytes of the slabs of both pools, those being made included.
static BACKING: AtomicU64 = AtomicU64::new(0);

/// A slab's bytes counted in a total of slabs ([`BACKING`]) from before its
/// buffer is made until it is released: two threads that make one at once
/// cannot both take the last place.
struct SlabCharge(&'static AtomicU64);

impl SlabCharge {
    /// A slab's bytes counted in `backing`, if `may` lets a slab be added
    /// to the bytes counted now.
    fn reserve(backing: &'static AtomicU64, may: impl Fn(u64) -> bool) -> Option<SlabCharge> {
        backing.fetch_update(Relaxed, Relaxed, |now| may(now).then(|| now + SLAB_SIZE)).ok()?;
        Some(SlabCharge(backing))
    }
}

impl Drop for SlabCharge {
    fn drop(&mut self) {
        self.0.fetch_sub(SLAB_SIZE, Relaxed);
    }
}

/// Whether one more slab may be made ([`pack`]): the slabs' bytes with it
/// (`backing` now) within a sixteenth of the card's `budget` (0 unknown),
/// 64 to 256 MiB, and within twice the `live` slices' bytes plus 32 MiB.
fn may_grow(live: u64, backing: u64, budget: u64) -> bool {
    let cap = (budget / 16).clamp(64 << 20, 256 << 20);
    let next = backing.saturating_add(SLAB_SIZE);
    next <= cap && next <= live.saturating_mul(2).saturating_add(32 << 20)
}

/// The slab ([`pack`]) a slice of `len` bytes goes in: the one with the
/// least room that has a free run of `len` or its never-used end, the lower
/// number where two have as much. Room alone is not enough: the free ranges
/// may all be shorter.
fn fullest<'a>(slabs: impl Iterator<Item = (u64, &'a SlabRanges)>, len: u64) -> Option<u64> {
    slabs
        .filter_map(|(slab, r)| {
            let end = USABLE - r.bump;
            let fits = end >= len || (r.free.bytes >= len && r.free.spans.values().any(|&n| n >= len));
            fits.then_some((end + r.free.bytes, slab))
        })
        .min()
        .map(|(_, slab)| slab)
}

// SAFETY: a D3D12 resource is free-threaded; `data` is the slab's mapping,
// whose ranges are written only by the holder of their slice.
unsafe impl Send for Slab<ID3D12Resource> {}

/// A pool's slabs, by a number never given to another (oldest first).
struct SlabPool<B> {
    next: u64,
    slabs: BTreeMap<u64, Slab<B>>,
}

/// A slice cut in a pool: its slab's number, its offset there, its slab's
/// buffer, mapping and card address, and whether it must be zeroed.
struct Cut<B> {
    slab: u64,
    at: u64,
    buffer: B,
    data: usize,
    gpu: u64,
    used: bool,
}

impl<B: Clone> SlabPool<B> {
    const fn new() -> Self {
        Self { next: 1, slabs: BTreeMap::new() }
    }

    /// A slice of `len` bytes in a slab there is, the oldest first, so that
    /// the newest empty out and go first.
    fn take(&mut self, len: u64) -> Option<Cut<B>> {
        self.slabs.iter_mut().find_map(|(&slab, s)| {
            let (at, used) = s.ranges.take(len)?;
            Some(Cut { slab, at, buffer: s.buffer.clone(), data: s.data, gpu: s.gpu + at, used })
        })
    }

    /// A slice of `len` bytes in the fullest slab it fits ([`fullest`]).
    fn take_fullest(&mut self, len: u64) -> Option<Cut<B>> {
        let slab = fullest(self.slabs.iter().map(|(&n, s)| (n, &s.ranges)), len)?;
        let s = self.slabs.get_mut(&slab)?;
        let (at, used) = s.ranges.take(len)?;
        Some(Cut { slab, at, buffer: s.buffer.clone(), data: s.data, gpu: s.gpu + at, used })
    }

    /// A new slab, with its first slice of `len` bytes cut, its bytes
    /// counted by `charge` while it lives.
    fn add(&mut self, buffer: B, data: usize, gpu: u64, len: u64, charge: Option<SlabCharge>) -> Cut<B> {
        let slab = self.next;
        self.next += 1;
        let mut ranges = SlabRanges::default();
        let (at, used) = ranges.take(len).expect("a slice fits a new slab");
        self.slabs.insert(slab, Slab { buffer: buffer.clone(), data, gpu, ranges, _charge: charge });
        Cut { slab, at, buffer, data, gpu: gpu + at, used }
    }

    /// A slice of slab `slab` let go: the slab notes it. False if there is
    /// no such slab (none: every slice's slab outlives it).
    fn retire(&mut self, slab: u64) -> bool {
        self.slabs.get_mut(&slab).map(|s| s.ranges.retire()).is_some()
    }

    /// The range of a slice let go is free again: the slab to release, if
    /// that left two unused (the newer one goes; the older stays the spare).
    fn reclaim(&mut self, slab: u64, at: u64, len: u64) -> Option<Slab<B>> {
        if !self.slabs.get_mut(&slab)?.ranges.reclaim(at, len) {
            return None;
        }
        let other = self.slabs.iter().find(|&(&n, s)| n != slab && s.ranges.unused()).map(|(&n, _)| n)?;
        self.slabs.remove(&slab.max(other))
    }

    /// Slabs alive and slices waiting for the card.
    #[cfg(test)]
    fn counts(&self) -> (usize, u32) {
        (self.slabs.len(), self.slabs.values().map(|s| s.ranges.retiring).sum())
    }
}

static UPLOADED: Mutex<SlabPool<ID3D12Resource>> = Mutex::new(SlabPool::new());
static TAKEN: Mutex<SlabPool<ID3D12Resource>> = Mutex::new(SlabPool::new());

fn pool(kind: PoolKind) -> std::sync::MutexGuard<'static, SlabPool<ID3D12Resource>> {
    match kind {
        PoolKind::Uploaded => &UPLOADED,
        PoolKind::Taken => &TAKEN,
    }
    .lock()
    .unwrap_or_else(|e| e.into_inner())
}

/// Since the start: slabs made and released; slices handed out (new and
/// used again) and let go; slabs that could not be made. Now: slices live
/// by pool, their slices' and their copies' bytes, slices waiting for the
/// card.
mod count {
    use std::sync::atomic::AtomicU64;

    pub(super) static SLABS_MADE: AtomicU64 = AtomicU64::new(0);
    pub(super) static SLABS_GONE: AtomicU64 = AtomicU64::new(0);
    pub(super) static NEW: AtomicU64 = AtomicU64::new(0);
    pub(super) static AGAIN: AtomicU64 = AtomicU64::new(0);
    pub(super) static LET_GO: AtomicU64 = AtomicU64::new(0);
    pub(super) static NOT_MADE: AtomicU64 = AtomicU64::new(0);
    /// Slabs not made for the bound of `LARP_FED_DIRECT_PACK`.
    pub(super) static BOUNDED: AtomicU64 = AtomicU64::new(0);
    pub(super) static LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static SLICE_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static WAITING: AtomicU64 = AtomicU64::new(0);
}

fn slab_gone<B>(slab: Slab<B>) {
    count::SLABS_GONE.fetch_add(1, Relaxed);
    drop(slab);
}

/// A copy's hold of its slice. The last one dropped lets the slice go
/// ([`SliceBack`]). The copy holds one; each host descriptor made on the
/// slice holds another for as long as it keeps its resource.
pub(crate) struct DirectLease {
    kind: PoolKind,
    slab: u64,
    at: u64,
    len: u64,
    payload: u64,
}

impl Drop for DirectLease {
    fn drop(&mut self) {
        if !pool(self.kind).retire(self.slab) {
            return;
        }
        count::LIVE[self.kind as usize].fetch_sub(1, Relaxed);
        count::SLICE_BYTES.fetch_sub(self.len, Relaxed);
        count::COPY_BYTES.fetch_sub(self.payload, Relaxed);
        count::LET_GO.fetch_add(1, Relaxed);
        count::WAITING.fetch_add(1, Relaxed);
        // A submission running, or being registered, may still read or
        // write the slice: its range is free once they have finished.
        crate::host::retire(SliceBack { kind: self.kind, slab: self.slab, at: self.at, len: self.len });
    }
}

/// A slice let go, on its way back: dropped by `crate::host::retire` once
/// the card is done with it, which frees its range.
struct SliceBack {
    kind: PoolKind,
    slab: u64,
    at: u64,
    len: u64,
}

impl Drop for SliceBack {
    fn drop(&mut self) {
        count::WAITING.fetch_sub(1, Relaxed);
        let gone = pool(self.kind).reclaim(self.slab, self.at, self.len);
        if let Some(slab) = gone {
            slab_gone(slab);
        }
    }
}

/// A slice handed out ([`alloc`]).
pub(crate) struct DirectAlloc {
    pub(crate) buffer: ID3D12Resource,
    /// The card's address of the slice's first byte.
    pub(crate) gpu: u64,
    /// The slice's first byte in `buffer`.
    pub(crate) base_offset: u64,
    /// The slice's bytes: the copy's, its slack, up to the next [`ALIGN`].
    pub(crate) alloc_len: u64,
    pub(crate) lease: Arc<DirectLease>,
}

/// `LARP_FED_DIRECT` read: `Some(false)` off, `Some(true)` on, `None` the
/// card says.
fn asked(value: Option<&str>) -> Option<bool> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Some(false),
        Some("1" | "on" | "true" | "yes") => Some(true),
        _ => None,
    }
}

/// Whether slices are wanted, by the switch or else by the card's own
/// memory (`dedicated`, 0 unknown): under 10 GiB, vodka's line.
fn wanted(asked: Option<bool>, dedicated: u64) -> bool {
    asked.unwrap_or(dedicated != 0 && dedicated < (10 << 30))
}

/// Whether copies take slices this run: decided at the first small copy,
/// and said then (INFO).
static ON: OnceLock<bool> = OnceLock::new();

fn on(host: &crate::host::Host) -> bool {
    *ON.get_or_init(|| {
        let value = std::env::var("LARP_FED_DIRECT").ok();
        let asked = asked(value.as_deref());
        let dedicated = host.adapter_memory();
        let can = host.direct_slabs_possible();
        let on = wanted(asked, dedicated) && can;
        let pack_value = std::env::var("LARP_FED_DIRECT_PACK").ok();
        let pack = *PACK.get_or_init(|| pack_asked(pack_value.as_deref()));
        tracing::info!(
            pack,
            asked = pack_value.as_deref().unwrap_or("(unset)"),
            "direct slabs pack (LARP_FED_DIRECT_PACK): a slice goes in the fullest slab it fits, and slabs are made \
             only within a 16th of the card's budget (64 to 256 MiB) and twice the live slices plus 32 MiB; =0: the \
             oldest slab with room, no bound"
        );
        tracing::info!(
            on,
            asked = value.as_deref().unwrap_or("(unset)"),
            dedicated_mb = dedicated >> 20,
            gpu_upload_and_enhanced_barriers = can,
            "direct slabs (LARP_FED_DIRECT): small copies (buffer objects', taken buffers', up to {} bytes) as slices \
             of shared 4 MiB buffers in the card's memory the CPU maps, instead of 64 KiB each; on by default under \
             10 GiB of the card's own memory, =0 turns it off",
            MAX_PAYLOAD
        );
        on
    })
}

/// `LARP_FED_DIRECT_PACK` (module comment): decided with [`ON`].
static PACK: OnceLock<bool> = OnceLock::new();

/// `LARP_FED_DIRECT_PACK` read: on unless `0`, `off`, `false` or `no`.
fn pack_asked(value: Option<&str>) -> bool {
    !matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false" | "no"))
}

/// Whether slices go in the fullest slab and slabs are bounded.
fn pack() -> bool {
    PACK.get() != Some(&false)
}

/// Whether slices are off this run, once that is decided (at the first
/// small copy): the makers of copies then skip the look [`alloc`] needs.
pub(crate) fn off() -> bool {
    ON.get() == Some(&false)
}

/// A slice's bytes for a copy of `len` bytes, its slack and the step
/// together; `None` past [`MAX_PAYLOAD`].
fn slice_len(len: u64) -> Option<u64> {
    (len <= MAX_PAYLOAD).then(|| (len + crate::descriptor::host::VIEW_SLACK).next_multiple_of(ALIGN))
}

/// [`slice_len`], and none for a readback object's copy: its copy-back
/// ranges are offsets from its buffer's first byte (`crate::copyback`), and
/// its sends ask its buffer back to the common state (`crate::host`
/// `readback_up_to_common`), which a slab shared with others must not.
fn eligible(len: u64, readback: bool) -> Option<u64> {
    if readback { None } else { slice_len(len) }
}

/// A zeroed slice for a copy of `len` bytes in pool `kind`: `None` where
/// the copy is too large or a readback object's (`readback`, asked only
/// where slices are on), where slices are off, or where no slab could be
/// made (the copy is then made as before).
pub(crate) fn alloc(kind: PoolKind, len: u64, readback: impl FnOnce() -> bool) -> Option<DirectAlloc> {
    slice_len(len)?;
    let host = crate::host::host()?;
    if !on(host) {
        return None;
    }
    let alloc_len = eligible(len, readback())?;
    let pack = pack();
    let take = |p: &mut SlabPool<ID3D12Resource>| if pack { p.take_fullest(alloc_len) } else { p.take(alloc_len) };
    let cut = take(&mut pool(kind));
    let cut = match cut {
        Some(cut) => cut,
        None => {
            // Counted before it is made, so that two threads cannot both
            // take the last place; given back if it is not kept.
            let live = count::SLICE_BYTES.load(Relaxed);
            let budget = if pack { crate::cardmem::figures().map_or(0, |f| f.budget) } else { 0 };
            let Some(charge) = SlabCharge::reserve(&BACKING, |backing| !pack || may_grow(live, backing, budget)) else {
                count::BOUNDED.fetch_add(1, Relaxed);
                return None;
            };
            // A new slab, made with no lock held.
            let Some((buffer, data)) = host.direct_slab_buffer(SLAB_SIZE).filter(|(_, data)| !data.is_null()) else {
                if count::NOT_MADE.fetch_add(1, Relaxed) == 0 {
                    tracing::warn!("direct slabs: a 4 MiB buffer in the card's memory the CPU maps could not be made");
                }
                return None;
            };
            crate::host::name(&buffer, || match kind {
                PoolKind::Uploaded => "direct slab: buffer objects' copies (4 MiB)".to_owned(),
                PoolKind::Taken => "direct slab: taken buffers' copies (4 MiB)".to_owned(),
            });
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut p = pool(kind);
            // Another thread may have made a slab meanwhile: this one is
            // released (with the lock let go) rather than held for one slice.
            match take(&mut p) {
                Some(cut) => {
                    drop(p);
                    drop(buffer);
                    drop(charge);
                    cut
                }
                None => {
                    count::SLABS_MADE.fetch_add(1, Relaxed);
                    p.add(buffer, data as usize, gpu, alloc_len, Some(charge))
                }
            }
        }
    };
    if cut.used {
        count::AGAIN.fetch_add(1, Relaxed);
        // SAFETY: `cut.at + alloc_len <= USABLE <= SLAB_SIZE`, in the slab's
        // mapping; the range is this slice's alone, and the card is done
        // with it (it came back through `crate::host::retire`).
        unsafe { zero_slice((cut.data as *mut u8).add(cut.at as usize), alloc_len as usize) };
    } else {
        count::NEW.fetch_add(1, Relaxed);
    }
    count::LIVE[kind as usize].fetch_add(1, Relaxed);
    count::SLICE_BYTES.fetch_add(alloc_len, Relaxed);
    count::COPY_BYTES.fetch_add(len, Relaxed);
    Some(DirectAlloc {
        buffer: cut.buffer,
        gpu: cut.gpu,
        base_offset: cut.at,
        alloc_len,
        lease: Arc::new(DirectLease { kind, slab: cut.slab, at: cut.at, len: alloc_len, payload: len }),
    })
}

/// Zeroes `len` bytes at `data`, then fences the stores (the mapping is
/// write-combined: the card must see the zeros before any later
/// submission).
///
/// SAFETY: `len` writable bytes at `data`, the caller's alone, which the
/// card does not access.
unsafe fn zero_slice(data: *mut u8, len: usize) {
    // SAFETY: by the contract.
    unsafe {
        std::ptr::write_bytes(data, 0, len);
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_sfence();
    }
}

// The slice a host descriptor is made on, noted while it is made
// ([`capture_view_lease`]): `None` outside a making, `Some(None)` in one
// that noted none yet.
thread_local! {
    static VIEW_LEASE: RefCell<Option<Option<Arc<DirectLease>>>> = const { RefCell::new(None) };
}

/// Puts the outer making's capture back (a making inside another).
struct CaptureScope(Option<Option<Arc<DirectLease>>>);

impl Drop for CaptureScope {
    fn drop(&mut self) {
        let _ = VIEW_LEASE.replace(self.0.take());
    }
}

/// `make()`, with the lease of the slice it made a descriptor on, if any:
/// noted by `Shadow::gpu` and `Shadow::offset` ([`note_view_lease`]), which
/// every view of a copy is made through. Nothing is noted where slices
/// are off.
pub(crate) fn capture_view_lease<R>(make: impl FnOnce() -> R) -> (R, Option<Arc<DirectLease>>) {
    // The making may make the first copy itself: undecided is taken as on.
    if ON.get() == Some(&false) {
        return (make(), None);
    }
    let scope = CaptureScope(VIEW_LEASE.replace(Some(None)));
    let made = make();
    let lease = VIEW_LEASE.take().flatten();
    drop(scope);
    (made, lease)
}

/// A view is being made on the slice `lease` holds (a copy's address or
/// offset asked): noted for the making's [`capture_view_lease`], if one runs
/// on this thread. A making notes one slice, the first: a view is made of
/// one copy (a counter is never made, `descriptor::host`), so a second is
/// none of the view's.
pub(crate) fn note_view_lease(lease: &Arc<DirectLease>) {
    VIEW_LEASE.with_borrow_mut(|capture| match capture {
        Some(held @ None) => *held = Some(lease.clone()),
        // Never seen: said once (WARN), in case a making ever touches a copy
        // other than the one it views.
        Some(Some(first)) if !Arc::ptr_eq(first, lease) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!("direct slabs: one descriptor's making noted two slices; the first one's lease is held")
            });
        }
        _ => {}
    });
}

/// At most every 10 s, from the submitting thread (`crate::shadow`
/// `trim_uploads`): the INFO line of the slabs and slices, when there are
/// any.
pub(crate) fn tick() {
    const EVERY_MS: u64 = 10_000;
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    // Decided, and said, at the run's first sweep if no small copy came
    // before it: the start line is there whatever the title makes.
    if ON.get().is_none()
        && let Some(host) = crate::host::host()
    {
        on(host);
    }
    if ON.get() != Some(&true) {
        return;
    }
    let now = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + EVERY_MS;
    let last = LAST.load(Relaxed);
    if now < last + EVERY_MS || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let made = count::SLABS_MADE.load(Relaxed);
    if made == 0 {
        return;
    }
    let alive = made.saturating_sub(count::SLABS_GONE.load(Relaxed));
    let [uploaded, taken] = [0, 1].map(|i| count::LIVE[i].load(Relaxed));
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    let held = alive * SLAB_SIZE;
    let saved = mb((uploaded + taken) * ALONE) - mb(held);
    tracing::info!(
        "direct slabs (LARP_FED_DIRECT): {alive} slabs of 4 MiB alive ({:.0} MB; {made} made, {} released since the \
         start), {} small copies in them ({uploaded} buffer objects', {taken} taken buffers'; {:.1} MB of their \
         bytes in {:.1} MB of slices): {saved:.1} MB less than at 64 KiB each; slices new {}, used again {}, let go {}, \
         waiting for the card {}; slabs not made {}, not made for the bound (LARP_FED_DIRECT_PACK) {}",
        mb(held),
        count::SLABS_GONE.load(Relaxed),
        uploaded + taken,
        mb(count::COPY_BYTES.load(Relaxed)),
        mb(count::SLICE_BYTES.load(Relaxed)),
        count::NEW.load(Relaxed),
        count::AGAIN.load(Relaxed),
        count::LET_GO.load(Relaxed),
        count::WAITING.load(Relaxed),
        count::NOT_MADE.load(Relaxed),
        count::BOUNDED.load(Relaxed),
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_step_is_the_least_common_multiple_of_every_alignment_a_view_or_copy_needs() {
        let needs = [512u64, 256, 16, 12, 8, 4, 2, 1];
        // The least number all of them divide, counted up from 1.
        let least = (1u64..).find(|n| needs.iter().all(|d| n % d == 0)).unwrap();
        assert_eq!(least, 1536);
        assert_eq!(ALIGN, least);
        // 4 MiB holds 2,730 whole steps (4,194,304 / 1,536 = 2,730.67).
        assert_eq!(USABLE, 2730 * 1536);
        assert_eq!(SLAB_SIZE - USABLE, 1024);
    }

    #[test]
    fn a_slice_has_the_copy_its_slack_and_the_step_and_large_copies_have_none() {
        // (len + 4,096) rounded up to 1,536, worked out by hand.
        assert_eq!(slice_len(0), Some(4608));
        assert_eq!(slice_len(1), Some(4608));
        assert_eq!(slice_len(512), Some(4608));
        assert_eq!(slice_len(513), Some(6144));
        assert_eq!(slice_len(4096), Some(9216));
        // 48 KiB - 4 KiB = 45,056 bytes: the largest, a 48 KiB slice.
        assert_eq!(MAX_PAYLOAD, 45_056);
        assert_eq!(slice_len(45_056), Some(49_152));
        assert_eq!(slice_len(45_057), None);
        assert_eq!(slice_len(u64::MAX), None);
        for len in (0..=MAX_PAYLOAD).step_by(97) {
            let n = slice_len(len).unwrap();
            assert_eq!(n % ALIGN, 0);
            assert!(n >= len + 4096 && n < len + 4096 + ALIGN);
        }
    }

    #[test]
    fn a_readback_objects_copy_takes_no_slice() {
        assert_eq!(eligible(100, false), Some(4608));
        assert_eq!(eligible(100, true), None);
        assert_eq!(eligible(MAX_PAYLOAD + 1, false), None);
    }

    #[test]
    fn free_ranges_join_their_left_right_and_both_neighbours() {
        let mut f = FreeRuns::default();
        f.give(0, ALIGN);
        f.give(2 * ALIGN, ALIGN);
        assert_eq!(f.spans.len(), 2);
        assert_eq!(f.bytes, 2 * ALIGN);
        // Between the two: one range of three steps.
        f.give(ALIGN, ALIGN);
        assert_eq!(f.spans.iter().map(|(&a, &n)| (a, n)).collect::<Vec<_>>(), [(0, 3 * ALIGN)]);
        assert_eq!(f.bytes, 3 * ALIGN);
        assert_eq!(f.take(2 * ALIGN), Some(0));
        assert_eq!(f.spans.iter().map(|(&a, &n)| (a, n)).collect::<Vec<_>>(), [(2 * ALIGN, ALIGN)]);
        assert_eq!(f.take(2 * ALIGN), None, "one step is left");
        assert_eq!(f.take(ALIGN), Some(2 * ALIGN));
        assert_eq!(f.bytes, 0);
        // Right neighbour alone.
        f.give(5 * ALIGN, ALIGN);
        f.give(4 * ALIGN, ALIGN);
        assert_eq!(f.spans.iter().map(|(&a, &n)| (a, n)).collect::<Vec<_>>(), [(4 * ALIGN, 2 * ALIGN)]);
        // The lowest range that fits is taken, not the first given.
        f.give(10 * ALIGN, 3 * ALIGN);
        f.give(0, ALIGN);
        assert_eq!(f.take(3 * ALIGN), Some(10 * ALIGN));
        assert_eq!(f.take(ALIGN), Some(0));
    }

    #[test]
    fn a_slab_is_cut_up_to_its_last_whole_step_and_reuses_only_ranges_given_back() {
        let mut r = SlabRanges::default();
        for at in (0..USABLE).step_by(ALIGN as usize) {
            assert_eq!(r.take(ALIGN), Some((at, false)));
        }
        assert_eq!(r.take(ALIGN), None, "the last 1,024 bytes are no slice's");
        assert_eq!(r.live, 2730);
        // Let go: not free until it comes back.
        r.retire();
        assert_eq!(r.take(ALIGN), None);
        assert!(!r.reclaim(ALIGN, ALIGN));
        assert_eq!(r.take(ALIGN), Some((ALIGN, true)), "used before: to be zeroed");
    }

    #[test]
    fn a_slab_is_unused_only_when_nothing_is_live_or_waiting() {
        let mut r = SlabRanges::default();
        assert_eq!(r.take(ALIGN), Some((0, false)));
        assert_eq!(r.take(2 * ALIGN), Some((ALIGN, false)));
        r.retire();
        r.retire();
        assert!(!r.reclaim(ALIGN, 2 * ALIGN), "one still waits");
        assert!(r.reclaim(0, ALIGN));
        // Given back whole: one range from 0, then fresh bytes from 3 steps.
        assert_eq!(r.free.spans.iter().map(|(&a, &n)| (a, n)).collect::<Vec<_>>(), [(0, 3 * ALIGN)]);
        assert_eq!(r.take(4 * ALIGN), Some((3 * ALIGN, false)));
    }

    #[test]
    fn a_pool_keeps_one_unused_slab_and_lets_a_second_go() {
        let mut p = SlabPool::<u32>::new();
        let a = p.add(1, 0, 0x1000_0000, ALIGN, None);
        assert_eq!((a.slab, a.at, a.gpu, a.used), (1, 0, 0x1000_0000, false));
        // Next slice: the oldest slab, after the first.
        let b = p.take(ALIGN).unwrap();
        assert_eq!((b.slab, b.at, b.gpu), (1, ALIGN, 0x1000_0000 + ALIGN));
        let c = p.add(2, 0, 0x2000_0000, USABLE, None);
        assert_eq!(c.slab, 2);
        assert!(p.retire(1) && p.retire(1) && p.retire(2));
        assert_eq!(p.counts(), (2, 3));
        assert!(p.reclaim(1, 0, ALIGN).is_none());
        // Slab 1 unused, the only one: the spare, kept.
        assert!(p.reclaim(1, ALIGN, ALIGN).is_none());
        // Slab 2 unused too: the newer of the two goes.
        let gone = p.reclaim(2, 0, USABLE).expect("a second unused slab goes");
        assert_eq!(gone.buffer, 2);
        assert_eq!(p.counts(), (1, 0));
        // The spare is used again from its first byte, zeroed.
        let d = p.take(ALIGN).unwrap();
        assert_eq!((d.slab, d.at, d.used), (1, 0, true));
        assert!(!p.retire(9), "no such slab");
        assert!(p.reclaim(9, 0, ALIGN).is_none());
    }

    #[test]
    fn an_older_unused_slab_stays_the_spare_when_a_newer_empties_first() {
        let mut p = SlabPool::<u32>::new();
        let _ = p.add(1, 0, 0, ALIGN, None);
        let _ = p.add(2, 0, 0, ALIGN, None);
        assert!(p.retire(2));
        assert!(p.reclaim(2, 0, ALIGN).is_none(), "the only unused one");
        assert!(p.retire(1));
        let gone = p.reclaim(1, 0, ALIGN).expect("two unused");
        assert_eq!(gone.buffer, 2, "the newer goes, the older stays");
        assert_eq!(p.slabs.keys().copied().collect::<Vec<_>>(), [1]);
    }

    /// vodka v0.9.0-rc.3 c68d37df1: the slab with the least room that has
    /// one free run the slice fits, the lower number on a tie; free bytes in
    /// runs too short do not count.
    #[test]
    fn the_fullest_slab_with_one_run_the_slice_fits_is_chosen() {
        let sparse = SlabRanges::default();
        let mut full = SlabRanges { bump: USABLE, ..Default::default() };
        full.free.give(0, ALIGN);
        full.free.give(3 * ALIGN, ALIGN);
        let pick = |r: &SlabRanges| fullest([(1, &sparse), (3, r), (2, r)].into_iter(), 2 * ALIGN);
        assert_eq!(pick(&full), Some(1), "two free steps, but apart");
        assert_eq!(fullest([(2, &full)].into_iter(), 2 * ALIGN), None);
        full.free.give(ALIGN, ALIGN);
        assert_eq!(pick(&full), Some(2), "three steps free, two of them together: fuller than the empty one");
    }

    #[test]
    fn a_pool_packs_the_fullest_slab_or_with_the_pack_off_the_oldest() {
        let mut p = SlabPool::<u32>::new();
        let _ = p.add(1, 0, 0, ALIGN, None);
        // Slab 2 has two steps left at its end.
        let _ = p.add(2, 0, 0, USABLE - 2 * ALIGN, None);
        assert_eq!(p.take(ALIGN).map(|c| c.slab), Some(1), "off: the oldest with room");
        assert_eq!(p.take_fullest(ALIGN).map(|c| c.slab), Some(2));
        assert_eq!(p.take_fullest(ALIGN).map(|c| c.slab), Some(2));
        assert_eq!(p.take_fullest(ALIGN).map(|c| c.slab), Some(1), "slab 2 is full");
    }

    /// A 16th of the budget, 64 to 256 MiB: 512 MiB gives 64, 2 GiB 128,
    /// 8 GiB 256. And twice the live slices plus 32 MiB.
    #[test]
    fn slabs_grow_within_a_share_of_the_budget_and_twice_the_live_slices() {
        let mib = 1 << 20;
        for (budget, cap) in [(0, 64), (512, 64), (2048, 128), (8192, 256), (1 << 20, 256)] {
            assert!(may_grow(cap * mib, cap * mib - SLAB_SIZE, budget * mib), "{budget} MiB");
            assert!(!may_grow(cap * mib, cap * mib, budget * mib), "{budget} MiB");
        }
        assert!(may_grow(0, 0, 8 << 30), "the first slab");
        assert!(may_grow(2 * mib, 32 * mib, 8 << 30), "36 MiB with 2 MiB live");
        assert!(!may_grow(2 * mib - 1, 32 * mib, 8 << 30));
        assert!(!may_grow(u64::MAX, u64::MAX, u64::MAX), "never wraps");
    }

    #[test]
    fn two_threads_cannot_both_take_the_last_slab_and_a_charge_goes_back_when_dropped() {
        static BYTES: AtomicU64 = AtomicU64::new(28 << 20);
        // 28 MiB counted, none live: one more slab reaches 32 MiB, the last.
        let reserve = || SlabCharge::reserve(&BYTES, |backing| may_grow(0, backing, 8 << 30));
        std::thread::scope(|scope| {
            let other = scope.spawn(reserve);
            let ours = reserve();
            // Both held until the count is read: the winner's charge is
            // given back only when it is dropped.
            let theirs = other.join().expect("joined");
            assert_ne!(theirs.is_some(), ours.is_some());
            assert_eq!(BYTES.load(Relaxed), 32 << 20);
            drop((theirs, ours));
        });
        assert_eq!(BYTES.load(Relaxed), 28 << 20);
        let kept = reserve().expect("room again");
        let mut p = SlabPool::<u32>::new();
        let _ = p.add(1, 0, 0, ALIGN, Some(kept));
        assert!(reserve().is_none(), "the slab holds its charge");
        assert!(p.retire(1));
        assert!(p.reclaim(1, 0, ALIGN).is_none(), "the spare stays, charged");
        assert!(reserve().is_none());
        drop(p);
        assert_eq!(BYTES.load(Relaxed), 28 << 20, "released with its slab");
    }

    #[test]
    fn the_pack_is_on_unless_switched_off() {
        assert!(pack_asked(None));
        assert!(pack_asked(Some("1")));
        assert!(pack_asked(Some("")));
        for off in ["0", " off ", "FALSE", "no"] {
            assert!(!pack_asked(Some(off)), "{off}");
        }
    }

    #[test]
    fn zeroing_a_slice_leaves_its_neighbours() {
        let mut bytes = vec![0xA5u8; 3 * ALIGN as usize];
        let one = ALIGN as usize;
        // SAFETY: the test's own bytes.
        unsafe { zero_slice(bytes[one..].as_mut_ptr(), one) };
        assert!(bytes[..one].iter().all(|&b| b == 0xA5));
        assert!(bytes[one..2 * one].iter().all(|&b| b == 0));
        assert!(bytes[2 * one..].iter().all(|&b| b == 0xA5));
    }

    #[test]
    fn the_switch_turns_slices_off_or_on_and_the_card_decides_unset() {
        assert_eq!(asked(None), None);
        assert_eq!(asked(Some("0")), Some(false));
        assert_eq!(asked(Some(" off ")), Some(false));
        assert_eq!(asked(Some("FALSE")), Some(false));
        assert_eq!(asked(Some("no")), Some(false));
        assert_eq!(asked(Some("1")), Some(true));
        assert_eq!(asked(Some("on")), Some(true));
        assert_eq!(asked(Some("2")), None);
        assert_eq!(asked(Some("")), None);
        const GIB: u64 = 1 << 30;
        assert!(wanted(None, 8 * GIB), "the player's card");
        assert!(wanted(None, 10 * GIB - 1));
        assert!(!wanted(None, 10 * GIB));
        assert!(!wanted(None, 0), "unknown: off");
        assert!(wanted(Some(true), 24 * GIB));
        assert!(!wanted(Some(false), 8 * GIB));
    }

    #[test]
    fn a_making_captures_the_slice_it_noted_and_none_outside_one() {
        // Leases of no slab: their drop finds none and does nothing.
        let lease = Arc::new(DirectLease { kind: PoolKind::Uploaded, slab: u64::MAX, at: 0, len: ALIGN, payload: 1 });
        let other = Arc::new(DirectLease { kind: PoolKind::Taken, slab: u64::MAX, at: 0, len: ALIGN, payload: 1 });
        // Outside a making nothing is kept.
        note_view_lease(&lease);
        assert_eq!(Arc::strong_count(&lease), 1);
        let (n, got) = capture_view_lease(|| {
            note_view_lease(&lease);
            note_view_lease(&lease);
            7
        });
        assert_eq!(n, 7);
        assert!(Arc::ptr_eq(&got.unwrap(), &lease));
        let ((), got) = capture_view_lease(|| {});
        assert!(got.is_none());
        // Two slices noted in one making: the first is kept.
        let ((), got) = capture_view_lease(|| {
            note_view_lease(&other);
            note_view_lease(&lease);
        });
        assert!(Arc::ptr_eq(&got.unwrap(), &other));
        // A making inside another: each its own, the outer one kept.
        let ((), outer) = capture_view_lease(|| {
            note_view_lease(&lease);
            let ((), inner) = capture_view_lease(|| note_view_lease(&other));
            assert!(Arc::ptr_eq(&inner.unwrap(), &other));
        });
        assert!(Arc::ptr_eq(&outer.unwrap(), &lease));
        assert_eq!(Arc::strong_count(&lease), 1);
        assert_eq!(Arc::strong_count(&other), 1);
    }

    /// Runs `test` on the host in a process of its own (this test alone,
    /// with slices on whatever the card's memory): the pools and the host
    /// are the process's.
    pub(crate) fn isolated_gpu_test(test: impl FnOnce(&crate::host::Host)) {
        isolated_gpu_test_with(&[], test);
    }

    /// [`isolated_gpu_test`], with `env` set too in the test's process.
    pub(crate) fn isolated_gpu_test_with(env: &[(&str, &str)], test: impl FnOnce(&crate::host::Host)) {
        const CHILD: &str = "LARP_TEST_DIRECTSLAB_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = std::thread::current().name().expect("a test thread's name").to_owned();
            let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
                .args(["--ignored", "--exact", "--nocapture", &name])
                .env(CHILD, "1")
                .env("LARP_FED_DIRECT", "1")
                .envs(env.iter().copied())
                .output()
                .expect("the test in a process of its own");
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed"), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
        } else {
            test(crate::host::host().expect("a D3D12 host"));
        }
    }

    /// The `len` bytes at `offset` of `buffer` as the card reads them: copied
    /// into a read back by a submission of their own, which runs ahead of
    /// it what waits to go up (the copies' sends).
    pub(crate) fn card_reads(host: &crate::host::Host, buffer: &ID3D12Resource, offset: u64, len: u64) -> Vec<u8> {
        let out = host.read_back_buffer(crate::hostmem::Pool::ReadBack, len).expect("a read back");
        let list = host.new_list().expect("a host list");
        // SAFETY: an open list; both ranges lie in live buffers.
        unsafe { list.list.CopyBufferRegion(&out, 0, buffer, offset, len) };
        list.close();
        host.execute(&[&list]);
        let mut data = std::ptr::null_mut();
        // SAFETY: the submission has run (`execute` waits); the mapping
        // holds `len` bytes.
        unsafe {
            out.Map(0, None, Some(&mut data)).expect("the read back mapped");
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), len as usize).to_vec();
            out.Unmap(0, None);
            bytes
        }
    }

    /// A submission run to its end: what waited for the ones before it
    /// (`crate::host::retire`) is let go.
    pub(crate) fn one_submission(host: &crate::host::Host) {
        let list = host.new_list().expect("a host list");
        list.close();
        host.execute(&[&list]);
    }

    /// On the card: slices of one slab side by side at their offsets, in a
    /// `GPU_UPLOAD` buffer the card reads where the CPU wrote and copies
    /// within; a slice let go while a descriptor holds its lease is not
    /// handed out again; once nothing holds it and the card is done, it is
    /// handed out again, zeroed.
    #[test]
    #[ignore = "requires a D3D12 adapter with GPU_UPLOAD heaps; runs itself in a process of its own"]
    fn slices_on_the_card_keep_their_neighbours_and_come_back_zeroed() {
        use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_GPU_UPLOAD};
        isolated_gpu_test(|host| {
            assert!(host.direct_slabs_possible(), "no GPU_UPLOAD heap or no ID3D12Device10 here");
            const LEN: u64 = 1536;
            let step = slice_len(LEN).unwrap();
            assert_eq!(step, 6144, "(1,536 + 4,096) on 1,536");
            let anchor = alloc(PoolKind::Taken, LEN, || false).expect("a first slice");
            let first = alloc(PoolKind::Taken, LEN, || false).expect("a second slice");
            assert_eq!((anchor.base_offset, first.base_offset), (0, step));
            assert_eq!(anchor.buffer, first.buffer, "one slab");
            let mut properties = D3D12_HEAP_PROPERTIES::default();
            // SAFETY: a live buffer.
            unsafe { first.buffer.GetHeapProperties(Some(&mut properties), None) }.expect("its heap");
            assert_eq!(properties.Type, D3D12_HEAP_TYPE_GPU_UPLOAD);
            // SAFETY: a live buffer.
            assert_eq!(first.gpu - unsafe { first.buffer.GetGPUVirtualAddress() }, first.base_offset);
            // New slices read zeros on the card.
            assert!(card_reads(host, &first.buffer, 0, 2 * step).iter().all(|&b| b == 0));
            // The CPU writes the second slice; the card reads it there and
            // copies it into the first slice of the same buffer.
            let mut data = std::ptr::null_mut();
            // SAFETY: the slab's mapping; the second slice is this test's.
            unsafe {
                first.buffer.Map(0, None, Some(&mut data)).expect("the slab mapped");
                std::ptr::write_bytes(data.cast::<u8>().add(first.base_offset as usize), 0xaf, LEN as usize);
                #[cfg(target_arch = "x86_64")]
                std::arch::x86_64::_mm_sfence();
                first.buffer.Unmap(0, None);
            }
            let read = card_reads(host, &first.buffer, 0, 2 * step);
            assert!(read[..step as usize].iter().all(|&b| b == 0), "the first slice is untouched");
            assert!(read[step as usize..][..LEN as usize].iter().all(|&b| b == 0xaf));
            assert!(read[(step + LEN) as usize..].iter().all(|&b| b == 0), "the slack is untouched");
            let list = host.new_list().expect("a host list");
            // SAFETY: an open list; two disjoint ranges of one live buffer.
            unsafe { list.list.CopyBufferRegion(&anchor.buffer, anchor.base_offset, &first.buffer, first.base_offset, LEN) };
            list.close();
            host.execute(&[&list]);
            assert!(card_reads(host, &anchor.buffer, 0, LEN).iter().all(|&b| b == 0xaf), "copied within the slab");
            // A descriptor made on the second slice holds its lease (as
            // `descriptor::host::KeptResource` does): the copy going does
            // not free it.
            let (_, held) = capture_view_lease(|| note_view_lease(&first.lease));
            let held = held.expect("the view's lease");
            let first_at = first.base_offset;
            drop(first);
            one_submission(host);
            let other = alloc(PoolKind::Taken, LEN, || false).expect("a third slice");
            assert_eq!(other.base_offset, 2 * step, "not the held slice");
            // The descriptor goes: once the card is done, the range is free
            // again, and handed out zeroed.
            drop(held);
            one_submission(host);
            let again = alloc(PoolKind::Taken, LEN, || false).expect("the slice again");
            assert_eq!(again.base_offset, first_at);
            assert!(card_reads(host, &again.buffer, first_at, step).iter().all(|&b| b == 0), "zeroed when used again");
            assert!(card_reads(host, &anchor.buffer, 0, LEN).iter().all(|&b| b == 0xaf), "its neighbour kept");
            // A readback object's copy takes none.
            assert!(alloc(PoolKind::Taken, LEN, || true).is_none());
            // All let go: the slab stays, its pool's spare.
            drop((anchor, other, again));
            one_submission(host);
            assert_eq!(pool(PoolKind::Taken).counts(), (1, 0));
            assert_eq!(count::LIVE[PoolKind::Taken as usize].load(Relaxed), 0);
            // SAFETY: the device made above.
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        });
    }
}
