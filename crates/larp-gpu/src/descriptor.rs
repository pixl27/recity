//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

pub(crate) mod host;
#[cfg(test)]
mod read_tests;
mod setnames;
pub(crate) mod stage;

/// Offline translation as on a host whose view heap ends in the null slot
/// `null_slot`: the translator gets the two clamps the game sets from its
/// heap (`host::probe_view_limit`), the heap's null slot and the end of the
/// title's slots.
pub fn translate_as_host(null_slot: u32) {
    larp_shader::emit::set_view_heap_limit(null_slot);
    larp_shader::emit::set_view_title_limit(host::title_end(null_slot.saturating_add(1)));
}

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

impl HeapDesc {
    /// A heap of views or samplers that shaders see: the only kind with a
    /// host heap, and the only kind in [`SHADER_HEAPS`].
    fn shader_visible(&self) -> bool {
        self.flags & SHADER_VISIBLE != 0 && matches!(self.kind, VIEWS_KIND | SAMPLERS)
    }
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`. A making that failed
    /// is tried again later, with the writes that waited kept
    /// ([`PendingWrites`]).
    host: std::sync::OnceLock<host::HostHeap>,
    pending: std::sync::Mutex<PendingWrites>,
}

/// The slots written before a heap's host heap is made, replayed from their
/// records when it is ([`Heap::host`]).
#[derive(Default)]
struct PendingWrites {
    slots: Vec<u32>,
    retry: Option<Box<HeapRetry>>,
}

/// After a host heap's making failed (the host short of memory): the slots
/// already waiting, so that one written again is not queued twice (the
/// replay reads each slot's record as it is then), and when to try again.
struct HeapRetry {
    seen: std::collections::HashSet<u32>,
    next: std::time::Instant,
}

impl PendingWrites {
    /// The making failed at `now`: one more try at once, then at most one a
    /// second, not a device call per draw.
    fn failed(&mut self, now: std::time::Instant) {
        if let Some(retry) = &mut self.retry {
            retry.next = now + std::time::Duration::from_secs(1);
        } else {
            let mut seen = std::collections::HashSet::new();
            self.slots.retain(|&i| seen.insert(i));
            self.retry = Some(Box::new(HeapRetry { seen, next: now }));
        }
    }

    /// Slots `range` were written before the host heap is made.
    fn queue(&mut self, range: std::ops::Range<u32>) {
        match &mut self.retry {
            Some(retry) => self.slots.extend(range.filter(|&i| retry.seen.insert(i))),
            None => self.slots.extend(range),
        }
    }
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        self.host_with(std::time::Instant::now, host::HostHeap::new)
    }

    /// [`Heap::host`] for a slot's release (`view_slot_freed`,
    /// `view_slot_returning`): the record is cleared before, so if a making
    /// is replaying the waiting slots now and read the old record, this
    /// waits for its publication and the release reaches the new host heap.
    /// Makes nothing itself.
    fn host_after_replay(&self) -> Option<&host::HostHeap> {
        if let Some(host) = self.host.get() {
            return Some(host);
        }
        let _pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.host.get()
    }

    /// [`Heap::host`] with the clock and the making given. A making that
    /// fails publishes nothing: the writes that waited stay for the next
    /// try, one at once and then at most one a second (vodka v0.9.0-rc.3
    /// 3bf6b1258; a failure was kept for the run, and every draw of the
    /// heap bound without it).
    fn host_with(
        &self,
        now: impl Fn() -> std::time::Instant,
        make: impl FnOnce(bool, u32) -> Option<host::HostHeap>,
    ) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return Some(h);
        }
        if !self.desc.shader_visible() {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // Another recorder may have published while this one waited.
        if let Some(h) = self.host.get() {
            return Some(h);
        }
        let step = u64::from(increment(self.desc.kind)?);
        if pending.retry.as_ref().is_some_and(|retry| now() < retry.next) {
            return None;
        }
        let Some(h) = make(self.samplers(), self.desc.count) else {
            pending.failed(now());
            return None;
        };
        for i in std::mem::take(&mut *pending).slots {
            h.mirror(i, self.start + u64::from(i) * step, false);
        }
        // A recorder takes the fast path as soon as the OnceLock is
        // initialized: published under the lock, after the replay.
        Some(self.host.get_or_init(|| h))
    }

    /// The handle of descriptor `index` of this heap.
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    #[inline]
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        // Every step is a power of two: a shift, not a 64-bit division
        // (vodka v0.8.0 f50e8b768).
        let shift = increment_shift(self.desc.kind)?;
        let at = handle.checked_sub(self.start)?;
        let index = at >> shift;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// The handle past this heap's last descriptor (its start for a kind
    /// with no step, where [`Heap::index`] finds none). A handle at or past
    /// the start lies in the heap exactly when it is below this: for
    /// integers, floor((handle - start) / step) < count is
    /// handle - start < step * count. A run of handles from one that lies in
    /// the heap is so tested with no division.
    pub(crate) fn end(&self) -> u64 {
        increment(self.desc.kind).map_or(self.start, |step| self.start + u64::from(step) * u64::from(self.desc.count))
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

#[cfg(test)]
pub(crate) fn test_view_heap() -> Box<Heap> {
    Box::new(Heap { object: Object::new(&FUNCTIONS),
        desc: HeapDesc { kind: VIEWS_KIND, count: 32, flags: SHADER_VISIBLE, nodes: 0 },
        start: 0, memory: None, host: Default::default(), pending: Default::default() })
}

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap. Changed when a heap is made or dropped, and held by
/// [`release_dynamic`] over its use of one.
static SHADER_HEAPS: ShaderHeaps = ShaderHeaps {
    ranges: std::sync::RwLock::new(Vec::new()),
    generation: std::sync::atomic::AtomicU64::new(0),
};

/// Start, end and heap of each shader-visible heap.
type HeapRanges = Vec<(u64, u64, usize)>;

/// The ranges, and how many times they changed. Every recording thread
/// asks at every descriptor the title writes, and a lock's count, even one
/// only read, is a line of memory they pass between them: each thread keeps
/// a copy of its own ([`HeapSnapshot`]) and takes the read lock only when
/// the count moved (vodka v0.9.0-rc.3 9ae1b8810, #2886). It replaces a
/// list published whole and never freed, one per heap made or dropped,
/// of any kind.
#[derive(Default)]
struct ShaderHeaps {
    ranges: std::sync::RwLock<HeapRanges>,
    generation: std::sync::atomic::AtomicU64,
}

/// One thread's copy of [`ShaderHeaps`] as of `generation`.
#[derive(Default)]
struct HeapSnapshot {
    ranges: HeapRanges,
    generation: u64,
}

impl ShaderHeaps {
    fn read(&self) -> std::sync::RwLockReadGuard<'_, HeapRanges> {
        self.ranges.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Changes the ranges by `f`; copies made before see the change at
    /// their next look.
    fn change(&self, f: impl FnOnce(&mut HeapRanges)) {
        use std::sync::atomic::Ordering;
        let mut ranges = self.ranges.write().unwrap_or_else(|e| e.into_inner());
        f(&mut ranges);
        let next = self.generation.load(Ordering::Relaxed).saturating_add(1);
        self.generation.store(next, Ordering::Release);
    }

    /// `snapshot`, brought up to date first if the ranges changed since it
    /// was taken. Its storage is reused.
    fn snapshot<'a>(&self, snapshot: &'a mut HeapSnapshot) -> &'a HeapRanges {
        let generation = self.generation.load(std::sync::atomic::Ordering::Acquire);
        // A count stuck at its end tells no change apart: copy every time.
        if snapshot.generation != generation || generation == u64::MAX {
            self.refresh(snapshot);
        }
        &snapshot.ranges
    }

    #[cfg(test)]
    fn find(&self, handle: u64, snapshot: &mut HeapSnapshot) -> Option<usize> {
        containing_heap(self.snapshot(snapshot), handle)
    }

    /// The ranges and their count, read under the same lock: a writer may
    /// have moved past the count [`ShaderHeaps::snapshot`] saw.
    #[cold]
    fn refresh(&self, snapshot: &mut HeapSnapshot) {
        let ranges = self.read();
        snapshot.ranges.clone_from(&ranges);
        snapshot.generation = self.generation.load(std::sync::atomic::Ordering::Relaxed);
    }
}

/// The first heap of `ranges` holding `handle`.
fn containing_heap(ranges: &[(u64, u64, usize)], handle: u64) -> Option<usize> {
    let &(_, _, at) = ranges
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))?;
    Some(at)
}

/// `f` on this thread's up-to-date copy of the ranges; on the shared list,
/// under its lock, once the thread's copy is gone (a destructor at thread
/// exit).
#[inline]
fn with_ranges<T>(f: impl Fn(&HeapRanges) -> T) -> T {
    thread_local! {
        static LOCAL: std::cell::RefCell<HeapSnapshot> = const {
            std::cell::RefCell::new(HeapSnapshot { ranges: Vec::new(), generation: 0 })
        };
    }
    LOCAL
        .try_with(|local| f(SHADER_HEAPS.snapshot(&mut local.borrow_mut())))
        .unwrap_or_else(|_| f(&SHADER_HEAPS.read()))
}

/// The shader-visible heap holding `handle`, and the descriptor's index.
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    let at = with_ranges(|ranges| containing_heap(ranges, handle))?;
    // SAFETY: a copy holds addresses only. As with the published lists
    // before, a heap is in the ranges until it is dropped, and the title
    // writes no descriptor into a heap it is releasing.
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
fn mirror(handle: u64, by: host::By) {
    with_host_or_pending(handle, |host, index| {
        host.mirror_by(index, handle, by);
    });
}

/// `f` on `handle`'s host heap and slot if the heap is shader-visible and
/// its host heap is made; with the host heap not made yet, the slot waits
/// in `pending` and is made from its record when the heap is (MiniXS
/// #469/#471, vodka 840466e2).
fn with_host_or_pending(handle: u64, f: impl FnOnce(&host::HostHeap, u32)) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    with_host_range(heap, index, 1, |host| f(host, index));
}

/// [`with_host_or_pending`] for slots `first..first + count` of `heap`:
/// `f` once on its host heap if it is made, else the slots wait in
/// `pending`, in order (vodka v0.8.0 ed4d78beb).
fn with_host_range(heap: &Heap, first: u32, count: u32, f: impl FnOnce(&host::HostHeap)) {
    // The host heap is there (it is published once, after the writes that
    // waited were replayed, [`Heap::host`]): nothing waits, and the lock
    // over the waiting writes is not taken.
    if let Some(host) = heap.host.get() {
        f(host);
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.queue(first..first + count),
        Some(host) => {
            drop(pending);
            f(host);
        }
    }
}

/// Where a run of `count` descriptors of `kind` at `dst..end` lies
/// (vodka v0.8.0 ed4d78beb): in no shader-visible heap, in one that holds
/// all of it from slot `first` on, or anything else (each slot looked up
/// alone, as before).
enum CopyRange<'a> {
    Cpu,
    Shader(&'a Heap, u32),
    Individual,
}

fn copy_range<'a>(dst: u64, end: u64, kind: u32, count: u32) -> CopyRange<'a> {
    with_ranges(|heaps| copy_range_in(heaps, dst, end, kind, count))
}

/// [`copy_range`] over the heaps `heaps` (start, end, heap).
fn copy_range_in<'a>(heaps: &[(u64, u64, usize)], dst: u64, end: u64, kind: u32, count: u32) -> CopyRange<'a> {
    // The first heap that meets the run must hold all of it: each slot's
    // own lookup ([`shader_slot`]) finds the first heap holding it, and no
    // heap before this one meets the run.
    let Some(&(start, limit, at)) = heaps.iter().find(|&&(a, b, _)| a < end && dst < b) else {
        return CopyRange::Cpu;
    };
    if start > dst || limit < end {
        return CopyRange::Individual;
    }
    // SAFETY: as in [`shader_slot`].
    let heap = unsafe { &*(at as *const Heap) };
    match heap.index(dst) {
        Some(first) if heap.desc.kind == kind && heap.handle(first) == Some(dst) && count <= heap.desc.count - first => {
            CopyRange::Shader(heap, first)
        }
        _ => CopyRange::Individual,
    }
}

/// Makes the host slot for the record at `handle` now, inside a
/// submission's drain (`crate::texevents`: after the copy of what it shows
/// is submitted, or once a slot held on what it showed may show it, or its
/// hold ended), or, on the thread that does it, as `crate::slotfree` gives
/// a freed slot back to the title's pool
/// (`crate::texevents::slot_returning`: its record names no view, and the
/// slot is made null).
pub(crate) fn mirror_now(handle: u64) {
    mirror(handle, host::By::Drain);
}

/// The title is about to give the view slot at `handle` back to its pool
/// of single views (`desc_view_pool_free`), which has not run yet: what the
/// slot showed of the texture registry is over (`crate::texevents`
/// `slot_freed`), told before the free because the pool gives the slot to
/// the next view made on any thread.
pub fn view_slot_freeing(handle: u64) {
    crate::texevents::slot_freed(handle);
}

/// The title gave the view slot at `handle` back to its pool of single
/// views (`desc_view_pool_free`), with no device call, and the first word
/// of the slot's record, where our tag is, was cleared for it
/// (`crate::slotfree`, which holds the slot back from the pool and lets the
/// title's function store the free list's link there later). The record
/// names no view from there on ([`view`]), and this is the only word of
/// it: what keeps, from pass to pass, what a slot
/// holding a buffer view reads (`crate::draw`'s pass over the buffer views
/// shaders pick by index) is told the slot changed.
pub fn view_slot_freed(handle: u64) {
    if let Some((heap, index)) = shader_slot(handle)
        && let Some(host) = heap.host_after_replay()
    {
        host.buffer_slot_freed(index);
    }
}

/// `crate::slotfree` is about to give the view slot at `handle` back to
/// the title's pool: a host slot that still holds a host resource is made
/// from its record, which names no view (null), and lets the resource go.
/// The lists that could pick the slot by an index have run by then, which
/// is all the slot held the resource for, and no view is written in it
/// until the pool has it again. A slot that showed a texture of
/// `crate::texevents`' registry was made so just before
/// (`crate::texevents::slot_returning`); this is for every other: without
/// it a slot that showed a texture object held it until the pool handed the
/// slot out again. The title releases every render-size target at a change
/// of its settings and makes the new ones while the old slots still wait
/// here, so in other slots, and the old targets' memory stayed.
pub(crate) fn view_slot_returning(handle: u64) {
    if let Some((heap, index)) = shader_slot(handle)
        && let Some(host) = heap.host_after_replay()
        && host.keeps(index)
    {
        mirror_now(handle);
    }
}

/// Makes the host slot for the record at `handle` again, whatever it was
/// made from (`crate::rt`: a structure view whose top level was built
/// since; a submission's drain: a slot that shows a loaded handle whose
/// levels it sent), as `by` makes it.
pub(crate) fn remake(handle: u64, by: host::By) {
    // A slot remade before its host heap is made is made with the heap,
    // not dropped ([`with_host_or_pending`]).
    with_host_or_pending(handle, |host, index| host.remake(index, handle, by));
}

/// The title address of the top level that the structure view at `handle`
/// names, if a shader-visible heap holds one there.
pub(crate) fn structure_view_at(handle: u64) -> Option<u64> {
    shader_slot(handle)?;
    view(handle).as_ref().and_then(structure_address)
}

/// The title address of the top level a structure view (a shader view of
/// dimension 11, `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`)
/// names: description words 4 and 5.
pub(crate) fn structure_address(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(d)) if d[1] == 11 => Some(u64::from(d[4]) | u64::from(d[5]) << 32),
        _ => None,
    }
}

/// Makes the host slot behind `handle` null if it shows `texture`, a
/// texture whose memory the title released, at the end of the slot's
/// linger (`crate::texevents::lingered`), and the linger is still over
/// (`host::HostHeap::unmake_shown`). True if it did.
pub(crate) fn unmake_shown(handle: u64, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
    let Some((heap, index)) = shader_slot(handle) else {
        return false;
    };
    match heap.host.get() {
        Some(host) => host.unmake_shown(index, handle, texture),
        None => false,
    }
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read();
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(host) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        // Only shader-visible heaps are in the ranges; dropping another
        // changes nothing there.
        if self.desc.shader_visible() {
            let at = std::ptr::from_ref::<Heap>(self) as usize;
            SHADER_HEAPS.change(|heaps| heaps.retain(|&(_, _, h)| h != at));
        }
        // Both caches are keyed by the HostHeap's address, which a later
        // Box<Heap> may reuse. Drop them before this heap's fields go.
        if let Some(host) = self.host.get() {
            crate::draw::forget_heap(host);
            crate::memory::forget_heap(host);
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// log2 of [`increment`].
#[inline]
fn increment_shift(kind: u32) -> Option<u32> {
    [5, 4, 7, 7].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
// SAFETY: plain words; `resource` is a title object's address, never
// followed through the record itself (a draw state keeps the records of
// the targets it set, and spare states are shared between threads).
unsafe impl Send for RtvRecord {}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory): such views get host slots only for
    /// draws. So does an unordered-access view of a texture the title
    /// placed, which gets no host view on any path (`host::make`).
    pub(crate) fn is_buffer(&self) -> bool {
        const BUFFER: u32 = 1;
        match self {
            // A shader view of a texture the title placed has its host
            // texture whenever its record is there: the registry's
            // (`crate::texevents`), or the texture of the object at its
            // memory (`host::placed_texture`), whose bytes come at that
            // object's statements or from the card. Its slot is made at
            // the write.
            View::Placed(unordered, resource, _) => *unordered || resource[0] == BUFFER,
            View::Constant(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second. So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// sizes of buffers, however often it moves them).
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// Table entries of views with no resource, oldest first
    /// ([`Views::entry`]). A placed view that no longer fits in a record
    /// becomes one of these, and nothing else ever frees it.
    ownerless: std::collections::VecDeque<(u32, u32)>,
    /// How many shapes of views of placed memory there are
    /// ([`SHAPE_PAGES`]; the number of each: [`SHAPE_INDEX`]).
    shapes: usize,
}

static VIEWS: std::sync::Mutex<Views> = std::sync::Mutex::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    ownerless: std::collections::VecDeque::new(),
    shapes: 0,
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape; [`MIP`],
/// a view of a mip handle (`crate::mips`): the handle's generation and
/// index ([`crate::mips::RECORD_BITS`], in the place of the address) and
/// the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
const MIP: u32 = 3;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// The shapes by number, in pages made as the numbers reach them. A shape
/// is written once, under [`VIEWS`]' lock, before any record names its
/// number, and stays: a record's shape is read with no lock ([`shape_at`]).
static SHAPE_PAGES: [std::sync::OnceLock<Box<[std::sync::OnceLock<Shape>]>>; SHAPES / SHAPE_PAGE] =
    [const { std::sync::OnceLock::new() }; SHAPES / SHAPE_PAGE];
const SHAPE_PAGE: usize = 1 << 10;

/// The shape numbered `n`.
fn shape_at(n: usize) -> Option<&'static Shape> {
    SHAPE_PAGES.get(n / SHAPE_PAGE)?.get()?.get(n % SHAPE_PAGE)?.get()
}

/// The shapes' numbers by their words' hash ([`shape_hash`]), read with no
/// lock: at the place a hash begins and the places after it, a shape's
/// number and one; 0 ends the search. A place is stored once, under
/// [`VIEWS`]' lock, after its shape is in its page. Twice as many places as
/// shapes, so a search ends. (The shapes are as many as the title has sizes
/// of buffers bound by address, hundreds of thousands in a session, and a
/// thread's own list holds few of them: what it does not hold is found
/// here, without the lock every recording thread would wait for.)
static SHAPE_INDEX: [std::sync::atomic::AtomicU32; SHAPES * 2] =
    [const { std::sync::atomic::AtomicU32::new(0) }; SHAPES * 2];

/// A shape's hash: its low bits place it in a thread's [`SHAPE_NUMBERS`],
/// its high bits in [`SHAPE_INDEX`].
fn shape_hash(shape: &Shape) -> u64 {
    let mut h = u64::from(shape.0);
    for &word in shape.1.iter().chain(&shape.2) {
        h = (h ^ u64::from(word)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
    }
    h
}

/// The number of `shape`, whose hash is `h`, from [`SHAPE_INDEX`]; the
/// place for its number if it has none.
fn shape_indexed(shape: &Shape, h: u64) -> Result<u32, usize> {
    const _: () = assert!((SHAPES * 2).is_power_of_two());
    let mut at = (h >> (64 - (SHAPES * 2).trailing_zeros())) as usize;
    loop {
        match SHAPE_INDEX[at].load(std::sync::atomic::Ordering::Acquire) {
            0 => return Err(at),
            n if shape_at(n as usize - 1) == Some(shape) => return Ok(n - 1),
            _ => at = (at + 1) % (SHAPES * 2),
        }
    }
}

/// Places of a thread's [`SHAPE_NUMBERS`].
const SHAPE_NUMBERS_KEPT: usize = 1 << 9;

/// Shapes numbered, by where the number was had: the thread's own list,
/// [`SHAPE_INDEX`], under [`VIEWS`]' lock (diagnostics builds).
#[cfg(feature = "diagnostics")]
static SHAPES_NUMBERED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn shapes_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [own, indexed, locked] = [0, 1, 2].map(|i| SHAPES_NUMBERED[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  placed views' shapes numbered per frame: {own:.0} from the thread's own list, {indexed:.0} from the index, \
         {locked:.1} under the views' lock"
    );
}

thread_local! {
    /// The numbers of the shapes the thread named last, each at the place
    /// its words hash to: a shape's number never changes, so the title's
    /// creates of placed views mostly find it here, with no lock.
    static SHAPE_NUMBERS: std::cell::RefCell<Vec<Option<(Shape, u32)>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The number of `shape` ([`Views::shape`]): from the thread's own list
/// where it is there, else from [`SHAPE_INDEX`], and under [`VIEWS`]' lock
/// only for a shape that has none yet.
fn shape_number(shape: Shape) -> Option<u32> {
    #[cfg(feature = "diagnostics")]
    let had = |by: usize| SHAPES_NUMBERED[by].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let h = shape_hash(&shape);
    let at = h as usize % SHAPE_NUMBERS_KEPT;
    let known = SHAPE_NUMBERS.with_borrow(|kept| match kept.get(at) {
        Some(Some((s, n))) if *s == shape => Some(*n),
        _ => None,
    });
    if known.is_some() {
        #[cfg(feature = "diagnostics")]
        had(0);
        return known;
    }
    let n = match shape_indexed(&shape, h) {
        Ok(n) => {
            #[cfg(feature = "diagnostics")]
            had(1);
            n
        }
        Err(_) => {
            #[cfg(feature = "diagnostics")]
            had(2);
            VIEWS.lock().unwrap_or_else(|e| e.into_inner()).shape(shape, h)?
        }
    };
    SHAPE_NUMBERS.with_borrow_mut(|kept| {
        if kept.is_empty() {
            kept.resize(SHAPE_NUMBERS_KEPT, None);
        }
        kept[at] = Some((shape, n));
    });
    Some(n)
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line of a diagnostics
/// build; the title's recording threads name tens of thousands a frame,
/// and a count all of them write is a line of memory they pass between
/// them).
#[cfg(feature = "diagnostics")]
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// Zeroes struct padding and unused union tail words in a placed view
/// description so uninitialized stack bytes from the title do not create
/// distinct [`Shape`] entries for identical views.
fn normalize_placed_desc(unordered: bool, desc: &[u32; 16]) -> [u32; 16] {
    let mut out = [0u32; 16];
    let used = if unordered {
        match desc[1] {
            1 => 9,  // Buffer (words 0..9; word 9 is tail padding)
            2 => 3,  // Texture1D
            3 => 5,  // Texture1DArray
            4 => 4,  // Texture2D
            5 => 6,  // Texture2DArray
            8 => 5,  // Texture3D
            _ => 10, // Unknown dimension: keep all 10 view words
        }
    } else {
        match desc[1] {
            1 => 9,  // Buffer (word 3 padding, words 4..9 fields, word 9 tail padding)
            2 => 7,  // Texture1D
            3 => 9,  // Texture1DArray
            4 => 8,  // Texture2D
            5 => 10, // Texture2DArray
            6 => 4,  // Texture2DMS
            7 => 6,  // Texture2DMSArray
            8 => 7,  // Texture3D
            9 => 7,  // TextureCube
            10 => 9, // TextureCubeArray
            11 => 6, // RaytracingAccelerationStructure
            _ => 10, // Unknown dimension: keep all 10 view words
        }
    };
    out[..used].copy_from_slice(&desc[..used]);
    if !unordered {
        // Alignment padding between Shader4ComponentMapping (offset 8) and the 8-byte-aligned union (offset 16).
        out[3] = 0;
    }
    out[10] = desc[10];
    out[11] = desc[11];
    // Words 12..16 are console-only trailing fields never read by the host layer.
    out
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let resource = crate::resource::placed_desc_key(resource);
    let desc = normalize_placed_desc(unordered, desc);
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

/// The view of placed memory [`placed_words`] named, or of a mip handle
/// [`mip_words`] named.
fn placed_of(i: u32, generation: u32) -> Option<View> {
    let payload = payload(i, generation);
    let bits = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    if setnames::is_name(generation, payload) {
        return setnames::view(bits);
    }
    let address = if generation >> KIND_SHIFT == MIP { crate::mips::from_record(bits) } else { bits };
    let &(unordered, resource, rest) = shape_at((payload >> PLACED_ADDRESS_BITS) as usize)?;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&rest[..10]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    desc[12..].copy_from_slice(&rest[10..]);
    Some(View::Placed(unordered, resource, desc))
}

/// The record words that name the view of the mip handle `handle` with
/// shape number `shape`: the handle's [`crate::mips::RECORD_BITS`] bits
/// where a placed view has its address.
fn mip_words(shape: u32, handle: u64) -> [u32; 2] {
    const _: () = assert!(crate::mips::RECORD_BITS == PLACED_ADDRESS_BITS);
    kind_words(MIP, u64::from(shape) << PLACED_ADDRESS_BITS | crate::mips::to_record(handle))
}

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are full (the
/// title makes far more of them than it has kinds of textures when their
/// padding is left as the stack held it: 4,194,304 after half an hour),
/// every placed view it writes becomes such an entry, some 15,000 a second.
/// Kept for the run they took 16.7 GB after 70 minutes and the frame time
/// doubled, which is the slowdown and the stuttering sound after long play.
/// A descriptor names the view it was written with for a frame or a few, so
/// the oldest of a million are long out of use. `LARP_OWNERLESS_VIEWS=<n>`
/// keeps `n` (0: all, as before).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LARP_OWNERLESS_VIEWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1 << 20)
    })
}

/// How full the views' table is, for [`fill_line`]: placed views' shapes
/// numbered, table entries of views without a resource kept, and placed
/// views since the last line that found the shapes full (each took
/// [`VIEWS`]' lock to become such an entry). Written under that lock, on
/// the paths that number a new shape or make a new entry only.
static FILL: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// Whether the shapes have been full, and the entries without a resource at
/// their cap, yet: each is told once.
static FILL_TOLD: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];

/// Tells once that `FILL_TOLD[which]` has happened.
fn tell_once(which: usize, text: impl FnOnce() -> String) {
    use std::sync::atomic::Ordering::Relaxed;
    if !FILL_TOLD[which].load(Relaxed) && !FILL_TOLD[which].swap(true, Relaxed) {
        tracing::warn!("{}", text());
    }
}

/// Whether a line kept to one every `every` ms is due at `now`: the first
/// caller at or past `next` moves it on.
fn due(next: &std::sync::atomic::AtomicU64, now: u64, every: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let at = next.load(Relaxed);
    now >= at && next.compare_exchange(at, now + every, Relaxed, Relaxed).is_ok()
}

/// The text of [`fill_line`].
fn fill_text(shapes: u64, ownerless: u64, cap: usize, full: u64) -> String {
    let cap = if cap == 0 { "no cap".to_owned() } else { format!("cap {cap}") };
    format!(
        "views' table: placed views' shapes {shapes} of {SHAPES} ({:.1}%); entries without a resource {ownerless} \
         ({cap}); placed views that found the shapes full since the last line: {full}",
        shapes as f64 * 100.0 / SHAPES as f64,
    )
}

/// One line every five minutes (all builds) on how full the views' table
/// is: a long session slows as the shapes of placed views fill and new
/// placed views then become entries under [`VIEWS`]' lock.
pub(crate) fn fill_line() {
    use std::sync::atomic::Ordering::Relaxed;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !due(&NEXT, crate::host::now_ms(), 300_000) {
        return;
    }
    let text = fill_text(FILL[0].load(Relaxed), FILL[1].load(Relaxed), ownerless_cap(), FILL[2].swap(0, Relaxed));
    tracing::info!("{text}");
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape, h: u64) -> Option<u32> {
        // (Another thread may have numbered it since the caller looked.)
        let place = match shape_indexed(&shape, h) {
            Ok(n) => return Some(n),
            Err(place) => place,
        };
        // (The last number names the ring's records, `setnames`.)
        let limit = if setnames::enabled() { setnames::FRAMED_SHAPE as usize } else { SHAPES };
        if self.shapes >= limit {
            FILL[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tell_once(0, || format!("views' table: placed views' shapes are full ({SHAPES}); new ones become entries"));
            return None;
        }
        let at = self.shapes;
        let page = SHAPE_PAGES[at / SHAPE_PAGE].get_or_init(|| (0..SHAPE_PAGE).map(|_| std::sync::OnceLock::new()).collect());
        let _ = page[at % SHAPE_PAGE].set(shape);
        self.shapes += 1;
        FILL[0].store(self.shapes as u64, std::sync::atomic::Ordering::Relaxed);
        SHAPE_INDEX[place].store(at as u32 + 1, std::sync::atomic::Ordering::Release);
        Some(at as u32)
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all).
    fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        let ownerless = view.resources() == [0, 0] && matches!(view, View::Constant(..) | View::Placed(..));
        let fresh = !self.index.contains_key(&view);
        let words = self.entry_made(view);
        if ownerless && fresh {
            self.ownerless.push_back((words[0], words[1]));
            while cap != 0 && self.ownerless.len() > cap {
                tell_once(1, || format!("views' table: entries without a resource reached their cap ({cap})"));
                let (i, generation) = self.ownerless.pop_front().expect("longer than cap");
                self.free_ownerless(i, generation);
            }
            FILL[1].store(self.ownerless.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    /// A slot still naming that generation reads as no view. The host
    /// descriptor stays until the title writes the slot again: these are
    /// the oldest of a million, and a placed view is rewritten within a
    /// frame, so telling the heap pass to remake them would null a slot
    /// the title has not replaced yet.
    fn free_ownerless(&mut self, i: u32, generation: u32) {
        let Some((view, current)) = self.list.get(i as usize).cloned() else {
            return;
        };
        if current != generation || self.index.get(&view) != Some(&i) {
            return;
        }
        self.index.remove(&view);
        self.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        self.free.push(i);
    }

    fn entry_made(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    match &view {
        View::Constant(address, size) => {
            if let Some(words) = constant_words(*address, *size) {
                #[cfg(feature = "diagnostics")]
                NAMED_WHOLE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return words;
            }
        }
        View::Placed(unordered, resource, desc) => {
            let (shape, address) = shape_of(*unordered, resource, desc);
            if crate::mips::is_handle(address)
                && let Some(shape) = shape_number(shape)
            {
                return mip_words(shape, address);
            }
            if address >> PLACED_ADDRESS_BITS == 0 {
                // A buffer view of per-frame memory whose shape has no number
                // and has not recurred: a ring name (`setnames`), holding the
                // view as a numbered shape would give it back.
                if resource[0] == 1 && !crate::mips::is_handle(address) && setnames::enabled() {
                    let len = (u64::from(resource[4]) | u64::from(resource[5]) << 32).max(1);
                    let hash = shape_hash(&shape);
                    if shape_indexed(&shape, hash).is_err()
                        && crate::regions::in_graphics_heap(address as usize, address.saturating_add(len) as usize)
                        && !setnames::recurring(hash)
                        && let Some(name) =
                            setnames::name(&View::Placed(*unordered, shape.1, normalize_placed_desc(*unordered, desc)))
                    {
                        return placed_words(setnames::FRAMED_SHAPE, name);
                    }
                }
                if let Some(shape) = shape_number(shape) {
                    #[cfg(feature = "diagnostics")]
                    NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return placed_words(shape, address);
                }
            }
        }
        _ => {}
    }
    VIEWS.lock().unwrap_or_else(|e| e.into_inner()).entry(view)
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes, and the pages of their index); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.next_multiple_of(SHAPE_PAGE) as u64 * shape
            // (The index: a page for each shape until all its pages are touched.)
            + (views.shapes as u64 * 4096).min(SHAPES as u64 * 8),
        constants,
        placed,
        views.shapes as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
/// A texture the title fills gets its copy for them when it has both a
/// statement of the title's and a slot here, whichever comes second: at the
/// view's write if the statement stands (`host::HostHeap::mirror_by`), at
/// the statement if slots wait (`crate::texevents` `feed`). With no
/// statement its slots stay null, which read the zeros its copy would hold.
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Textures the title fills and has stated written whose view a slot made
/// inside a submission's drain was found to hold, with no host copy
/// ([`stated_late`]): the next submission makes their copies.
static STATED_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// A slot made inside a submission's drain holds a view of `resource`, a
/// texture the title fills and has stated written, which has no host copy.
/// Made there, the copy's fill (`crate::texevents` `object_made`) would be
/// sent with the next submission, behind the lists this one sends: the slot
/// waits ([`wait_for`]) and the next submission makes the copy, then the
/// slot, then sends the fill ([`make_waiting`], `Host::object_send`).
/// So does a slot whose write found no statement and whose texture was
/// stated written before the slot was waiting: that statement found no slot
/// (`host::HostHeap::mirror_by`).
pub(crate) fn stated_late(resource: usize) {
    STATED_LATE.lock().unwrap_or_else(|e| e.into_inner()).push(resource);
}

/// Whether slots wait for the host copy of texture `resource` ([`WAITING`]).
pub(crate) fn waits(resource: usize) -> bool {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).get(&resource).is_some_and(|slots| !slots.is_empty())
}

/// Diagnostics, since the start: what the title's statements made.
/// Slots made at
/// the write of a shader view the title placed at an object's memory, and
/// those of them the host made no view for; host copies of textures the
/// title fills made at a view's write because the title had stated them
/// written, and such views found by a slot made inside a drain (left to
/// the next submission); host copies made at a statement because slots
/// waited for them.
#[cfg(feature = "diagnostics")]
pub(crate) static MAKINGS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE_NULL: usize = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_LEFT_BY_DRAIN: usize = 3;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_STATEMENT: usize = 4;

/// The report's line of [`MAKINGS`] (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn makings_line() {
    let [placed, null, write, drain, statement] = MAKINGS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    tracing::debug!(
        "texture views made at the title's statements since the start: {placed} slots made at the write of a view \
         placed at an object's memory ({null} of them null: the host made no view); host copies of textures the \
         title fills made because the title had stated them written: {write} at a view's write ({drain} more found \
         by a slot made inside a drain and left to the next submission), {statement} at the statement for slots \
         that waited"
    );
}

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
pub(crate) fn make_waiting() {
    // The copies a drain left to this submission ([`stated_late`]), first:
    // each making notes its texture made, for the slots below.
    let stated = std::mem::take(&mut *STATED_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in stated {
        crate::resource::host_copy_stated(resource as This);
    }
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(host) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if write_record(handle, view) {
        mirror(handle, host::By::Write);
    }
}

/// Writes `view`'s record at `handle` without making the host slot. False
/// for no slot.
fn write_record(handle: u64, view: View) -> bool {
    if handle == 0 {
        return false;
    }
    // A sampler's slot is 16 bytes; a view's 32, whose words past the
    // record carry nothing.
    let carried = (!matches!(view, View::Sampler(_) | View::ConsoleSampler(_))).then_some([0; 5]);
    let [i, generation] = words_for(view);
    write_words(handle, i, generation, carried);
    true
}

/// Writes the record words of view entry `i` of `generation` at `handle`
/// (not 0); in a view's slot (32 bytes) with the five words `carried`
/// after them ([`Record::carried`]).
fn write_words(handle: u64, i: u32, generation: u32, carried: Option<[u32; 5]>) {
    let _writing = writing(handle);
    match carried {
        Some([a, b, c, d, e]) => {
            // SAFETY: the handle is a view's descriptor slot, 32 bytes.
            unsafe { (handle as *mut [u32; 8]).write_unaligned([VIEW_TAG, i, generation, a, b, c, d, e]) };
        }
        // SAFETY: the handle is a descriptor slot, at least 16 bytes.
        None => unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) },
    }
}

/// A slot's record is read by threads other than the one that writes it:
/// the title writes records on its threads (view creation, descriptor
/// copies) while recording threads make host slots from them at binds and
/// the submitting thread at its drain ([`read_record`]). A record is
/// several words, and a read that met a write half done would take the
/// index of one record with the generation of another: a lookup that
/// misses, or names another view.
///
/// So every write of a record the layer makes is counted in a stripe of
/// record addresses ([`writing`]): the low bits of the stripe's word count
/// the writes under way, the bits above ([`STRIPE_DONE`]) the writes done.
/// A reader reads the stripe's word, the record, and the word again, and
/// keeps what it read only if no write was under way and none finished
/// meanwhile; else it reads again. The reader pays two loads and takes no
/// lock; writers in a stripe count with no lock either, and the stripes
/// are a line of memory each, so writers of slots apart do not share one
/// (slots in a row lie in stripes in a row, [`stripe`]).
///
/// The title's own stores into records are not counted: the pool's push
/// of a freed slot (`crate::slotfree`) stores one word, the free list's
/// link, over the tag, and the transient tables' fill
/// (`descriptor_table_fill`) copies each record as one 32-byte store. A
/// reader reads a record's first 16 bytes, which hold the tag, index and
/// generation, as one aligned 16-byte load ([`read_words`]), which the
/// processors with AVX the title needs carry out whole; against those
/// stores it reads the record before or after, never a mix.
#[repr(align(128))]
struct Stripe(std::sync::atomic::AtomicU64);
/// 64 stripes put slots 2 KiB apart on one stripe, so a reader of one view
/// retried (and after [`READ_SPINS`] slept) behind the write of an
/// unrelated view: a zoom rewrites thousands of views in a frame. 4096
/// stripes (512 KiB) with the slot's page mixed in keep equal offsets of
/// different heaps apart too (vodka v0.6.2).
const STRIPES: usize = 4096;
static STRIPE: [Stripe; STRIPES] = [const { Stripe(std::sync::atomic::AtomicU64::new(0)) }; STRIPES];
/// A stripe's word: the writes under way below this, the writes done in
/// units of it.
const STRIPE_DONE: u64 = 1 << 16;

/// The stripe of the record at `handle`: by its 32-byte slot (or with
/// coarse stripes its 256-byte group, [`stripe_shift`]), the slot's
/// 4096-slot page and the page's 4096-page group mixed in.
#[inline]
fn stripe(handle: u64) -> &'static std::sync::atomic::AtomicU64 {
    let slot = (handle >> (5 + stripe_shift())) as usize;
    &STRIPE[(slot ^ (slot >> 12) ^ (slot >> 24)) % STRIPES].0
}

/// With coarse stripes, eight 32-byte view slots (sixteen samplers) in a
/// row share one stripe, and a copy of a run of them counts one write per
/// group ([`copy_simple`]) instead of one per slot.
const COARSE_STRIPE_SHIFT: u32 = 3;

/// `LARP_DESCRIPTOR_COARSE_STRIPES`: on unless `0` or `off` (vodka
/// v0.9.0-rc.3 e0a93bd43, its default from c4a876352); off, a stripe per
/// 32-byte slot as before. One answer for the run (a `OnceLock`, asked
/// first at the first heap's making for its line at start): every writer
/// and reader takes the same stripes. Safe to share since no writer reads
/// or waits for a record while its guard is held ([`writing`]'s callers:
/// `write_words`, [`copy_simple`], `crate::slotfree::defer`).
#[inline]
fn stripe_shift() -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if crate::perf_flags::env_bool(&ON, "LARP_DESCRIPTOR_COARSE_STRIPES", "descriptor stripes by groups of 256 bytes") {
        COARSE_STRIPE_SHIFT
    } else {
        0
    }
}

/// The runs of a copy of `count` slots of `step` bytes to `dst` that lie
/// in one group of `group` bytes (a power of two: a stripe's span), as
/// (first slot, slots), in the copy's order: from the last slot back with
/// `back`, a run then being its first slot and the ones below it. A slot's
/// group is its first byte's, as for [`stripe`].
fn stripe_runs(dst: u64, count: u32, step: u64, back: bool, group: u64) -> impl Iterator<Item = (u32, u32)> {
    debug_assert!(group.is_power_of_two() && step != 0);
    let mut left = count;
    std::iter::from_fn(move || {
        if left == 0 {
            return None;
        }
        let first = if back { left - 1 } else { count - left };
        let handle = dst + u64::from(first) * step;
        let start = handle & !(group - 1);
        // The slots of the group from `first` on in the copy's direction.
        let n = if back { (handle - start) / step + 1 } else { (start + group - handle).div_ceil(step) };
        let n = left.min(n.min(u64::from(u32::MAX)) as u32);
        left -= n;
        Some((first, n))
    })
}

/// A write of the record at a handle under way ([`writing`]).
pub(crate) struct Writing(&'static std::sync::atomic::AtomicU64);

impl Drop for Writing {
    fn drop(&mut self) {
        // The record's words are stored before the write counts done.
        self.0.fetch_add(STRIPE_DONE - 1, std::sync::atomic::Ordering::Release);
    }
}

/// The layer is about to write the record at `handle` (its stores follow,
/// and end when the guard goes): readers of the stripe read again until it
/// is done ([`Stripe`]). Holds no lock; nothing is to be waited for while
/// a guard is held.
pub(crate) fn writing(handle: u64) -> Writing {
    use std::sync::atomic::{Ordering, fence};
    let stripe = stripe(handle);
    stripe.fetch_add(1, Ordering::Relaxed);
    // The count is seen before any of the record's words.
    fence(Ordering::Release);
    Writing(stripe)
}

/// Spin iterations in [`read_record`] before sleeping 1 ms.
///
/// 32 spins (~1 µs) caused command-list recording threads to hit 1 ms sleeps
/// on ordinary, unpreempted writes to other slots in the same stripe, producing
/// periodic 50–100 ms frame-time spikes on Windows (first measured in #923).
/// 2048 spins (~tens of µs) lets normal writers finish without sleeping while
/// still backing off to 1 ms when a writer is genuinely preempted.
const READ_SPINS: u32 = 2048;

/// Yields (`SwitchToThread`) among the [`READ_SPINS`] of a contended read,
/// in their second half: chances for a writer preempted on the reader's
/// processor to finish before the 1 ms sleep.
const READ_YIELDS: u32 = 4;

/// `LARP_DESC_READ_YIELD`: on unless `0` or `off` (vodka v0.9.0-rc.3
/// 7a8122238).
fn read_yield() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_DESC_READ_YIELD", "contended descriptor reads yield before sleeping")
}

/// Whether the spin after `done` spins of a contended read yields instead
/// ([`READ_YIELDS`]); the switch is asked only there.
#[inline]
fn yield_on_retry(done: u32) -> bool {
    const FROM: u32 = READ_SPINS / 2;
    const EVERY: u32 = (READ_SPINS - FROM) / READ_YIELDS;
    done >= FROM && (done - FROM).is_multiple_of(EVERY) && read_yield()
}

/// The first `N` words of the record at `handle` (3: tag, index,
/// generation; 8: a view's whole record), never parts of two writes
/// ([`Stripe`]).
pub(crate) fn read_record<const N: usize>(handle: u64) -> [u32; N] {
    #[cfg(test)]
    use read_tests::{read_words, sleep, spin_loop, yield_now};
    #[cfg(not(test))]
    use std::{hint::spin_loop, thread::sleep, thread::yield_now};
    use std::sync::atomic::{Ordering, fence};
    let stripe = stripe(handle);
    let mut spins_left = READ_SPINS;
    #[cfg(feature = "diagnostics")]
    let mut again = false;
    loop {
        let before = stripe.load(Ordering::Acquire);
        if before.is_multiple_of(STRIPE_DONE) {
            let words = read_words::<N>(handle);
            // The words are read before the stripe is read again.
            fence(Ordering::Acquire);
            if stripe.load(Ordering::Relaxed) == before {
                #[cfg(feature = "diagnostics")]
                if again {
                    RECORDS[READS_RETRIED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                return words;
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            again = true;
        }
        // A preempted lower-priority writer needs a runnable CPU to finish.
        // Yielding only to other runnable peers can keep all cores busy: so
        // the sleep at the end. The few yields before it are for a writer
        // preempted on this very processor ([`READ_YIELDS`]).
        if spins_left > 0 {
            let done = READ_SPINS - spins_left;
            spins_left -= 1;
            if yield_on_retry(done) {
                yield_now();
            } else {
                spin_loop();
            }
        } else {
            sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The first `N` words at `handle`: at a 16-byte boundary (a slot of the
/// title's heaps) by 16-byte loads, each one access.
fn read_words<const N: usize>(handle: u64) -> [u32; N] {
    #[cfg(target_arch = "x86_64")]
    if handle.is_multiple_of(16) {
        let mut words = [0; N];
        for (k, part) in words.chunks_mut(4).enumerate() {
            // SAFETY: inside the slot (16 bytes at least, 32 for a view's
            // whole record), aligned; volatile, so one load of the 16 bytes.
            let four: [u32; 4] = unsafe {
                std::mem::transmute(((handle + 16 * k as u64) as *const core::arch::x86_64::__m128i).read_volatile())
            };
            part.copy_from_slice(&four[..part.len()]);
        }
        return words;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    unsafe { (handle as *const [u32; N]).read_unaligned() }
}

/// Diagnostics, per frame: record reads that read again for a write of the
/// layer's under way in their stripe ([`read_record`]); records of texture
/// events written ([`event_record`]), and of them those that waited for a
/// making of their slot; ends of a linger refused at the null because the
/// slot was held, shown or made again since (`host::HostHeap::unmake_shown`);
/// slots made again whatever their record ([`remake`]), and of them those
/// kept on what they showed (`host::HostHeap::remake`).
#[cfg(feature = "diagnostics")]
pub(crate) static RECORDS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
#[cfg(feature = "diagnostics")]
pub(crate) const READS_RETRIED: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const EVENT_WRITES: usize = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const EVENT_WRITES_WAITED: usize = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const LINGER_REFUSED: usize = 3;
#[cfg(feature = "diagnostics")]
pub(crate) const REMADE: usize = 4;
#[cfg(feature = "diagnostics")]
pub(crate) const REMADE_KEPT: usize = 5;

/// The report's line of [`RECORDS`] (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn records_line(frames: f64) {
    let [retried, events, waited, refused, remade, kept] =
        RECORDS.each_ref().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "  view records per frame: {retried:.2} reads read again for a write under way; {events:.1} written by \
         texture events, {waited:.2} of them after a making of their slot; {refused:.2} ends of a linger refused at \
         the null (the slot held, shown or made again since); {remade:.1} slots made again whatever their record, \
         {kept:.2} of them kept on what they showed"
    );
}

/// Table entries whose view a release ended ([`forget`]): the last
/// [`ENDED_LOG`] of them as (count after it, entry), and in [`ENDED_COUNT`]
/// how many there were. For what keeps, from one frame to the next, what a
/// slot's view reads without a draw naming the slot (`crate::draw`'s pass
/// over the buffer views shaders pick by index): it hears of a release
/// here. A table's entry hears of it at once (`stage::forgot`).
static ENDED: std::sync::Mutex<std::collections::VecDeque<(u64, u32)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static ENDED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Entries [`ENDED`] keeps: after more releases than this between two asks,
/// the asker is told that it does not have them all, and the pass looks at
/// every buffer slot of the heap. A streaming burst (aiming, #3919:
/// 14,000-16,000 streamed buffers made a frame, 34,000-42,000 views) can
/// end more than the 16,384 the log kept when the title lets the buffers
/// it streamed before go. 262,144, the size the reporter's own build ran
/// with, holds such a frame several times over; at 16 bytes an entry the
/// log holds 4 MiB once full.
const ENDED_LOG: usize = 1 << 18;

/// How many table entries releases have ended so far. A record read after
/// this count names a view a later release ends only with a later count.
pub(crate) fn ended_count() -> u64 {
    ENDED_COUNT.load(std::sync::atomic::Ordering::SeqCst)
}

/// The table entries whose views releases ended with counts in
/// `(after, upto]`; `None` if the log no longer has them all.
pub(crate) fn ended_in(after: u64, upto: u64) -> Option<Vec<u32>> {
    if upto <= after {
        return Some(Vec::new());
    }
    ended_from(&ENDED.lock().unwrap_or_else(|e| e.into_inner()), after, upto)
}

/// [`ended_in`] of `log`.
fn ended_from(log: &std::collections::VecDeque<(u64, u32)>, after: u64, upto: u64) -> Option<Vec<u32>> {
    if log.front().is_none_or(|e| e.0 > after + 1) {
        return None;
    }
    Some(log.iter().rev().skip_while(|e| e.0 > upto).take_while(|e| e.0 > after).map(|e| e.1).collect())
}

/// Adds `ended` (count after it, entry) to `log`, which keeps the last
/// [`ENDED_LOG`].
fn log_ended(log: &mut std::collections::VecDeque<(u64, u32)>, ended: (u64, u32)) {
    if log.len() == ENDED_LOG {
        log.pop_front();
    }
    log.push_back(ended);
}

/// The table entry the record at `handle` names, if it names one: a view of
/// a resource object, which that resource's release ends ([`forget`]). A
/// view its record holds whole is of no resource object.
pub(crate) fn entry_at(handle: u64) -> Option<u32> {
    if handle == 0 {
        return None;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    (tag == VIEW_TAG && generation >> KIND_SHIFT == 0).then_some(i)
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    // Under the views' lock, after the generation is changed: a record read
    // after a count names no view this release ended at or before it.
    let mut ended = ENDED.lock().unwrap_or_else(|e| e.into_inner());
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
        // (The count is given under the log's lock: the log's are in order.)
        log_ended(&mut ended, (ENDED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1, i));
        // Under the lock: a staged view made of the entry after this asks
        // for its generation and finds the new one.
        stage::forgot(i, generation);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED | MIP => placed_of(i, generation),
        _ => None,
    }
}

/// Diagnostics: what the record at a handle names ([`named`]).
#[cfg(feature = "diagnostics")]
pub(crate) enum Named {
    /// The handle is no slot of a shader-visible view heap.
    Outside,
    /// No record of ours: the record's first word (0 from the title's free
    /// of the slot until its pool has it back, `crate::slotfree`).
    None(u32),
    /// A record of a view that has ended (its resource was released).
    Ended,
    View(View),
}

/// Diagnostics: what the record at `handle` names, for a reader of slot
/// numbers the title wrote into data (`crate::tableslots`).
#[cfg(feature = "diagnostics")]
pub(crate) fn named(handle: u64) -> Named {
    if !shader_slot(handle).is_some_and(|(heap, _)| !heap.samplers()) {
        return Named::Outside;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    if tag != VIEW_TAG {
        return Named::None(tag);
    }
    view_at(i, generation).map_or(Named::Ended, Named::View)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// The address in the record words `i` and `generation`, if they name a
/// view of placed memory whole ([`placed_words`]).
pub(crate) fn placed_address(i: u32, generation: u32) -> Option<u64> {
    if generation >> KIND_SHIFT != PLACED {
        return None;
    }
    let payload = payload(i, generation);
    let bits = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    if !setnames::is_name(generation, payload) {
        return Some(bits);
    }
    // A ring name: the address its view holds (none once its slot is taken again).
    match setnames::view(bits)? {
        View::Placed(_, _, desc) => Some(u64::from(desc[10]) | u64::from(desc[11]) << 32),
        _ => None,
    }
}

/// A view's record as [`write_words`] wrote it into its 32-byte slot: the
/// words `i` and `generation`, and the five after them. Those carry the
/// staging slot of the host view of a view of per-frame memory, made when
/// the title made the view, or the address and length of the bytes of the
/// fed heap such a view reads (no host view made), or the entry of a shader
/// view of a placed texture or a mip handle (`stage::carry`), for a bind to
/// name without a lookup; zero for any other view. The title's table fill copies a slot's
/// 32 bytes whole (`descriptor_table_fill`) and its device calls copy slots
/// whole ([`copy_simple`]); bytes 12 to 32 are the layer's alone.
#[derive(Clone, Copy)]
pub(crate) struct Record {
    pub(crate) i: u32,
    pub(crate) generation: u32,
    pub(crate) carried: [u32; 5],
}

/// The record at `handle` (a slot of a view heap), if it names a view that
/// is no constant buffer view (those name host memory of the draw's own):
/// what a staged view is found by (`stage`).
pub(crate) fn staged_record(handle: u64) -> Option<Record> {
    // (The handle is a view's descriptor slot the title passes back, 32
    // bytes.)
    let [tag, i, generation, a, b, c, d, e] = read_record::<8>(handle);
    (tag == VIEW_TAG && generation >> KIND_SHIFT != CONSTANT).then_some(Record { i, generation, carried: [a, b, c, d, e] })
}

/// A view slot's record decoded from its 32 bytes read once
/// ([`record_words`]): a record [`staged_record`] would give, or a constant
/// buffer view named whole ([`constant_words`]). A table build reads each
/// entry's record once and decodes it here, rather than reading the slot
/// again for each question (`crate::draw`'s `stand` and `list_entry`).
#[derive(Clone, Copy)]
pub(crate) enum DecodedRecord {
    Staged(Record),
    Constant(u64, u32),
}

/// The 32 bytes of the view slot at `handle`, never parts of two writes
/// ([`read_record`]), as the four words a table's list keeps by entry.
pub(crate) fn record_words(handle: u64) -> [u64; 4] {
    let words = read_record::<8>(handle);
    std::array::from_fn(|k| u64::from(words[2 * k]) | u64::from(words[2 * k + 1]) << 32)
}

/// The record `words` ([`record_words`]) hold, decoded with no read of the
/// slot: none for no record of ours (the tag is not [`VIEW_TAG`]).
pub(crate) fn record_from_words(words: [u64; 4]) -> Option<DecodedRecord> {
    let [tag, i, generation, a, b, c, d, e]: [u32; 8] = std::array::from_fn(|k| (words[k / 2] >> (32 * (k % 2))) as u32);
    if tag != VIEW_TAG {
        return None;
    }
    if generation >> KIND_SHIFT == CONSTANT {
        let View::Constant(address, size) = constant_of(i, generation) else {
            unreachable!("constant_of makes constant views")
        };
        return Some(DecodedRecord::Constant(address, size));
    }
    Some(DecodedRecord::Staged(Record { i, generation, carried: [a, b, c, d, e] }))
}

/// The view a record that is no constant view names (as [`view`] gives it
/// for the slot that holds the record), with no read of the slot.
pub(crate) fn view_of_record(r: &Record) -> Option<View> {
    view_at(r.i, r.generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let resource = crate::resource::placed_desc_key(&resource);
        let desc = normalize_placed_desc(false, &desc);
        // A mip handle where the address was: the view of the handle's
        // texture (`crate::mips`; the title's view writers call it directly).
        if crate::mips::is_handle(u64::from(desc[10]) | u64::from(desc[11]) << 32) {
            crate::mips::view_of(&resource, &desc, handle, true);
            return;
        }
        let view = View::Placed(false, resource, desc);
        // A texture of `crate::texevents`: its levels go up now, and the
        // slot is made after their copy, at the next submission.
        if crate::texevents::takes(&view) {
            crate::texevents::placed(&view);
            if handle != 0 {
                event_record(handle, view);
            }
            return;
        }
        // (A count of diagnostics builds: its lookup takes the resource
        // address locks, which release builds skip.)
        #[cfg(feature = "diagnostics")]
        crate::texevents::left(&view);
        placed_record(handle, view);
    }
}

/// The record of `view`, a view of a mip handle (`crate::mips`), written at
/// the title slot `handle`, as a texture event's ([`event_record`]).
pub(crate) fn write_mip_view(handle: u64, view: View) {
    event_record(handle, view);
}

/// The record of a texture event's `view` (a placed texture of
/// `crate::texevents`, [`create_placed_srv`], or a view of a mip handle,
/// [`write_mip_view`]) written at the title slot `handle`, its slot made at
/// the next drain after the texture's copies.
///
/// The record is the slot's own (`crate::texevents::slot_writing`): a
/// making judges a record of the registry by whether it is the slot's own
/// or copied into it (`crate::texevents::hold`), and so the record it reads
/// and the slot's own record it compares with must be of one time. Every
/// making holds its host heap's lock over the slot's records
/// (`host::HostHeap::mirror_by`) from its read of the record to the end of
/// its judgement; the record and its note as the slot's own are written
/// under that lock ([`apart_from_makings`]), so a making reads both before
/// the write or both after it.
fn event_record(handle: u64, view: View) {
    let host = view.clone();
    let [i, generation] = words_for(view);
    let carried = stage::carry(&host, i, generation);
    #[cfg(feature = "diagnostics")]
    RECORDS[EVENT_WRITES].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    apart_from_makings(handle, || {
        crate::texevents::slot_writing(handle, u64::from(generation) << 32 | u64::from(i));
        write_words(handle, i, generation, Some(carried));
    });
    crate::texevents::slot_written(handle);
}

/// Runs `f`, a write at `handle`, while no making of the slot's host slot
/// runs: under its host heap's lock over the slots' records
/// (`host::HostHeap::apart`), or, before the host heap is made, under the
/// lock its making replays the slots written by then under ([`Heap::host`]).
/// `f` may take the texture registry's lock (after those, as every making
/// does) and no lock of this module's.
fn apart_from_makings<R>(handle: u64, f: impl FnOnce() -> R) -> R {
    let Some((heap, index)) = shader_slot(handle) else {
        return f();
    };
    if let Some(host) = heap.host.get() {
        return host.apart(index, f);
    }
    let pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        Some(host) => {
            drop(pending);
            host.apart(index, f)
        }
        None => f(),
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let resource = crate::resource::placed_desc_key(&resource);
        let desc = normalize_placed_desc(true, &desc);
        placed_record(handle, View::Placed(true, resource, desc));
    }
}

/// [`record`] of a view of placed memory: a view of per-frame memory has
/// its host view made now, by the calling thread, and its record carries
/// the slot, or it reads bytes of the fed heap and its record carries their
/// place ([`Record::carried`], `stage::carry`).
fn placed_record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let host = view.clone();
    let [i, generation] = words_for(view);
    let carried = stage::carry(&host, i, generation);
    write_words(handle, i, generation, Some(carried));
    // With the padding normalized ([`normalize_placed_desc`]) a view of a
    // texture placed where one of the same shape was gets the record that
    // view had, so the slot would be taken for unchanged and keep the old
    // texture's copy, which the old texture's release then makes null (black
    // squares until something makes the slot again, seen at load-in). The
    // title's create always makes the slot, as every create did when the
    // padding made each record new.
    if let Some((heap, index)) = shader_slot(handle)
        && let Some(host) = heap.host.get()
    {
        host.remake(index, handle, host::By::Write);
        return;
    }
    mirror(handle, host::By::Write);
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let _zone = larp_tracy::zone_fine!("views: the title copies views");
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // Slot by slot, each write counted in its stripe ([`writing`]); from
        // the last slot back where the destination overlaps the source past
        // its start, as a copy of the whole range would.
        let back = dst > src && dst < src + len;
        let copy_slot = |i: u32| {
            let at = u64::from(i) * step;
            // SAFETY: both ranges are descriptor slots the title owns.
            unsafe { std::ptr::copy((src + at) as *const u8, (dst + at) as *mut u8, step as usize) };
        };
        if stripe_shift() != 0 && matches!(kind, VIEWS_KIND | SAMPLERS) && count > 1 && step != 0 {
            // With coarse stripes, one write counted per group of slots
            // that share a stripe, in the same order (the guard ends
            // before the next group's; nothing in it reads a record).
            for (first, n) in stripe_runs(dst, count, step, back, 32 << stripe_shift()) {
                let _writing = writing(dst + u64::from(first) * step);
                for k in 0..n {
                    copy_slot(if back { first - k } else { first + k });
                }
            }
        } else {
            for k in 0..count {
                let i = if back { count - 1 - k } else { k };
                let _writing = writing(dst + u64::from(i) * step);
                copy_slot(i);
            }
        }
        // One heap lookup for the run where one heap holds all of it, not
        // one per slot (vodka v0.8.0 ed4d78beb).
        let range = if count != 0 && matches!(kind, VIEWS_KIND | SAMPLERS) {
            copy_range(dst, dst + len, kind, count)
        } else {
            CopyRange::Individual
        };
        match range {
            CopyRange::Cpu => {}
            CopyRange::Individual => {
                for i in 0..u64::from(count) {
                    mirror(dst + i * step, host::By::Write);
                }
            }
            CopyRange::Shader(heap, first) => with_host_range(heap, first, count, |host| {
                for i in 0..count {
                    let _ = host.mirror_by(first + i, dst + u64::from(i) * step, host::By::Write);
                }
            }),
        }
        // The only writes into the title's persistent tables.
        if kind == VIEWS_KIND {
            crate::tablefill::written(dst, len);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let _zone = larp_tracy::zone_fine!("views: the title copies views");
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap: created");
    // (Read at the first heap for their lines at start; the yield asked
    // again only by contended reads, the stripes' span at every record's
    // read and write.)
    read_yield();
    stripe_shift();
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.shader_visible();
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        host: std::sync::OnceLock::new(),
        pending: Default::default(),
    });
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        SHADER_HEAPS.change(|heaps| heaps.push((start, start + size, at)));
    }
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod shader_heap_tests {
    use super::{HeapDesc, HeapSnapshot, SAMPLERS, SHADER_HEAPS, SHADER_VISIBLE, ShaderHeaps, VIEWS_KIND, shader_slot, test_view_heap};

    /// Views (0) and samplers (1) seen by shaders are registered; render
    /// target (2) and depth (3) heaps, or any heap without the flag, are
    /// not, whatever other flag bit is set.
    #[test]
    fn only_shader_visible_views_and_samplers_are_registered() {
        assert_eq!((VIEWS_KIND, SAMPLERS, SHADER_VISIBLE), (0, 1, 1));
        let mut registered = Vec::new();
        for kind in 0..4 {
            for flags in [0, 2, 1, 3] {
                if (HeapDesc { kind, count: 1, flags, nodes: 0 }).shader_visible() {
                    registered.push((kind, flags));
                }
            }
        }
        assert_eq!(registered, [(0, 1), (0, 3), (1, 1), (1, 3)]);
    }

    /// A copy follows every change, keeps the first heap holding a handle
    /// and the half-open bounds, and keeps its storage.
    #[test]
    fn a_copy_follows_changes_in_its_own_storage() {
        let heaps = ShaderHeaps::default();
        let mut copy = HeapSnapshot::default();
        assert_eq!(heaps.find(32, &mut copy), None);
        heaps.change(|r| r.extend([(32, 96, 1), (64, 128, 2)]));
        assert_eq!(heaps.find(31, &mut copy), None);
        assert_eq!(heaps.find(32, &mut copy), Some(1));
        assert_eq!(heaps.find(70, &mut copy), Some(1));
        assert_eq!(heaps.find(96, &mut copy), Some(2));
        assert_eq!(heaps.find(128, &mut copy), None);
        let storage = copy.ranges.as_ptr();
        std::thread::scope(|s| {
            s.spawn(|| heaps.change(|r| r.retain(|&(_, _, at)| at != 1)));
        });
        assert_eq!(heaps.find(32, &mut copy), None);
        assert_eq!(heaps.find(70, &mut copy), Some(2));
        heaps.change(|r| r.clear());
        assert_eq!(heaps.find(70, &mut copy), None);
        heaps.change(|r| r.push((32, 96, 3)));
        assert_eq!(heaps.find(70, &mut copy), Some(3));
        assert_eq!(copy.ranges.as_ptr(), storage);
    }

    /// With the count at its end, every look copies again, so a heap
    /// changed at the same address range is never answered from an old copy.
    #[test]
    fn a_count_at_its_end_never_answers_from_an_old_copy() {
        let mut heaps = ShaderHeaps::default();
        *heaps.generation.get_mut() = u64::MAX - 1;
        let mut copy = HeapSnapshot::default();
        heaps.change(|r| r.push((0, 32, 1)));
        assert_eq!(heaps.find(0, &mut copy), Some(1));
        heaps.change(|r| r[0].2 = 2);
        assert_eq!(*heaps.generation.get_mut(), u64::MAX);
        assert_eq!(heaps.find(0, &mut copy), Some(2));
        heaps.change(|r| r.clear());
        assert_eq!(heaps.find(0, &mut copy), None);
    }

    /// A look from a destructor run at thread exit, after the thread's own
    /// copy may be gone, still finds the heap.
    #[test]
    fn a_look_at_thread_exit_finds_the_heap() {
        struct Late(Box<super::Heap>, std::sync::mpsc::Sender<bool>);
        impl Drop for Late {
            fn drop(&mut self) {
                let found = shader_slot(self.0.start).is_some_and(|(h, i)| std::ptr::eq(h, &*self.0) && i == 0);
                // The heap leaves the ranges as it drops, after this.
                let _ = self.1.send(found);
            }
        }
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            thread_local! {
                static LATE: std::cell::OnceCell<Late> = const { std::cell::OnceCell::new() };
            }
            // Made before the thread's copy, so dropped after it.
            LATE.with(|late| {
                let mut heap = test_view_heap();
                heap.start = std::ptr::from_ref::<super::Heap>(&heap) as u64;
                heap.desc.count = 1;
                let late = late.get_or_init(|| Late(heap, tx));
                let at = std::ptr::from_ref::<super::Heap>(&late.0) as usize;
                SHADER_HEAPS.change(|r| r.push((late.0.start, late.0.end(), at)));
                assert!(shader_slot(late.0.start).is_some());
            });
        })
        .join()
        .unwrap();
        assert_eq!(rx.recv_timeout(std::time::Duration::from_secs(5)), Ok(true));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ENDED_LOG, SAMPLERS, SHAPES, VIEWS_KIND, copy_simple, due, ended_from, fill_text, increment, increment_shift, log_ended,
        normalize_placed_desc, shape_of, stripe, stripe_runs, stripe_shift,
    };

    /// A run is one heap's from its first slot only when the first heap
    /// that meets it holds all of it, of the run's kind, from a slot's
    /// start; a run in no heap needs no mirror; anything else goes slot by
    /// slot as before.
    #[test]
    fn a_copy_run_takes_one_heap_only_when_it_holds_all_of_it() {
        use super::{CopyRange, SAMPLERS, VIEWS_KIND, copy_range_in, test_view_heap};
        // 32 views of 32 bytes: 0x1000..0x1400, and 0x1200..0x1600.
        let mut a = test_view_heap();
        a.start = 0x1000;
        let mut b = test_view_heap();
        b.start = 0x1200;
        let (pa, pb) = (std::ptr::from_ref(&*a) as usize, std::ptr::from_ref(&*b) as usize);
        let heaps = [(0x1000, 0x1400, pa), (0x1200, 0x1600, pb)];
        let shader = |r: CopyRange| match r {
            CopyRange::Shader(h, first) => Some((std::ptr::from_ref(h) as usize, first)),
            _ => None,
        };
        // Slots 2..6 of the first heap.
        assert_eq!(shader(copy_range_in(&heaps, 0x1040, 0x10C0, VIEWS_KIND, 4)), Some((pa, 2)));
        // 0x1240.. lies in both: the first in the list holds it, at slot 18.
        assert_eq!(shader(copy_range_in(&heaps, 0x1240, 0x1280, VIEWS_KIND, 2)), Some((pa, 18)));
        // Another kind, not at a slot's start, past the heap's end, from
        // before its start: slot by slot.
        for (dst, end, kind) in [(0x1040, 0x1060, SAMPLERS), (0x1050, 0x1070, VIEWS_KIND), (0x13E0, 0x1420, VIEWS_KIND), (0xFE0, 0x1020, VIEWS_KIND)] {
            assert!(matches!(copy_range_in(&heaps, dst, end, kind, 1), CopyRange::Individual), "{dst:#x}..{end:#x}");
        }
        // In no heap.
        assert!(matches!(copy_range_in(&heaps, 0x3000, 0x3040, VIEWS_KIND, 2), CopyRange::Cpu));
        // The second heap alone past the first's end: slot 16 of it.
        assert_eq!(shader(copy_range_in(&heaps, 0x1400, 0x1440, VIEWS_KIND, 2)), Some((pb, 16)));
    }

    /// With the host heap not made, a run's slots wait in order and the
    /// host side is not called.
    #[test]
    fn a_run_before_its_host_heap_waits_slot_by_slot() {
        use super::{test_view_heap, with_host_range};
        let heap = test_view_heap();
        with_host_range(&heap, 2, 4, |_| panic!("no host heap yet"));
        with_host_range(&heap, 9, 1, |_| panic!("no host heap yet"));
        assert_eq!(heap.pending.lock().unwrap().slots, vec![2, 3, 4, 5, 9]);
    }

    /// vodka v0.9.0-rc.3 3bf6b1258: a failed making publishes nothing and
    /// keeps the writes that waited; each later ask tries again.
    #[test]
    fn a_failed_host_heap_making_keeps_the_waiting_writes_for_a_retry() {
        use super::{test_view_heap, with_host_range};
        let heap = test_view_heap();
        let mut attempts = 0;
        for i in [3, 5] {
            with_host_range(&heap, i, 1, |_| panic!("no host heap"));
            assert!(
                heap.host_with(std::time::Instant::now, |_, _| {
                    attempts += 1;
                    None
                })
                .is_none()
            );
            assert!(heap.host_after_replay().is_none());
        }
        assert_eq!(attempts, 2, "a try at once after the first failure");
        assert_eq!(heap.pending.lock().unwrap().slots, [3, 5]);
    }

    /// After the first retry, at most one try a second; a slot written again
    /// while it fails waits once.
    #[test]
    fn a_host_heap_that_keeps_failing_is_tried_once_a_second_and_its_slots_wait_once() {
        use super::{test_view_heap, with_host_range};
        use std::time::{Duration, Instant};
        let heap = test_view_heap();
        let start = Instant::now();
        let mut attempts = 0;
        for _ in 0..1024 {
            with_host_range(&heap, 5, 2, |_| unreachable!());
            with_host_range(&heap, 3, 1, |_| unreachable!());
            let made = heap.host_with(
                || start,
                |_, _| {
                    attempts += 1;
                    None
                },
            );
            assert!(made.is_none());
        }
        assert_eq!(attempts, 2);
        assert_eq!(heap.pending.lock().unwrap().slots, [5, 6, 3]);
        let later = heap.host_with(
            || start + Duration::from_secs(1),
            |_, _| {
                attempts += 1;
                None
            },
        );
        assert!(later.is_none());
        assert_eq!(attempts, 3);
    }

    /// The shift of each heap type is its step's log2, so a handle's index
    /// by shift is its index by division, for every type and an unknown one.
    #[test]
    fn index_shift_is_the_step_division() {
        for kind in 0..6u32 {
            assert_eq!(increment_shift(kind).map(|s| 1u32 << s), increment(kind), "kind {kind}");
            if let Some(step) = increment(kind) {
                for at in [0u64, 1, 15, 16, 31, 32, 127, 128, 0x7fff_ffff, 0x1_0000_0003] {
                    assert_eq!(at >> increment_shift(kind).unwrap(), at / u64::from(step), "kind {kind} at {at}");
                }
            }
        }
    }

    /// Slots 2 KiB (and a heap's page) apart no longer share a stripe;
    /// the two halves of one 32-byte slot still do (vodka v0.6.2). With
    /// coarse stripes (`LARP_DESCRIPTOR_COARSE_STRIPES`, vodka v0.9.0-rc.3
    /// e0a93bd43) the eight slots of a 256-byte group share one, the next
    /// group does not.
    #[test]
    fn heap_offsets_and_old_two_kib_aliases_use_independent_stripes() {
        let base = 0x1234_0000;
        let coarse = !std::env::var("LARP_DESCRIPTOR_COARSE_STRIPES")
            .is_ok_and(|v| v.trim() == "0" || v.trim().eq_ignore_ascii_case("off"));
        assert_eq!(stripe_shift(), if coarse { 3 } else { 0 });
        for slot in 1..8 {
            assert_eq!(std::ptr::eq(stripe(base), stripe(base + slot * 32)), coarse, "slot {slot}");
        }
        for step in [256, 2048, 4096, 131_072, 1_048_576] {
            assert!(!std::ptr::eq(stripe(base), stripe(base + step)), "step {step}");
        }
        assert!(std::ptr::eq(stripe(base), stripe(base + 16)));
    }

    /// vodka v0.9.0-rc.3 e0a93bd43 and 28f8fffc8: a copy's runs of slots
    /// in one stripe group cover each slot once, in the copy's order, and
    /// each lies in one group, whatever the destination's alignment, the
    /// slot size (views 32 bytes, samplers 16) and the direction.
    #[test]
    fn a_copys_stripe_runs_cover_each_slot_once_in_order_one_group_each() {
        const GROUP: u64 = 256;
        for step in [16u64, 32] {
            for back in [false, true] {
                for offset in [0u64, 7, 16, 100, 249, 255] {
                    let dst = 0x5000_0000 + offset;
                    for count in 0..=40u32 {
                        let mut order = Vec::new();
                        let mut runs = 0;
                        for (first, n) in stripe_runs(dst, count, step, back, GROUP) {
                            assert!(n > 0);
                            runs += 1;
                            let slots: Vec<u32> = (0..n).map(|k| if back { first - k } else { first + k }).collect();
                            let groups: Vec<u64> = slots.iter().map(|&i| (dst + u64::from(i) * step) / GROUP).collect();
                            assert!(groups.iter().all(|&g| g == groups[0]), "{step} {back} {offset} {count}: {slots:?}");
                            order.extend(slots);
                        }
                        let expected: Vec<u32> = if back { (0..count).rev().collect() } else { (0..count).collect() };
                        assert_eq!(order, expected, "{step} {back} {offset} {count}");
                        // As few runs as groups met: a run ends only at a
                        // group's edge.
                        let mut met: Vec<u64> = (0..count).map(|i| (dst + u64::from(i) * step) / GROUP).collect();
                        met.dedup();
                        assert_eq!(runs, met.len(), "{step} {back} {offset} {count}");
                    }
                }
            }
        }
    }

    /// The copy itself with runs (the default) moves the bytes as a
    /// `memmove` would, for views and samplers, overlapping either way
    /// and off the groups' edges.
    #[test]
    fn a_grouped_descriptor_copy_moves_the_bytes_as_memmove_does() {
        #[repr(align(256))]
        struct Slots([u8; 64 * 32]);
        for (kind, step) in [(VIEWS_KIND, 32usize), (SAMPLERS, 16)] {
            for (from, to) in [(13usize, 14usize), (14, 13), (15, 15), (3, 30)] {
                let mut data = Slots(std::array::from_fn(|i| (i ^ (i >> 8)) as u8));
                let base = data.0.as_mut_ptr() as u64;
                let (src, dst, count) = (from * step + 7, to * step + 7, 21);
                let mut expected = data.0;
                expected.copy_within(src..src + count * step, dst);
                copy_simple(std::ptr::null(), count as u32, base + dst as u64, base + src as u64, kind);
                assert!(data.0 == expected, "kind {kind} from {from} to {to}");
            }
        }
    }

    /// A frame of a streaming burst ends more entries than the old log's
    /// 16,384: the next pass still hears of every one, and the oldest go
    /// once the log is full (#3919).
    #[test]
    fn ended_log_keeps_a_burst_and_says_when_it_lost_some() {
        let mut log = std::collections::VecDeque::new();
        let burst = 3 * (1u64 << 14);
        for count in 1..=burst {
            log_ended(&mut log, (count, count as u32));
        }
        let all = ended_from(&log, 0, burst).expect("the whole burst is kept");
        assert_eq!(all.len() as u64, burst);
        assert_eq!((all[0], all[all.len() - 1]), (burst as u32, 1));
        assert_eq!(ended_from(&log, burst - 2, burst - 1), Some(vec![(burst - 1) as u32]));
        let full = ENDED_LOG as u64 + 10;
        for count in burst + 1..=full {
            log_ended(&mut log, (count, count as u32));
        }
        assert_eq!(log.len(), ENDED_LOG);
        assert_eq!(ended_from(&log, 9, full), None);
        assert_eq!(ended_from(&log, 10, full).map(|v| v.len()), Some(ENDED_LOG));
    }

    /// A record's 32 bytes as `record_words` gives them (little-endian
    /// pairs of words).
    fn as_words(words: [u32; 8]) -> [u64; 4] {
        std::array::from_fn(|k| u64::from(words[2 * k]) | u64::from(words[2 * k + 1]) << 32)
    }

    #[test]
    fn records_decode_from_their_words_as_from_their_slot() {
        use super::{CONSTANT_ADDRESS_BITS, DecodedRecord, KIND_SHIFT, VIEW_TAG, constant_words};
        // A constant view named whole: its address and size back, small and
        // in units of 256 bytes.
        for (address, size) in [(0x1234_5678_9a00u64, 256u32), ((1 << CONSTANT_ADDRESS_BITS) - 256, 64 << 10)] {
            let [i, generation] = constant_words(address, size).expect("fits a record");
            let words = as_words([VIEW_TAG, i, generation, 0, 0, 0, 0, 0]);
            match super::record_from_words(words) {
                Some(DecodedRecord::Constant(a, s)) => assert_eq!((a, s), (address, size)),
                _ => panic!("a constant record decodes as a constant view"),
            }
        }
        // A table entry's record: index, generation and the carried words.
        let words = as_words([VIEW_TAG, 7, 3, 10, 11, 12, 13, 14]);
        match super::record_from_words(words) {
            Some(DecodedRecord::Staged(r)) => {
                assert_eq!((r.i, r.generation, r.carried), (7, 3, [10, 11, 12, 13, 14]));
            }
            _ => panic!("an entry's record decodes as staged"),
        }
        // A placed view's record is staged too (only constants are not).
        let placed = 2 << KIND_SHIFT | 5;
        assert!(matches!(
            super::record_from_words(as_words([VIEW_TAG, 1, placed, 0, 0, 0, 0, 0])),
            Some(DecodedRecord::Staged(r)) if r.generation == placed
        ));
        // No record of ours: the slot never written, or the title's free
        // list link over the tag.
        assert!(super::record_from_words([0; 4]).is_none());
        assert!(super::record_from_words(as_words([0xdead_beef, 7, 3, 0, 0, 0, 0, 0])).is_none());
    }

    #[test]
    fn fill_line_is_due_once_per_interval() {
        let next = std::sync::atomic::AtomicU64::new(0);
        assert!(due(&next, 10, 300_000));
        assert!(!due(&next, 10, 300_000));
        assert!(!due(&next, 300_009, 300_000));
        assert!(due(&next, 300_010, 300_000));
        assert!(!due(&next, 300_011, 300_000));
    }

    #[test]
    fn fill_text_names_counts_and_cap() {
        let full = fill_text(SHAPES as u64, 1 << 20, 1 << 20, 42);
        assert!(full.contains(&format!("shapes {SHAPES} of {SHAPES} (100.0%)")), "{full}");
        assert!(full.contains("entries without a resource 1048576 (cap 1048576)"), "{full}");
        assert!(full.ends_with("since the last line: 42"), "{full}");
        let empty = fill_text(0, 0, 0, 0);
        assert!(empty.contains("(0.0%)") && empty.contains("(no cap)"), "{empty}");
    }

    #[test]
    fn normalize_placed_desc_preserves_tex1d_array_srv_min_lod_clamp() {
        let mut a = [0xDEAD_BEEF; 16];
        a[0] = 28; // DXGI_FORMAT_R8G8B8A8_UNORM
        a[1] = 3; // D3D12_SRV_DIMENSION_TEXTURE1DARRAY
        a[2] = 0x1688; // Shader4ComponentMapping
        a[3] = 0xCAFE_BABE; // alignment padding (must be zeroed)
        a[4] = 0; // MostDetailedMip
        a[5] = 4; // MipLevels
        a[6] = 1; // FirstArraySlice
        a[7] = 2; // ArraySize
        a[8] = 2.0f32.to_bits(); // ResourceMinLODClamp (must survive)
        a[9] = 0xBAAD_F00D; // union tail padding (must be zeroed)
        a[10] = 0x1111_2222; // placed address lo
        a[11] = 0x0000_0001; // placed address hi
        // a[12..16] stay 0xDEAD_BEEF (console trailing fields, must be zeroed)

        let norm_a = normalize_placed_desc(false, &a);
        assert_eq!(norm_a[3], 0, "SRV alignment padding word 3 must be zeroed");
        assert_eq!(
            norm_a[8],
            2.0f32.to_bits(),
            "Texture1DArray SRV ResourceMinLODClamp (word 8) must be preserved"
        );
        assert_eq!(norm_a[9], 0, "SRV union tail word 9 must be zeroed");
        assert_eq!(norm_a[10], a[10]);
        assert_eq!(norm_a[11], a[11]);
        assert_eq!(&norm_a[12..], &[0, 0, 0, 0], "console trailing words 12..16 must be zeroed");

        let mut b = a;
        b[8] = 3.0f32.to_bits();
        let resource = [0u32; 14];
        assert_ne!(
            shape_of(false, &resource, &a).0,
            shape_of(false, &resource, &b).0,
            "Texture1DArray SRVs with different ResourceMinLODClamp must produce distinct Shape keys"
        );

        let mut a_dirty = a;
        a_dirty[3] = 0x1234_5678;
        a_dirty[9] = 0x8765_4321;
        a_dirty[12] = 0xAAAA_BBBB;
        assert_eq!(
            shape_of(false, &resource, &a).0,
            shape_of(false, &resource, &a_dirty).0,
            "identical Texture1DArray SRVs with different padding/tail garbage must produce the same Shape key"
        );

        // UAV Texture1DArray uses 5 words (0..5); words 5..10 remain zeroed.
        let mut uav = [0xDEAD_BEEF; 16];
        uav[0] = 28;
        uav[1] = 3; // D3D12_UAV_DIMENSION_TEXTURE1DARRAY
        uav[2] = 0; // MipSlice
        uav[3] = 1; // FirstArraySlice
        uav[4] = 2; // ArraySize
        uav[10] = 0x3333_4444;
        uav[11] = 0x0000_0002;
        let norm_uav = normalize_placed_desc(true, &uav);
        assert_eq!(&norm_uav[..5], &uav[..5]);
        assert_eq!(&norm_uav[5..10], &[0; 5]);
        assert_eq!(norm_uav[10], uav[10]);
        assert_eq!(norm_uav[11], uav[11]);
        assert_eq!(&norm_uav[12..], &[0; 4]);
    }
}
