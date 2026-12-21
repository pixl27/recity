//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`). The shim keeps separate pools by size and use,
//! and takes a piece back when the host destroys the texture placed in it
//! (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        block: u64,
        flags: u32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
}

/// `larp_d3d12ma_create`'s flags (`d3d12ma/shim.cpp`; VODKA v0.6.1,
/// skuza-oss/vodka a3afc7a9).
const INFO_CACHE: u32 = 1;
const NARROW_SEARCH: u32 = 2;

/// Whether the device's answers for a description are kept
/// (`GetResourceAllocationInfo` asked once per description).
fn info_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXTURE_ALLOC_INFO_CACHE", "placed textures' allocation info asked once")
}

/// Whether the allocator's worst-case search of a heap looks only where a
/// texture could fit (same result, fewer free blocks walked).
fn narrow_search() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXHEAP_FAST_SEARCH", "placed textures' heap search narrowed")
}

fn allocator_flags() -> u32 {
    u32::from(info_cache()) * INFO_CACHE | u32::from(narrow_search()) * NARROW_SEARCH
}

/// Top-tier block sizes. Keep the branch's compact mode below a 10 GiB local budget.
const BLOCK: u64 = 64 << 20;
const BLOCK_COMPACT: u64 = 32 << 20;

fn select_block_size(override_mb: Option<&str>, tight_budget: bool) -> u64 {
    if let Some(raw) = override_mb
        && let Ok(mb) = raw.trim().parse::<u64>()
        && (8..=256).contains(&mb)
    {
        return mb << 20;
    }
    if tight_budget { BLOCK_COMPACT } else { BLOCK }
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator {
    raw: *mut c_void,
    block: u64,
}
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Allocator> = OnceLock::new();
/// When the last try to make [`ALLOCATOR`] failed; `None` before the
/// first failure and again once it is made.
static FAILED_AT: Mutex<Option<Instant>> = Mutex::new(None);

/// The wait after a failed try before the allocator is tried again
/// (`LARP_TEXHEAP_RETRY_MS`, default 5000 ms; `0`: one try for the run,
/// as before). After lmb v0.8.0 (larp-more-better `texheap.rs`), where a
/// failure no longer holds for the whole run: here a placed texture has
/// no other way to be made ([`texture`] is its only maker), so without a
/// new try every one the title places would be missing until it exits.
fn retry_delay(raw: Option<&str>) -> Duration {
    Duration::from_millis(raw.and_then(|v| v.trim().parse().ok()).unwrap_or(5000))
}

fn retry_delay_set() -> Duration {
    static DELAY: OnceLock<Duration> = OnceLock::new();
    *DELAY.get_or_init(|| {
        let delay = retry_delay(std::env::var("LARP_TEXHEAP_RETRY_MS").ok().as_deref());
        let ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
        if ms == 0 {
            tracing::info!("placed textures: allocator tried once; a failure holds for the run (LARP_TEXHEAP_RETRY_MS)");
        } else {
            tracing::info!("placed textures: allocator tried again {ms} ms after a failure (LARP_TEXHEAP_RETRY_MS)");
        }
        delay
    })
}

/// What one ask for a value made once ([`made_once`]) found.
#[derive(Debug, PartialEq)]
enum Made<'a, T, E> {
    Ready(&'a T),
    /// Not made, and the last failure is younger than the wait (or a
    /// wait of zero keeps it for the run): nothing tried.
    Waiting,
    /// Tried now and failed; `first`: no failure before it.
    Failed { error: E, first: bool },
}

/// `cell`'s value, made by `make` on the first ask, and after a failure
/// again only once `delay` has passed since it (never with a zero
/// `delay`). One caller makes at a time: the others wait on `failed_at`
/// for its outcome, as they waited on the cell before, since a caller
/// with nothing has no texture to fall back to.
fn made_once<'a, T, E>(
    cell: &'a OnceLock<T>,
    failed_at: &Mutex<Option<Instant>>,
    delay: Duration,
    now: impl Fn() -> Instant,
    make: impl FnOnce() -> Result<T, E>,
) -> Made<'a, T, E> {
    if let Some(made) = cell.get() {
        return Made::Ready(made);
    }
    let mut failed = failed_at.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(made) = cell.get() {
        return Made::Ready(made);
    }
    if let Some(at) = *failed
        && (delay.is_zero() || now().saturating_duration_since(at) < delay)
    {
        return Made::Waiting;
    }
    match make() {
        Ok(made) => {
            *failed = None;
            Made::Ready(cell.get_or_init(|| made))
        }
        Err(error) => {
            let first = failed.replace(now()).is_none();
            Made::Failed { error, first }
        }
    }
}

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    if let Some(a) = ALLOCATOR.get() {
        return Some(a);
    }
    // Query budget before taking the maker's lock to avoid any re-entrancy
    // through `cardmem::look() -> texheap::bytes()`.
    let override_mb = std::env::var("LARP_TEX_BLOCK_MB").ok();
    let block = select_block_size(override_mb.as_deref(), crate::cardmem::tight_budget());
    let flags = allocator_flags();
    let delay = retry_delay_set();
    let made = made_once(&ALLOCATOR, &FAILED_AT, delay, Instant::now, || {
        // SAFETY: plain queries and object creation; the allocator
        // holds the device and the adapter it is given.
        unsafe {
            let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
            let mut allocator = std::ptr::null_mut();
            larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), block, flags, &mut allocator).ok()?;
            windows::core::Result::Ok(Allocator { raw: allocator, block })
        }
    });
    match made {
        Made::Ready(allocator) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::info!(
                    "placed textures: host textures cut from D3D12 Memory Allocator's size-segregated pools \
                     (top block {} MiB)",
                    allocator.block >> 20
                );
            });
            Some(allocator)
        }
        Made::Waiting => None,
        Made::Failed { error, first: true } => {
            tracing::error!(
                %error,
                retry_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                "placed textures: no allocator for their host textures: none is made (tried again after retry_ms; 0: never)"
            );
            None
        }
        Made::Failed { error, first: false } => {
            tracing::debug!(%error, "placed textures: a new try at their allocator failed");
            None
        }
    }
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(allocator.block);
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.raw,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.raw, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.raw, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.raw, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, BLOCK_COMPACT, Made, made_once, retry_delay, select_block_size};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    #[test]
    fn retry_delay_reads_milliseconds_with_five_seconds_by_default() {
        assert_eq!(retry_delay(None), Duration::from_secs(5));
        assert_eq!(retry_delay(Some("")), Duration::from_secs(5));
        assert_eq!(retry_delay(Some("soon")), Duration::from_secs(5));
        assert_eq!(retry_delay(Some("-1")), Duration::from_secs(5));
        assert_eq!(retry_delay(Some(" 50 ")), Duration::from_millis(50));
        assert_eq!(retry_delay(Some("0")), Duration::ZERO);
    }

    #[test]
    fn a_failure_is_tried_again_only_once_the_wait_has_passed() {
        let cell = OnceLock::new();
        let failed_at = Mutex::new(None);
        let t0 = Instant::now();
        let wait = Duration::from_millis(5000);
        let ms = Duration::from_millis(1);
        let fail = || Err::<u32, &str>("E_FAIL");
        let never = || -> Result<u32, &str> { panic!("tried during the wait") };

        assert_eq!(made_once(&cell, &failed_at, wait, || t0, fail), Made::Failed { error: "E_FAIL", first: true });
        assert_eq!(*failed_at.lock().unwrap(), Some(t0));
        assert_eq!(made_once(&cell, &failed_at, wait, || t0 + wait - ms, never), Made::Waiting);
        // The wait counts from the last failure, not the first.
        let t1 = t0 + wait;
        assert_eq!(made_once(&cell, &failed_at, wait, || t1, fail), Made::Failed { error: "E_FAIL", first: false });
        assert_eq!(*failed_at.lock().unwrap(), Some(t1));
        assert_eq!(made_once(&cell, &failed_at, wait, || t1 + wait - ms, never), Made::Waiting);
        assert!(cell.get().is_none());

        assert_eq!(made_once(&cell, &failed_at, wait, || t1 + wait, || Ok::<u32, &str>(7)), Made::Ready(&7));
        assert_eq!(*failed_at.lock().unwrap(), None);
        assert_eq!(made_once(&cell, &failed_at, wait, || t1 + wait, never), Made::Ready(&7));
    }

    #[test]
    fn a_zero_wait_keeps_the_first_failure_for_the_run() {
        let cell = OnceLock::<u32>::new();
        let failed_at = Mutex::new(None);
        let t0 = Instant::now();
        let first = made_once(&cell, &failed_at, Duration::ZERO, || t0, || Err("E_FAIL"));
        assert_eq!(first, Made::Failed { error: "E_FAIL", first: true });
        let hour = t0 + Duration::from_secs(3600);
        let later = made_once(&cell, &failed_at, Duration::ZERO, || hour, || -> Result<u32, &str> { panic!("retried") });
        assert_eq!(later, Made::Waiting);
        assert_eq!(*failed_at.lock().unwrap(), Some(t0));
    }

    #[test]
    fn a_caller_waits_for_the_one_making_and_shares_its_value() {
        let cell = OnceLock::new();
        let failed_at = Mutex::new(None);
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let (second_tx, second_rx) = std::sync::mpsc::channel();
        let (cell, failed_at) = (&cell, &failed_at);
        std::thread::scope(|scope| {
            let maker = scope.spawn(move || {
                made_once(cell, failed_at, Duration::ZERO, Instant::now, || {
                    started_tx.send(()).unwrap();
                    go_rx.recv().unwrap();
                    Ok::<u32, ()>(11)
                })
                .eq(&Made::Ready(&11))
            });
            started_rx.recv().unwrap();
            scope.spawn(move || {
                let got = made_once(cell, failed_at, Duration::ZERO, Instant::now, || -> Result<u32, ()> {
                    panic!("a second maker while the first is making")
                });
                second_tx.send(got == Made::Ready(&11)).unwrap();
            });
            // The second caller has nothing to give before the first is done.
            assert!(second_rx.recv_timeout(Duration::from_millis(200)).is_err());
            go_tx.send(()).unwrap();
            assert_eq!(second_rx.recv_timeout(Duration::from_secs(10)), Ok(true));
            assert!(maker.join().unwrap());
        });
    }

    #[test]
    fn heap_block_override_is_bounded() {
        assert_eq!(select_block_size(None, true), BLOCK_COMPACT);
        assert_eq!(select_block_size(None, false), BLOCK);
        assert_eq!(select_block_size(Some(" 8 "), false), 8 << 20);
        assert_eq!(select_block_size(Some("256"), true), 256 << 20);
        assert_eq!(select_block_size(Some("7"), true), BLOCK_COMPACT);
        assert_eq!(select_block_size(Some("257"), false), BLOCK);
    }
}
