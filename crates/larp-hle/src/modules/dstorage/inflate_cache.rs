//! Short-lived working set for ordinary zlib requests. Changing the camera can
//! repeatedly request the same compressed blocks, even when the file data is
//! already in the OS cache. BCPack uses the separate persistent store.
//!
//! The budget is RAM only, set by the installed memory (192 MiB from 15 GiB
//! reported, none below; `LARP_INFLATE_CACHE_MB` overrides it, 0 turns it
//! off). From VODKA v0.6.2 (skuza-oss/vodka bc10254c).
//!
//! A full cache evicts about what it takes in. Each storage worker keeps the
//! buffers its inserts evicted (once no copy holds them; at most 1 MiB and
//! 64 of them) and decodes its next blocks into them instead of a fresh
//! allocation faulted in page by page (`LARP_INFLATE_SPARES`, on; `=0`
//! allocates every output as before). vodka v0.9.0-rc.3 eaee8e666.
//! [`release_decoded`] gives the whole working set back, and every worker's
//! spares with it, when a read is refused for want of memory.
use super::{HRESULT, MEMORY_SOURCE, Request, ZLIB};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

const SHARDS: usize = 16;
const MIB: usize = 1 << 20;
const MAX_ENTRIES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    File {
        generation: u64,
        offset: u64,
        bytes: u32,
    },
    Memory([u8; 32]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    source: Source,
    size: u32,
}

#[derive(Default)]
struct Shard {
    used: usize,
    order: VecDeque<Key>,
    data: HashMap<Key, (Arc<Vec<u8>>, bool)>,
}

impl Shard {
    fn get(&mut self, key: &Key) -> Option<Arc<Vec<u8>>> {
        let (value, used) = self.data.get_mut(key)?;
        *used = true;
        Some(value.clone())
    }

    // Second chance for frequently zoomed assets. A scan of unrelated world
    // data should evict cold entries first. One order entry per live key.
    // Returns what it evicted, for the caller to let go (or keep as spares)
    // with the shard's lock let go.
    fn insert(&mut self, key: Key, value: Arc<Vec<u8>>, budget: usize) -> Vec<Arc<Vec<u8>>> {
        let mut evicted = Vec::new();
        let cost = value.capacity();
        if cost > budget || self.data.contains_key(&key) {
            return evicted;
        }
        while self.used + cost > budget || self.order.len() >= MAX_ENTRIES {
            let Some(old) = self.order.pop_front() else {
                return evicted;
            };
            if let Some((_, referenced)) = self.data.get_mut(&old)
                && std::mem::take(referenced)
            {
                self.order.push_back(old);
                continue;
            }
            if let Some((old, _)) = self.data.remove(&old) {
                self.used -= old.capacity();
                evicted.push(old);
            }
        }
        self.order.push_back(key);
        self.used += cost;
        self.data.insert(key, (value, false));
        evicted
    }

    /// Everything, for the caller to let go with the lock let go.
    fn take_all(&mut self) -> HashMap<Key, (Arc<Vec<u8>>, bool)> {
        self.used = 0;
        self.order.clear();
        std::mem::take(&mut self.data)
    }
}

/// The most a worker keeps in evicted buffers for its next outputs, beside
/// the working set: 16 of the usual 64 KiB, at most [`SPARE_COUNT`]
/// buffers. Larger buffers are let go.
const SPARE_BYTES: usize = MIB;
const SPARE_COUNT: usize = 64;

/// Buffers the cache evicted, for this worker's next outputs.
struct Spares {
    idle: Vec<Vec<u8>>,
    bytes: usize,
    /// [`RELEASES`] when these were kept.
    releases: u64,
}

/// Times the working set was given back ([`release_decoded`]): a worker
/// lets go of what it kept before the last one at its next output.
static RELEASES: AtomicU64 = AtomicU64::new(0);

impl Spares {
    const fn new() -> Self {
        Self { idle: Vec::new(), bytes: 0, releases: 0 }
    }

    /// The smallest buffer that holds `size`, if it wastes no more than an
    /// eighth of it (the cache charges whole buffers), empty: its old bytes
    /// are never shown. All of them go if the working set was given back
    /// since they were kept.
    fn take(&mut self, size: usize, releases: u64) -> Option<Vec<u8>> {
        if self.releases != releases {
            *self = Self { releases, ..Self::new() };
        }
        let (i, _) = self
            .idle
            .iter()
            .enumerate()
            .filter(|(_, data)| (size..=size + size / 8).contains(&data.capacity()))
            .min_by_key(|(_, data)| data.capacity())?;
        let data = self.idle.remove(i);
        self.bytes -= data.capacity();
        Some(data)
    }

    /// Keeps `data` (emptied) unless it is too large, in place of the oldest
    /// ones: sizes no longer asked for must not hold the room.
    fn put(&mut self, mut data: Vec<u8>) {
        let capacity = data.capacity();
        if !(1..=SPARE_BYTES).contains(&capacity) {
            return;
        }
        while self.bytes + capacity > SPARE_BYTES || self.idle.len() == SPARE_COUNT {
            self.bytes -= self.idle.remove(0).capacity();
        }
        data.clear();
        self.bytes += capacity;
        self.idle.push(data);
    }
}

thread_local! {
    static SPARES: RefCell<Spares> = const { RefCell::new(Spares::new()) };
}

/// `LARP_INFLATE_SPARES`: `0`, `off`, `false` or `no` allocate every output
/// as before; anything else, or unset, reuses evicted buffers. Read once,
/// said once (INFO).
fn spares_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = spares_asked(std::env::var("LARP_INFLATE_SPARES").ok().as_deref());
        tracing::info!(
            on,
            "dstorage: decoded zlib blocks reuse the buffers the working set evicted, up to 1 MiB a worker \
             (LARP_INFLATE_SPARES=0 allocates each)"
        );
        on
    })
}

fn spares_asked(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Outputs decoded into a spare since the start (`LARP_INFLATE_STATS=1`'s
/// line "dstorage: zlib reuse").
static SPARES_TAKEN: AtomicU64 = AtomicU64::new(0);

/// A buffer of `size` zeroed bytes for an output: a spare of this worker's
/// (`spares`) whose capacity the cache would accept under `limit`, else a
/// new one ([`fresh_output`]); None if the memory for it was refused twice.
fn output_buffer(size: usize, limit: usize, spares: bool) -> Option<Vec<u8>> {
    let spare = spares
        .then(|| SPARES.with_borrow_mut(|s| s.take(size, RELEASES.load(Relaxed))))
        .flatten()
        .filter(|data| data.capacity() <= limit);
    match spare {
        Some(mut data) => {
            SPARES_TAKEN.fetch_add(1, Relaxed);
            data.resize(size, 0);
            Some(data)
        }
        None => fresh_output(size, Vec::try_reserve_exact, release_decoded),
    }
}

/// A new buffer of `size` zeroed bytes, its memory asked by `reserve`: if
/// refused, the decoded working set is given back (`release`) and it is
/// asked once more; refused again, None, which fails the request as out of
/// memory where the allocation used to end the run (vodka v0.9.0-rc.3
/// d494eb0d5).
fn fresh_output(
    size: usize,
    mut reserve: impl FnMut(&mut Vec<u8>, usize) -> Result<(), std::collections::TryReserveError>,
    release: impl FnOnce(),
) -> Option<Vec<u8>> {
    let mut data = Vec::new();
    if reserve(&mut data, size).is_err() {
        release();
        reserve(&mut data, size).ok()?;
    }
    data.resize(size, 0);
    Some(data)
}

/// `evicted`, let go: kept as this worker's spares (`spares`) where no copy
/// holds them any more; a buffer still being copied to the title is let go
/// by its last holder instead.
fn recycle(evicted: Vec<Arc<Vec<u8>>>, spares: bool) {
    if !spares {
        return;
    }
    SPARES.with_borrow_mut(|s| evicted.into_iter().filter_map(Arc::into_inner).for_each(|data| s.put(data)));
}

/// Decodes `compressed` into a buffer of `size` bytes (a spare where there
/// is one), cut to the bytes produced. A failed decode's buffer goes back
/// to the spares.
fn decode(compressed: &[u8], size: usize, limit: usize, spares: bool) -> Result<Vec<u8>, HRESULT> {
    let mut data = output_buffer(size, limit, spares).ok_or(super::E_OUTOFMEMORY)?;
    match super::inflate(compressed, &mut data) {
        Ok(n) => {
            data.truncate(n);
            Ok(data)
        }
        Err(hr) => {
            recycle(vec![Arc::new(data)], spares);
            Err(hr)
        }
    }
}

/// `decoded` into `bucket` under `limit`; what that evicted is recycled
/// with the lock let go.
fn keep(bucket: &Mutex<Shard>, key: Key, decoded: &Arc<Vec<u8>>, limit: usize, spares: bool) {
    let evicted = bucket.lock().unwrap_or_else(|e| e.into_inner()).insert(key, decoded.clone(), limit);
    recycle(evicted, spares);
}

/// Gives the decoded working set back (every shard, each let go with its
/// lock let go), and the spares every worker kept: this one's at once, the
/// others' at their next output. Copies still being made keep their own
/// references. Called when Windows refuses a read for want of memory
/// (`super::read_exact_with`).
#[cold]
pub(super) fn release_decoded() {
    RELEASES.fetch_add(1, Relaxed);
    SPARES.set(Spares::new());
    if let Some(shards) = CACHE.get() {
        release_shards(shards);
    }
}

fn release_shards(shards: &[Mutex<Shard>]) {
    for shard in shards {
        let taken = shard.lock().unwrap_or_else(|e| e.into_inner()).take_all();
        drop(taken);
    }
}

fn budget_mb(ram: Option<u64>) -> usize {
    match ram {
        Some(48..) => 768,
        Some(24..) => 512,
        Some(15..) => 192,
        _ => 0,
    }
}

fn budget() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = std::env::var("LARP_INFLATE_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| budget_mb(super::total_ram_gib()))
            .min(2048);
        tracing::info!(mb, "dstorage: decoded zlib working set");
        mb * MIB / SHARDS
    })
}

static CACHE: OnceLock<[Mutex<Shard>; SHARDS]> = OnceLock::new();

fn shard(key: &Key) -> &'static Mutex<Shard> {
    let shards = CACHE.get_or_init(|| std::array::from_fn(|_| Mutex::default()));
    let seed = match key.source {
        Source::File {
            generation, offset, ..
        } => offset ^ generation.wrapping_mul(0x9e3779b97f4a7c15),
        Source::Memory(bytes) => u64::from_le_bytes(bytes[..8].try_into().unwrap()),
    };
    &shards[(seed.wrapping_mul(0x9e3779b97f4a7c15) >> 60) as usize]
}

fn count(hit: bool, size: usize, memory: bool) {
    static REPORT: OnceLock<bool> = OnceLock::new();
    if !*REPORT.get_or_init(|| std::env::var("LARP_INFLATE_STATS").as_deref() == Ok("1")) {
        return;
    }
    static REQUESTS: AtomicU64 = AtomicU64::new(0);
    static MEMORY: AtomicU64 = AtomicU64::new(0);
    static HITS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    if hit {
        HITS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size as u64, Relaxed);
    }
    if memory {
        MEMORY.fetch_add(1, Relaxed);
    }
    let requests = REQUESTS.fetch_add(1, Relaxed) + 1;
    if requests % 1024 == 0 {
        tracing::info!(
            requests,
            memory = MEMORY.load(Relaxed),
            hits = HITS.load(Relaxed),
            reused_mb = BYTES.load(Relaxed) >> 20,
            spares_taken = SPARES_TAKEN.load(Relaxed),
            "dstorage: zlib reuse"
        );
    }
}

/// File reads are stable for the life of the open, read-only, FILE_SHARE_READ
/// handle. A new open always receives a fresh generation, even at the same
/// path and object address. Memory sources can be overwritten between reads.
pub(super) fn serve(request: &Request) -> Option<Result<Arc<Vec<u8>>, HRESULT>> {
    serve_with_limit(request, budget())
}

fn serve_with_limit(request: &Request, limit: usize) -> Option<Result<Arc<Vec<u8>>, HRESULT>> {
    if request.options != ZLIB && request.options != (ZLIB | MEMORY_SOURCE) {
        return None;
    }
    let size = request.destination_size;
    if !(4096..=4 * 1024 * 1024).contains(&size)
        || size as usize > limit
        || request.source_size == 0
        || request.source.is_null()
    {
        return None;
    }
    let memory = request.options & MEMORY_SOURCE != 0;
    let source = if memory {
        // SAFETY: request validation and lifetime are the same as read_source.
        let bytes = unsafe {
            std::slice::from_raw_parts(request.source.cast::<u8>(), request.source_size as usize)
        };
        Source::Memory(*blake3::hash(bytes).as_bytes())
    } else {
        // SAFETY: file reference is held by this worker until completion.
        let file = unsafe { &*request.source.cast::<super::Instance<super::File>>() };
        Source::File {
            generation: file.state.generation,
            offset: request.offset,
            bytes: request.source_size,
        }
    };
    let key = Key { source, size };
    let bucket = shard(&key);
    let hit = bucket.lock().unwrap_or_else(|e| e.into_inner()).get(&key);
    count(hit.is_some(), size as usize, memory);
    if let Some(data) = hit {
        return Some(Ok(data));
    }
    // No lock held during I/O, decoding or copying to the title. Cache only
    // successful results, and never remember uninitialised destination tails.
    Some((|| {
        let compressed = super::unpacked_source(request, 0)?;
        let spares = spares_on();
        let data = decode(&compressed, size as usize, limit, spares)
            .map_err(|hr| super::fail(request, hr, "zlib"))?;
        let decoded = Arc::new(data);
        keep(bucket, key, &decoded, limit, spares);
        Ok(decoded)
    })())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refused output gives the working set back once and is asked once
    /// more: given then, it is `size` zeroed bytes; refused again, None.
    /// Given at once, nothing is given back.
    #[test]
    fn a_refused_output_gives_the_working_set_back_and_asks_once_more() {
        for refused_again in [false, true] {
            let (mut asked, released) = (0, std::cell::Cell::new(0));
            let out = fresh_output(
                4096,
                |data, size| {
                    assert_eq!(released.get(), asked, "the set goes back between the two asks");
                    asked += 1;
                    data.try_reserve_exact(if asked == 1 || refused_again { usize::MAX } else { size })
                },
                || released.set(released.get() + 1),
            );
            assert_eq!((asked, released.get()), (2, 1));
            assert_eq!(out, (!refused_again).then(|| vec![0u8; 4096]));
        }
        let out = fresh_output(16, Vec::try_reserve_exact, || panic!("given at once"));
        assert_eq!(out, Some(vec![0u8; 16]));
    }

    fn key(i: u64) -> Key {
        Key {
            source: Source::File {
                generation: i,
                offset: 0,
                bytes: 4,
            },
            size: 8,
        }
    }
    #[test]
    fn clock_keeps_hot_entries_and_active_copies_survive_eviction() {
        let mut cache = Shard::default();
        for i in 0..2 {
            cache.insert(key(i), Arc::new(vec![i as u8; 8]), 16);
        }
        let hold = cache.get(&key(0)).unwrap();
        cache.insert(key(2), Arc::new(vec![2; 8]), 16);
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(0)).is_some());
        for i in 3..9 {
            cache.insert(key(i), Arc::new(vec![i as u8; 8]), 16);
        }
        assert_eq!(hold.as_slice(), &[0; 8]);
        assert_eq!(cache.used, 16);
    }
    #[test]
    fn concurrent_misses_cannot_double_charge_or_override_a_value() {
        let mut cache = Shard::default();
        for _ in 0..4 {
            cache.insert(key(1), Arc::new(vec![3; 8]), 8);
        }
        assert_eq!((cache.used, cache.order.len()), (8, 1));
        assert!(cache.get(&key(2)).is_none());
        assert!(cache.get(&Key { size: 7, ..key(1) }).is_none());
        cache.insert(key(3), Arc::new(vec![0; 9]), 8);
        assert!(cache.get(&key(1)).is_some());
        assert_eq!(budget_mb(Some(8)), 0);
    }

    #[test]
    fn repeated_decode_matches_bytes_and_never_reuses_a_mutated_memory_source() {
        // Two equal-size compressed streams at the same address, shorter than
        // the destination. A cache hit must not change either written length.
        let mut src: [u8; 28] = [
            120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 108, 239, 95, 202, 30, 14, 40, 0, 0, 0,
            160, 115, 3, 255, 173, 16, 61,
        ];
        let mut req = Request {
            options: ZLIB | MEMORY_SOURCE,
            source: src.as_ptr().cast(),
            offset: 0,
            source_size: src.len() as u32,
            destination_size: 8192,
            intermediate_size: 0,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        assert!(serve_with_limit(&req, 0).is_none());
        let first = serve_with_limit(&req, MIB).unwrap().unwrap();
        let again = serve_with_limit(&req, MIB).unwrap().unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(first.as_slice(), &[0x41; 4096]);
        src.copy_from_slice(&[
            120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 110, 239, 31, 202, 30, 14, 40, 0, 0, 0,
            160, 115, 3, 15, 60, 32, 61,
        ]);
        req.source = src.as_ptr().cast();
        let changed = serve_with_limit(&req, MIB).unwrap().unwrap();
        assert_eq!(changed.as_slice(), &[0x42; 4096]);
        req.options |= super::super::BCPACK;
        assert!(serve_with_limit(&req, MIB).is_none());
    }

    #[test]
    fn spare_buffers_fit_closely_and_stay_within_one_workers_bound() {
        let mut spares = Spares::new();
        let buffer = |capacity| {
            let data = vec![0xa5; capacity];
            assert_eq!(data.capacity(), capacity);
            data
        };
        for capacity in [73728, 65536, 73729] {
            spares.put(buffer(capacity));
        }
        // 65536 + 65536 / 8 = 73728: the closest first, then up to an eighth
        // more, never less nor more.
        assert_eq!(spares.take(65536, 0).map(|d| (d.len(), d.capacity())), Some((0, 65536)));
        assert_eq!(spares.take(65536, 0).map(|d| d.capacity()), Some(73728));
        assert_eq!(spares.take(65536, 0), None);
        assert_eq!(spares.take(73730, 0), None);
        assert_eq!(spares.bytes, 73729);
        // Too large, or empty: not kept, and what is kept stays.
        spares.put(buffer(SPARE_BYTES + 1));
        spares.put(Vec::new());
        assert_eq!((spares.idle.len(), spares.bytes), (1, 73729));
        // The working set given back since: everything kept goes.
        assert_eq!(spares.take(73729, 1), None);
        assert_eq!((spares.idle.len(), spares.bytes), (0, 0));
        // The oldest make room, by bytes and by count.
        for capacity in [4096, SPARE_BYTES - 4096, 8192] {
            spares.put(buffer(capacity));
        }
        assert_eq!((spares.idle.len(), spares.bytes), (1, 8192));
        spares.put(buffer(SPARE_BYTES));
        assert_eq!((spares.idle.len(), spares.bytes), (1, SPARE_BYTES));
        spares.put(buffer(1));
        assert_eq!((spares.idle.len(), spares.bytes), (1, 1));
        for _ in 0..2 * SPARE_COUNT {
            spares.put(buffer(4096));
        }
        assert_eq!((spares.idle.len(), spares.bytes), (SPARE_COUNT, SPARE_COUNT * 4096));
        assert!(spares.idle.iter().all(Vec::is_empty));
    }

    fn zlib(bytes: &[u8]) -> Vec<u8> {
        let mut packed = vec![0; zlib_rs::compress_bound(bytes.len())];
        let (stream, code) = zlib_rs::compress_slice(&mut packed, bytes, Default::default());
        assert_eq!(code, zlib_rs::ReturnCode::Ok);
        stream.to_vec()
    }

    /// Decodes 48 distinct blocks through one shard that holds one block,
    /// on a thread of its own (its own spares); every third block shorter
    /// than its buffer. Returns how many outputs took the buffer evicted
    /// just before.
    fn reused_outputs(spares: bool) -> usize {
        std::thread::spawn(move || {
            let size = 65536;
            let shard = Mutex::new(Shard::default());
            let payload =
                |i: usize| -> Vec<u8> { (0..if i % 3 == 2 { size / 2 } else { size }).map(|at| (at * 7 + at / 251 + i) as u8).collect() };
            let mut reused = 0;
            for i in 0..48 {
                let expected = payload(i);
                let spare = SPARES.with_borrow(|s| s.idle.first().map(|d| d.as_ptr()));
                let data = Arc::new(decode(&zlib(&expected), size, size, spares).unwrap());
                // A reused buffer shows none of the longer block it held.
                assert_eq!(*data, expected);
                assert_eq!(data.capacity(), size);
                if spare == Some(data.as_ptr()) {
                    reused += 1;
                }
                keep(&shard, key(i as u64), &data, size, spares);
                drop(data);
                let (count, bytes) = SPARES.with_borrow(|s| (s.idle.len(), s.bytes));
                assert!(count <= 1 && bytes <= size, "{count} {bytes}");
                if !spares {
                    assert_eq!(count, 0);
                }
            }
            // A failed decode gives its buffer back, not its bytes.
            let mut bad = zlib(&payload(0));
            *bad.last_mut().unwrap() ^= 1;
            assert!(decode(&bad, size, size, spares).is_err());
            let kept = SPARES.with_borrow(|s| (s.idle.len(), s.idle.iter().all(Vec::is_empty)));
            assert_eq!(kept, (usize::from(spares), true));
            reused
        })
        .join()
        .unwrap()
    }

    #[test]
    fn evicted_outputs_are_decoded_into_again_without_changing_what_is_decoded() {
        // The first two outputs have nothing to reuse (the first insert
        // evicts nothing, the second evicts the first block); every later
        // one takes the block the insert before it evicted.
        assert_eq!(reused_outputs(true), 46);
        assert_eq!(reused_outputs(false), 0);
    }

    #[test]
    fn a_held_evicted_block_is_left_to_its_holder() {
        std::thread::spawn(|| {
            let shard = Mutex::new(Shard::default());
            let first = Arc::new(vec![1u8; 4096]);
            keep(&shard, key(1), &first, 4096, true);
            let second = Arc::new(vec![2u8; 4096]);
            keep(&shard, key(2), &second, 4096, true);
            // `first` was evicted while held here: not a spare.
            assert_eq!(SPARES.with_borrow(|s| s.idle.len()), 0);
            assert_eq!(first.as_slice(), &[1; 4096]);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn giving_the_working_set_back_empties_every_shard_and_spares_held_copies() {
        let shards: [Mutex<Shard>; 2] = std::array::from_fn(|_| Mutex::default());
        let held = Arc::new(vec![7u8; 16]);
        shards[0].lock().unwrap().insert(key(1), held.clone(), 64);
        shards[1].lock().unwrap().insert(key(2), Arc::new(vec![8u8; 16]), 64);
        release_shards(&shards);
        for shard in &shards {
            let s = shard.lock().unwrap();
            assert_eq!((s.used, s.order.len(), s.data.len()), (0, 0, 0));
        }
        assert_eq!(held.as_slice(), &[7; 16]);
        assert_eq!(Arc::strong_count(&held), 1);
    }

    #[test]
    fn spares_are_on_unless_switched_off() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("yes")] {
            assert!(spares_asked(value), "{value:?}");
        }
        for value in ["0", " off ", "FALSE", "no"] {
            assert!(!spares_asked(Some(value)), "{value}");
        }
    }

    #[test]
    fn source_ranges_and_output_limits_distinguish_entries() {
        let original = key(1);
        let mut other = original;
        if let Source::File { ref mut offset, .. } = other.source {
            *offset = 65536;
        }
        assert_ne!(original, other);
        if let Source::File {
            ref mut offset,
            ref mut bytes,
            ..
        } = other.source
        {
            *offset = 0;
            *bytes += 1;
        }
        assert_ne!(original, other);
        assert_ne!(original, key(2));
    }
}
