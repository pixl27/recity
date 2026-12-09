use std::cell::RefCell;
use std::fs;

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};

use super::*;

const PSO: &str = "0123456789abcdef0123456789abcdef";
const A: WindowsIdentity = WindowsIdentity {
    adapter: [0xA1; 32],
    driver: 10,
    pix: false,
};
const BLOB_A: &[u8] = b"driver blob made by A";
const BLOB_B: &[u8] = b"driver blob made by B";

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        // The clock alone is not enough: tests that start on other threads
        // in the same tick got one folder, and the first to end deleted it
        // under the others (a blob read back as compiled). The count makes
        // each name this process's own.
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("larp-pso-test-{}-{nonce}-{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Tests run on many threads, and each `Scratch` has to be its own: two
/// tests that start in the same clock tick must not share (and then delete)
/// one folder.
#[test]
fn scratch_folders_made_at_once_on_many_threads_are_all_different() {
    const THREADS: usize = 16;
    for _ in 0..50 {
        let start = std::sync::Barrier::new(THREADS);
        let paths: Vec<PathBuf> = std::thread::scope(|s| {
            let made: Vec<_> = (0..THREADS)
                .map(|_| {
                    s.spawn(|| {
                        start.wait();
                        let scratch = Scratch::new();
                        let path = scratch.0.clone();
                        std::mem::forget(scratch);
                        path
                    })
                })
                .collect();
            made.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let mut unique = paths.clone();
        unique.sort();
        unique.dedup();
        for path in &unique {
            let _ = fs::remove_dir_all(path);
        }
        assert_eq!(unique.len(), paths.len(), "two scratch folders got one name");
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Call<T> {
    Accepted(T),
    Rejected(T),
    Compiled,
}

#[derive(Default)]
struct Driver(RefCell<Vec<Call<Vec<u8>>>>);

impl Driver {
    fn request(&self, store: &Store, own: &[u8], warmup: bool) -> bool {
        let (result, skipped) = unless_on_disk(warmup, || {
            pipeline_in(
                Some(store),
                PSO,
                "graphics",
                |cached| {
                    let mut calls = self.0.borrow_mut();
                    match cached {
                        Some(cached) if cached == own => {
                            calls.push(Call::Accepted(cached.to_vec()))
                        }
                        Some(cached) => {
                            calls.push(Call::Rejected(cached.to_vec()));
                            return Err(E_INVALIDARG.into());
                        }
                        None => calls.push(Call::Compiled),
                    }
                    Ok(Arc::<[u8]>::from(own))
                },
                |pso| Ok(pso.clone()),
            )
        });
        if skipped {
            assert_eq!(result.unwrap_err().code(), E_ABORT);
        } else {
            assert_eq!(&*result.unwrap(), own);
        }
        skipped
    }

    fn assert_calls(&self, expected: &[Call<&[u8]>]) {
        let calls = self.0.take();
        let actual: Vec<_> = calls
            .iter()
            .map(|call| match call {
                Call::Accepted(blob) => Call::Accepted(blob.as_slice()),
                Call::Rejected(blob) => Call::Rejected(blob.as_slice()),
                Call::Compiled => Call::Compiled,
            })
            .collect();
        assert_eq!(actual, expected);
    }
}

/// The in-process retention cap tests give their stores: the default's,
/// whatever `LARP_PIPELINE_BLOBS_MEMORY_MB` says in the environment.
const CAP: u64 = RETAINED_MB_DEFAULT << 20;

fn disk(root: &Path, identity: WindowsIdentity) -> Store {
    Store::new(root, Scope::NativeWindows(Some(identity)), CAP)
}

fn entry(store: &Store) -> PathBuf {
    path_of(store.entries.as_deref().unwrap(), PSO)
}

/// How long the writer may take to finish a store's entries before the
/// test calls it hung. Only a guard against a hang: the writer is one
/// thread below normal priority behind every test's entries, which a
/// loaded runner has taken more than 5 s to reach, so no test asserts how
/// soon an entry is written.
const HANG_GUARD: Duration = Duration::from_secs(120);

/// Waits until the writer has finished with every entry `store` gave it
/// (it takes each off `store.pending` once written, or once its write
/// failed), then asserts that the entry on disk is `blob`.
fn await_persistence(store: &Store, blob: &[u8]) {
    let path = entry(store);
    let began = Instant::now();
    while !store.pending.lock().unwrap().is_empty() {
        assert!(
            began.elapsed() < HANG_GUARD,
            "the writer still had {path:?} after {HANG_GUARD:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let bytes = [header(blob).as_slice(), blob].concat();
    assert!(
        fs::read(&path).is_ok_and(|actual| actual == bytes),
        "entry did not reach disk: {path:?}"
    );
}

#[test]
fn resident_warmup_materializes_a_graphics_blob_that_default_warmup_skips() {
    use super::super::make::Pending;

    let scratch = Scratch::new();
    let driver = Driver::default();
    let first_run = disk(&scratch.0, A);
    assert!(!driver.request(&first_run, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&first_run, BLOB_A);
    drop(first_run);

    let store = disk(&scratch.0, A);
    let default = Pending::new(Vec::new(), None);
    assert!(driver.request(&store, BLOB_A, default.needs_blob_only(false)));
    driver.assert_calls(&[]);
    assert!(default.release_if_unasked(false));

    let resident = Pending::new(Vec::new(), None);
    assert!(!driver.request(&store, BLOB_A, resident.needs_blob_only(true)));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    assert!(!resident.release_if_unasked(true));
}

fn a_b_a(identity_b: WindowsIdentity) {
    let scratch = Scratch::new();
    let driver = Driver::default();

    let a = disk(&scratch.0, A);
    assert!(
        !driver.request(&a, BLOB_A, true),
        "A's initial warmup must miss"
    );
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let b = disk(&scratch.0, identity_b);
    assert!(
        !b.on_disk(PSO),
        "A's on-disk blob must not be a warmup hit for B"
    );
    assert!(!driver.request(&b, BLOB_B, true));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&b, BLOB_B);
    drop(b);

    // Reopen with empty in-memory queues. Both entries must survive on disk.
    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    for (store, blob) in [(&a, BLOB_A), (&b, BLOB_B)] {
        assert!(
            driver.request(store, blob, true),
            "warmup must find this configuration's file"
        );
        driver.assert_calls(&[]);
        assert!(!driver.request(store, blob, false));
        driver.assert_calls(&[Call::Accepted(blob)]);
    }
}

#[test]
fn adapter_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity {
        adapter: [0xB2; 32],
        ..A
    });
}

#[test]
fn driver_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { driver: 20, ..A });
}

#[test]
fn pix_change_preserves_both_blob_sets() {
    a_b_a(WindowsIdentity { pix: true, ..A });
}

#[test]
fn legacy_windows_blobs_are_ignored_and_incomplete_identity_reuses_only_memory() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let legacy_blobs = [
        ("blobs", b"legacy default blob".as_slice()),
        ("blobs-pix", b"legacy PIX blob".as_slice()),
    ];
    for (folder, blob) in legacy_blobs {
        write(&scratch.0.join(folder), PSO, blob, false);
    }

    let memory = Store::new(&scratch.0, Scope::NativeWindows(None), CAP);
    assert!(memory.entries.is_none());
    assert!(!driver.request(&memory, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    assert!(driver.request(&memory, BLOB_A, true));
    assert!(!driver.request(&memory, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    drop(memory);

    let next_process = Store::new(&scratch.0, Scope::NativeWindows(None), CAP);
    assert!(!next_process.on_disk(PSO));
    assert_eq!(
        fs::read_dir(&scratch.0).unwrap().count(),
        legacy_blobs.len()
    );
    assert!(!driver.request(&next_process, BLOB_B, false));
    driver.assert_calls(&[Call::Compiled]);

    for pix in [false, true] {
        let store = disk(&scratch.0, WindowsIdentity { pix, ..A });
        assert!(!driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, BLOB_A);
    }
    for (folder, blob) in legacy_blobs {
        assert_eq!(
            fs::read(path_of(&scratch.0.join(folder), PSO)).unwrap(),
            [header(blob).as_slice(), blob].concat()
        );
    }
}

#[test]
fn corrupt_or_refused_blob_is_repaired_once_and_other_scope_stays_warm() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let identity_b = WindowsIdentity { driver: 20, ..A };
    for (identity, blob) in [(A, BLOB_A), (identity_b, BLOB_B)] {
        let store = disk(&scratch.0, identity);
        driver.request(&store, blob, false);
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, blob);
    }

    let a = disk(&scratch.0, A);
    let path = entry(&a);
    let mut broken = fs::read(&path).unwrap();
    broken[HEADER] ^= 1;
    fs::write(&path, broken).unwrap();
    assert!(
        a.on_disk(PSO),
        "prewarm stat still sees a file of the expected size"
    );
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Compiled]); // The failed checksum stopped the driver call.
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);

    let incompatible = b"intact blob the test driver will reject";
    write(a.entries.as_deref().unwrap(), PSO, incompatible, true);
    driver.request(&a, BLOB_A, false);
    driver.assert_calls(&[Call::Rejected(incompatible), Call::Compiled]);
    await_persistence(&a, BLOB_A);
    drop(a);

    let a = disk(&scratch.0, A);
    let b = disk(&scratch.0, identity_b);
    driver.request(&a, BLOB_A, false);
    driver.request(&b, BLOB_B, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A), Call::Accepted(BLOB_B)]);
}

#[test]
fn wine_preserves_existing_blob_paths_and_reads() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let build = "0123456789abcdef";
    for (pix, vkd3d, folder) in [
        (false, None, "blobs"),
        (false, Some(build), "blobs-0123456789abcdef"),
        (true, Some(build), "blobs-pix"),
    ] {
        let legacy = scratch.0.join(folder);
        write(&legacy, PSO, BLOB_A, false);
        let store = Store::new(&scratch.0, Scope::Wine { pix, vkd3d }, CAP);
        assert_eq!(store.entries.as_deref(), Some(legacy.as_path()));
        assert!(driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[]);
        driver.request(&store, BLOB_A, false);
        driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    }
}

fn retained_names(retained: &Retained) -> Vec<&str> {
    retained.order.iter().map(|(name, _)| name.as_str()).collect()
}

/// The ledger matches the map: the same names, and bytes the sum of both.
fn assert_ledger(map: &HashMap<String, Arc<[u8]>>, retained: &Retained) {
    let mut names = retained_names(retained);
    names.sort_unstable();
    let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(names, keys);
    let ledger: u64 = retained.order.iter().map(|(_, len)| *len as u64).sum();
    let held: u64 = map.values().map(|blob| blob.len() as u64).sum();
    assert_eq!(retained.bytes, ledger);
    assert_eq!(retained.bytes, held);
}

fn blob(len: usize) -> Arc<[u8]> {
    vec![0xAB; len].into()
}

#[test]
fn retained_blobs_evict_oldest_first_within_the_cap() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 10);
    retain(&mut map, &mut retained, "b", blob(4), 10);
    assert_eq!(retained_names(&retained), ["a", "b"]);
    assert_eq!(retained.bytes, 8);
    retain(&mut map, &mut retained, "c", blob(4), 10);
    assert_eq!(retained_names(&retained), ["b", "c"]);
    assert!(!map.contains_key("a"));
    assert_ledger(&map, &retained);
    // Exactly at the cap stays.
    retain(&mut map, &mut retained, "d", blob(2), 10);
    assert_eq!(retained_names(&retained), ["b", "c", "d"]);
    assert_eq!(retained.bytes, 10);
    // One that needs two evicted.
    retain(&mut map, &mut retained, "e", blob(7), 10);
    assert_eq!(retained_names(&retained), ["d", "e"]);
    assert_eq!(retained.bytes, 9);
    assert_ledger(&map, &retained);
}

#[test]
fn a_retained_blob_replaced_is_counted_once_and_as_the_newest() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 10);
    retain(&mut map, &mut retained, "b", blob(4), 10);
    let replacement = blob(3);
    retain(&mut map, &mut retained, "a", replacement.clone(), 10);
    assert_eq!(retained_names(&retained), ["b", "a"]);
    assert_eq!(retained.bytes, 7);
    assert!(Arc::ptr_eq(&map["a"], &replacement));
    assert_ledger(&map, &retained);
    // The oldest is now "b", not the replaced "a".
    retain(&mut map, &mut retained, "c", blob(4), 10);
    assert_eq!(retained_names(&retained), ["a", "c"]);
    assert_ledger(&map, &retained);
    // The same name again and again never drifts.
    for len in [1, 5, 2, 6] {
        retain(&mut map, &mut retained, "c", blob(len), 10);
        assert_ledger(&map, &retained);
    }
    assert_eq!(retained_names(&retained), ["a", "c"]);
    assert_eq!(retained.bytes, 9);
}

#[test]
fn a_blob_over_the_cap_is_not_retained_and_drops_the_one_it_replaces() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 10);
    retain(&mut map, &mut retained, "big", blob(11), 10);
    assert_eq!(retained_names(&retained), ["a"]);
    assert!(!map.contains_key("big"));
    // A refused blob's replacement too large: the refused one goes as well.
    retain(&mut map, &mut retained, "a", blob(11), 10);
    assert!(map.is_empty());
    assert_eq!(retained.bytes, 0);
    assert_ledger(&map, &retained);
}

#[test]
fn a_cap_of_zero_retains_nothing() {
    let (mut map, mut retained) = (HashMap::new(), Retained::default());
    retain(&mut map, &mut retained, "a", blob(4), 0);
    retain(&mut map, &mut retained, "empty", blob(0), 0);
    assert!(map.is_empty());
    assert!(retained.order.is_empty());
    assert_eq!(retained.bytes, 0);
}

/// The cap a store is given is the one it keeps to, whatever the
/// environment says (`retained_cap_now` is read only for the run's store):
/// with 0, a store without a folder reuses nothing, and with room, the same
/// store reuses its blob.
#[test]
fn a_process_store_keeps_to_the_cap_it_is_given() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let none = Store::new(&scratch.0, Scope::NativeWindows(None), 0);
    assert!(none.entries.is_none());
    for _ in 0..2 {
        assert!(!driver.request(&none, BLOB_A, true), "nothing retained to pass over for");
        driver.assert_calls(&[Call::Compiled]);
        assert!(!none.on_disk(PSO));
    }
    assert!(none.pending.lock().unwrap().is_empty());

    let room = Store::new(&scratch.0, Scope::NativeWindows(None), BLOB_A.len() as u64);
    assert!(!driver.request(&room, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    assert!(room.on_disk(PSO));
    assert!(driver.request(&room, BLOB_A, true), "retained: passed over");
    assert!(!driver.request(&room, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
}

#[test]
fn retained_cap_reads_megabytes_with_a_default() {
    assert_eq!(retained_cap(None), RETAINED_MB_DEFAULT << 20);
    assert_eq!(retained_cap(Some("not a number")), RETAINED_MB_DEFAULT << 20);
    assert_eq!(retained_cap(Some(" 16 ")), 16 << 20);
    assert_eq!(retained_cap(Some("0")), 0);
    assert_eq!(retained_cap(Some(&u64::MAX.to_string())), u64::MAX);
}

#[test]
fn pipeline_blobs_switch_turns_off_only_on_zero_or_off() {
    assert!(blobs_switch(None));
    assert!(blobs_switch(Some("1")));
    assert!(blobs_switch(Some("")));
    assert!(!blobs_switch(Some("0")));
    assert!(!blobs_switch(Some(" 0 ")));
    assert!(!blobs_switch(Some("OFF")));
}

#[test]
fn disk_index_scans_valid_blobs_ignores_short_and_tracks_writes() {
    let scratch = Scratch::new();
    let dir = scratch.0.join("blobs-index-test");
    let valid_a = "ab0123456789abcdef0123456789abcd";
    let valid_b = "cdfedcba9876543210fedcba98765432";
    let short_name = "efaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    assert_eq!(valid_a.len(), 32);
    assert_eq!(valid_b.len(), 32);
    assert_eq!(short_name.len(), 32);

    // Valid blob >= HEADER+1 on disk before scan.
    write(&dir, valid_a, BLOB_A, false);
    // Truncated / short file (<= HEADER) must be ignored by the scan.
    write_raw(&dir, short_name, &[0u8; HEADER]);

    let index = Arc::new(DiskIndex::scan(&dir));
    assert!(index.contains(&parse_hex_key(valid_a).unwrap()));
    assert!(!index.contains(&parse_hex_key(short_name).unwrap()));
    assert!(!index.contains(&parse_hex_key(valid_b).unwrap()));

    // Indexed write inserts the key; removal drops it.
    write_indexed(&dir, Some(&index), valid_b, BLOB_B, false);
    let key_b = parse_hex_key(valid_b).unwrap();
    assert!(index.contains(&key_b));
    index.remove(&key_b);
    assert!(!index.contains(&key_b));

    // Warming check skips only when warming=true and present in store.
    let store = Store {
        entries: Some(dir),
        index: Some(index),
        pending: Arc::default(),
        retained: Mutex::default(),
        retained_cap: CAP,
    };
    assert!(store.on_disk(valid_a));
    let mut called_when_not_warming = false;
    let (_, passed_false) = unless_on_disk(false, || {
        called_when_not_warming = !store.on_disk(valid_a) || !WARMING.get().0;
    });
    assert!(!passed_false);
    assert!(called_when_not_warming);

    let (_, passed_true) = unless_on_disk(true, || {
        if WARMING.get().0 && store.on_disk(valid_a) {
            WARMING.set((true, true));
        }
    });
    assert!(passed_true);
}

fn write_raw(dir: &Path, name: &str, bytes: &[u8]) {
    let path = path_of(dir, name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

#[test]
fn disk_index_scan_validates_tag_and_declared_payload_length() {
    let scratch = Scratch::new();
    let dir = scratch.0.join("blobs-header-scan-test");
    let valid_key = "100123456789abcdef0123456789abcd";
    let bad_tag_key = "110123456789abcdef0123456789abcd";
    let shorter_decl_key = "120123456789abcdef0123456789abcd";
    let longer_decl_key = "130123456789abcdef0123456789abcd";
    let truncated_key = "140123456789abcdef0123456789abcd";
    let padded_key = "150123456789abcdef0123456789abcd";
    let zero_decl_key = "160123456789abcdef0123456789abcd";
    let overflow_decl_key = "170123456789abcdef0123456789abcd";

    // Valid blob is accepted.
    write(&dir, valid_key, BLOB_A, false);
    let valid_bytes = [header(BLOB_A).as_slice(), BLOB_A].concat();

    // Bad header tag (valid length and payload) must be rejected.
    let mut bad_tag = valid_bytes.clone();
    bad_tag[..8].copy_from_slice(b"BADBLOB1");
    write_raw(&dir, bad_tag_key, &bad_tag);

    // Declared payload length shorter than actual file payload must be rejected.
    let mut shorter_decl = valid_bytes.clone();
    shorter_decl[8..16].copy_from_slice(&((BLOB_A.len() - 1) as u64).to_le_bytes());
    write_raw(&dir, shorter_decl_key, &shorter_decl);

    // Declared payload length longer than actual file payload must be rejected.
    let mut longer_decl = valid_bytes.clone();
    longer_decl[8..16].copy_from_slice(&((BLOB_A.len() + 1) as u64).to_le_bytes());
    write_raw(&dir, longer_decl_key, &longer_decl);

    // File truncated below declared payload length (still > HEADER) must be rejected.
    write_raw(&dir, truncated_key, &valid_bytes[..valid_bytes.len() - 1]);

    // File padded beyond declared payload length must be rejected.
    let mut padded = valid_bytes;
    padded.push(0xAA);
    write_raw(&dir, padded_key, &padded);

    // Zero declared payload length with > HEADER file bytes must be rejected.
    let mut zero_decl = [0u8; HEADER + 1];
    zero_decl[..8].copy_from_slice(TAG);
    write_raw(&dir, zero_decl_key, &zero_decl);

    // Overflowing declared payload length (u64::MAX) must be rejected cleanly.
    let mut overflow_decl = [0u8; HEADER + BLOB_A.len()];
    overflow_decl[..8].copy_from_slice(TAG);
    overflow_decl[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    overflow_decl[HEADER..].copy_from_slice(BLOB_A);
    write_raw(&dir, overflow_decl_key, &overflow_decl);

    let index = Arc::new(DiskIndex::scan(&dir));
    let store = Store {
        entries: Some(dir),
        index: Some(index.clone()),
        pending: Arc::default(),
        retained: Mutex::default(),
        retained_cap: CAP,
    };

    assert!(index.contains(&parse_hex_key(valid_key).unwrap()));
    assert!(store.on_disk(valid_key));

    for rejected in [
        bad_tag_key,
        shorter_decl_key,
        longer_decl_key,
        truncated_key,
        padded_key,
        zero_decl_key,
        overflow_decl_key,
    ] {
        assert!(
            !index.contains(&parse_hex_key(rejected).unwrap()),
            "expected DiskIndex::scan to reject {rejected}"
        );
        assert!(
            !store.on_disk(rejected),
            "expected Store::on_disk to reject {rejected}"
        );
    }
}

#[test]
fn warmup_compiles_and_repairs_blob_with_bad_tag_or_mismatched_length() {
    let mutators: [fn(&mut Vec<u8>); 3] = [
        |bytes| bytes[..8].copy_from_slice(b"BADBLOB1"),
        |bytes| bytes[8..16].copy_from_slice(&((BLOB_A.len() - 1) as u64).to_le_bytes()),
        |bytes| bytes[8..16].copy_from_slice(&((BLOB_A.len() + 1) as u64).to_le_bytes()),
    ];
    for mutate in mutators {
        let scratch = Scratch::new();
        let driver = Driver::default();
        let initial = disk(&scratch.0, A);
        let entries_dir = initial.entries.clone().unwrap();
        drop(initial);

        let mut bogus = [header(BLOB_A).as_slice(), BLOB_A].concat();
        mutate(&mut bogus);
        write_raw(&entries_dir, PSO, &bogus);

        let store = disk(&scratch.0, A);
        assert!(!store.on_disk(PSO));
        assert!(!driver.request(&store, BLOB_A, true));
        driver.assert_calls(&[Call::Compiled]);
        await_persistence(&store, BLOB_A);
        drop(store);

        let repaired = disk(&scratch.0, A);
        assert!(repaired.on_disk(PSO));
        assert!(driver.request(&repaired, BLOB_A, true));
        driver.assert_calls(&[]);
    }
}

#[test]
fn disk_index_treats_corrupt_payload_with_valid_header_as_candidate_until_read_evicts_and_repairs() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let initial = disk(&scratch.0, A);
    let entries_dir = initial.entries.clone().unwrap();
    drop(initial);

    // Valid VICBLOB1 magic tag and matching declared payload length, with
    // corrupted payload bytes so the header's 16-byte BLAKE3 checksum fails.
    let mut corrupt_payload = [header(BLOB_A).as_slice(), BLOB_A].concat();
    corrupt_payload[HEADER] ^= 0xff;
    write_raw(&entries_dir, PSO, &corrupt_payload);

    // Startup scan validates only the 32-byte header/length, so DiskIndex
    // treats the key as candidate-present and warm-up skips initially.
    let store = disk(&scratch.0, A);
    let key = parse_hex_key(PSO).unwrap();
    assert!(store.index.as_ref().unwrap().contains(&key));
    assert!(store.on_disk(PSO));
    let (passed, skipped) = unless_on_disk(true, || pass_over_in(Some(&store), PSO));
    assert!(passed);
    assert!(skipped);
    assert_eq!(take_last_name().as_deref(), Some(PSO));
    assert!(driver.request(&store, BLOB_A, true));
    driver.assert_calls(&[]);

    // Actual read() verifies BLAKE3 and detects the corrupted payload.
    assert!(matches!(read(&store, PSO), Found::Damaged));

    // On Found::Damaged, pipeline_in never feeds corrupted bytes to the driver
    // and evicts the bad key from DiskIndex even if fallback compilation fails.
    let err = pipeline_in(
        Some(&store),
        PSO,
        "graphics",
        |cached| {
            assert!(cached.is_none(), "corrupted payload must never reach driver");
            Err(E_INVALIDARG.into())
        },
        |pso: &Arc<[u8]>| Ok(pso.clone()),
    )
    .unwrap_err();
    assert_eq!(err.code(), E_INVALIDARG);
    assert!(!store.index.as_ref().unwrap().contains(&key));
    assert!(!store.on_disk(PSO));

    // With the bad key evicted, warm-up no longer skips; fallback compiles and
    // repairs the valid blob on disk.
    assert!(!driver.request(&store, BLOB_A, true));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&store, BLOB_A);
    drop(store);

    let repaired = disk(&scratch.0, A);
    assert!(repaired.on_disk(PSO));
    assert!(driver.request(&repaired, BLOB_A, true));
    driver.assert_calls(&[]);
    assert!(!driver.request(&repaired, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
}

/// The only user of [`in_play`] among the tests, so no other test writes
/// these counters.
#[test]
fn in_play_splits_creations_from_their_blob_and_compiled() {
    let scratch = Scratch::new();
    let store = disk(&scratch.0, A);
    let driver = Driver::default();
    let (before_from_blob, before_compiled) = in_play_counts();

    // No entry yet: compiled without one, its blob kept for the next.
    in_play(|| driver.request(&store, BLOB_A, false));
    // The kept blob: created from it.
    in_play(|| driver.request(&store, BLOB_A, false));
    driver.assert_calls(&[Call::Compiled, Call::Accepted(BLOB_A)]);

    let (from_blob, compiled) = in_play_counts();
    assert_eq!(compiled.n, before_compiled.n + 1);
    assert_eq!(from_blob.n, before_from_blob.n + 1);
    assert!(compiled.total_ms >= before_compiled.total_ms);
    assert!(from_blob.total_ms >= before_from_blob.total_ms);

    // Outside `in_play` a creation is not counted.
    driver.request(&store, BLOB_A, false);
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);
    assert_eq!(in_play_counts(), (from_blob, compiled));
}

#[test]
fn warm_manifest_and_disk_index_coordinate_without_scope_leak() {
    use super::super::manifest::{Mode, Warm, verified, warm_decision};

    let scratch = Scratch::new();
    let driver = Driver::default();
    let store = disk(&scratch.0, A);
    assert!(!driver.request(&store, BLOB_A, false));
    driver.assert_calls(&[Call::Compiled]);
    await_persistence(&store, BLOB_A);
    drop(store);

    let bad_tag_key = "110123456789abcdef0123456789abcd";
    let store = disk(&scratch.0, A);
    let mut bad_tag = [header(BLOB_A).as_slice(), BLOB_A].concat();
    bad_tag[..8].copy_from_slice(b"BADBLOB1");
    write_raw(store.entries.as_deref().unwrap(), bad_tag_key, &bad_tag);
    drop(store);

    let store = disk(&scratch.0, A);
    let other_driver = disk(&scratch.0, WindowsIdentity { driver: 20, ..A });
    assert_eq!(warm_decision(Mode::On, true, true, store.on_disk(PSO)), Warm::Skip);
    assert_eq!(
        warm_decision(Mode::On, true, true, other_driver.on_disk(PSO)),
        Warm::Normal
    );
    assert_eq!(
        warm_decision(Mode::On, true, true, store.on_disk(bad_tag_key)),
        Warm::Normal
    );

    assert_eq!(warm_decision(Mode::Verify, true, true, store.on_disk(PSO)), Warm::Verify);
    label("untouched-by-pass-over".to_owned());
    let _ = take_last_name();
    let (passed, skipped) = unless_on_disk(true, || pass_over_in(Some(&store), PSO));
    assert!(passed);
    assert!(skipped);
    let actual = take_last_name();
    assert!(verified("0123456789abcdef0123456789abcdef", PSO, actual.as_deref()));
    assert_eq!(&*label_now(), "untouched-by-pass-over");
}

#[test]
fn store_gates_disk_index_behind_non_wine_and_preserves_unindexed_fallback() {
    let scratch = Scratch::new();
    let driver = Driver::default();
    let valid_dir = Store::open_with_index(&scratch.0, Scope::NativeWindows(Some(A)), CAP, false)
        .entries
        .unwrap();
    let bad_tag_key = "110123456789abcdef0123456789abcd";
    write(&valid_dir, PSO, BLOB_A, false);
    let mut bad_tag = [header(BLOB_A).as_slice(), BLOB_A].concat();
    bad_tag[..8].copy_from_slice(b"BADBLOB1");
    write_raw(&valid_dir, bad_tag_key, &bad_tag);

    assert!(disk_index_enabled(false, &Scope::NativeWindows(Some(A))));
    assert!(!disk_index_enabled(true, &Scope::NativeWindows(Some(A))));
    assert!(!disk_index_enabled(false, &Scope::NativeWindows(None)));
    assert!(!disk_index_enabled(true, &Scope::Wine { pix: false, vkd3d: None }));
    assert!(!disk_index_enabled(false, &Scope::Wine { pix: false, vkd3d: None }));

    // Enabled index path: scans directory into DiskIndex.
    let indexed = Store::open_with_index(&scratch.0, Scope::NativeWindows(Some(A)), CAP, true);
    assert!(indexed.index.is_some());
    assert!(indexed.on_disk(PSO));
    assert!(!indexed.on_disk(bad_tag_key));
    assert!(driver.request(&indexed, BLOB_A, true));
    driver.assert_calls(&[]);
    assert!(!driver.request(&indexed, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);

    // Wine-disabled index path: keeps index = None without scanning, while
    // preserving header-validated on_disk() and read/repair behavior.
    let unindexed = Store::open_with_index(&scratch.0, Scope::NativeWindows(Some(A)), CAP, false);
    assert!(unindexed.index.is_none());
    assert_eq!(unindexed.entries.as_deref(), Some(valid_dir.as_path()));
    assert!(unindexed.on_disk(PSO));
    assert!(!unindexed.on_disk(bad_tag_key));
    assert!(driver.request(&unindexed, BLOB_A, true));
    driver.assert_calls(&[]);
    assert!(!driver.request(&unindexed, BLOB_A, false));
    driver.assert_calls(&[Call::Accepted(BLOB_A)]);

    // Wine scopes also keep index = None via Store::new() without scanning.
    let wine_dir = scratch.0.join("blobs");
    write(&wine_dir, PSO, BLOB_A, false);
    let wine_store = Store::new(&scratch.0, Scope::Wine { pix: false, vkd3d: None }, CAP);
    assert!(wine_store.index.is_none());
    assert!(wine_store.on_disk(PSO));

    // Incomplete native Windows identity (PR #376) never scans or exposes disk entries.
    let memory_only = Store::open_with_index(&scratch.0, Scope::NativeWindows(None), CAP, true);
    assert!(memory_only.entries.is_none());
    assert!(memory_only.index.is_none());
}
