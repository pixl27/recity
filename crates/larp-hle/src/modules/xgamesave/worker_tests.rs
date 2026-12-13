//! Updates written on the writer thread ([`writer`]): order, reads after a
//! submit, failures, cancel, exits, the queue's termination, and the
//! switch that writes them on the submitting thread.
//!
//! The writer is held up by holding the saves lock, which it takes for each
//! update's disk part: as a slow disk would.

use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use super::log_tests::{block, scratch};
use super::*;
use xasync::{
    E_ABORT, E_PENDING, XAsyncCancel, XAsyncGetStatus, XTaskQueueCloseHandle, XTaskQueueCreate,
    XTaskQueueTerminate,
};

const TIMEOUT: Duration = Duration::from_secs(20);

fn slot(root: &Path) -> Container {
    Provider { root: root.into() }.container("slot")
}

fn update(slot: &Container, blobs: &[(&str, &[u8])]) -> Arc<Update> {
    Arc::new(Update {
        name: slot.name.clone(),
        dir: slot.dir.clone(),
        display: None,
        changes: blobs.iter().map(|(n, d)| (n.to_string(), Some(d.to_vec()))).collect(),
    })
}

fn text(blobs: Vec<(String, Vec<u8>)>) -> Vec<(String, String)> {
    blobs.into_iter().map(|(n, d)| (n, String::from_utf8(d).unwrap())).collect()
}

fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

/// The committed version's folder name (`v<N>`).
fn version(slot: &Container) -> String {
    let v = current_named(&slot.dir, &slot.name).unwrap().expect("a version");
    v.dir.file_name().unwrap().to_string_lossy().into_owned()
}

fn now() -> Instant {
    Instant::now()
}

/// A writer of its own, for tests that end its admission.
fn own_writes() -> &'static Writes {
    Box::leak(Box::new(Writes::new()))
}

/// Two updates to one container, held up behind the saves lock, are both
/// pending, and nothing of them is on disk; once free, the second is
/// written over the first (it keeps the first's `kept`, and its `value`
/// wins), and when its result is out the first's is too.
#[test]
fn two_updates_to_one_container_are_written_in_the_order_submitted() {
    let root = scratch("order");
    let slot = slot(&root);
    let (mut b0, mut b1, mut b2) = (block(), block(), block());
    assert_eq!(submit(update(&slot, &[("value", b"old")]), &mut b0, now(), false, &WRITES), S_OK);

    let held = saves_lock();
    let first = update(&slot, &[("value", b"first"), ("kept", b"abc")]);
    let second = update(&slot, &[("value", b"second")]);
    let submitted = (
        submit(first, &mut b1, now(), true, &WRITES),
        submit(second, &mut b2, now(), true, &WRITES),
    );
    let pending = (XAsyncGetStatus(&mut b1, false), XAsyncGetStatus(&mut b2, false));
    let on_disk = current_named(&slot.dir, "slot").unwrap().map(|v| v.blobs);
    drop(held);

    let second_done = XAsyncGetStatus(&mut b2, true);
    let first_then = XAsyncGetStatus(&mut b1, false);
    let blobs = read(&slot, None).map(text);
    let version = version(&slot);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(submitted, (S_OK, S_OK));
    assert_eq!(pending, (E_PENDING, E_PENDING));
    assert_eq!(on_disk, Some(vec!["value".to_owned()]));
    assert_eq!((first_then, second_done), (S_OK, S_OK));
    assert_eq!(blobs, Ok(pairs(&[("kept", "abc"), ("value", "second")])));
    // old, first, second: three commits.
    assert_eq!(version, "v3");
}

/// A read right after a submit sees the submitted update, though the writer
/// had not written it when the read began.
#[test]
fn a_read_after_a_submitted_update_sees_it() {
    let root = scratch("read-after");
    let slot = slot(&root);
    let (mut b0, mut b1) = (block(), block());
    assert_eq!(submit(update(&slot, &[("value", b"old")]), &mut b0, now(), false, &WRITES), S_OK);

    let held = saves_lock();
    let submitted = submit(update(&slot, &[("value", b"new")]), &mut b1, now(), true, &WRITES);
    let pending = XAsyncGetStatus(&mut b1, false);
    // Another thread's read waits; this thread's, once the lock is free,
    // goes first to the lock unless it waits for the writer.
    let other = slot.dir.clone();
    let (sent, got) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        let r = read(&Container { name: "slot".into(), dir: other }, None).map(text);
        let _ = sent.send(());
        r
    });
    std::thread::sleep(Duration::from_millis(200));
    let early = got.try_recv().is_ok();
    drop(held);
    let mine = read(&slot, None).map(text);
    let theirs = reader.join().unwrap();
    let status = XAsyncGetStatus(&mut b1, true);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!((submitted, pending), (S_OK, E_PENDING));
    assert!(!early);
    assert_eq!(mine, Ok(pairs(&[("value", "new")])));
    assert_eq!(theirs, Ok(pairs(&[("value", "new")])));
    assert_eq!(status, S_OK);
}

/// An update whose disk part fails reports the failure as its call's
/// result, and the previous version stays whole: the next version's
/// staging folder cannot be cleared (a file in it is held open with no
/// sharing). An update the checks refuse (more than 16 MiB) reports theirs.
#[cfg(windows)]
#[test]
fn a_failed_update_reports_its_error_and_keeps_the_previous_version() {
    use std::os::windows::fs::OpenOptionsExt as _;
    let root = scratch("fail");
    let slot = slot(&root);
    let (mut b0, mut b1, mut b2) = (block(), block(), block());
    assert_eq!(submit(update(&slot, &[("value", b"old")]), &mut b0, now(), false, &WRITES), S_OK);

    let staged = slot.dir.join("v2.new");
    std::fs::create_dir(&staged).unwrap();
    std::fs::write(staged.join("x"), b"x").unwrap();
    let failed = {
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(staged.join("x"));
        let _held = held.unwrap();
        assert_eq!(submit(update(&slot, &[("value", b"new")]), &mut b1, now(), true, &WRITES), S_OK);
        XAsyncGetStatus(&mut b1, true)
    };
    let after_failure = read(&slot, None).map(text);
    let nine = vec![7_u8; 9 << 20];
    let big = update(&slot, &[("one", &nine), ("two", &nine)]);
    assert_eq!(submit(big, &mut b2, now(), true, &WRITES), S_OK);
    let too_big = XAsyncGetStatus(&mut b2, true);
    let after_too_big = read(&slot, None).map(text);
    let version = version(&slot);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(failed, NO_ACCESS);
    assert_eq!(after_failure, Ok(pairs(&[("value", "old")])));
    assert_eq!(too_big, UPDATE_TOO_BIG);
    assert_eq!(after_too_big, Ok(pairs(&[("value", "old")])));
    assert_eq!(version, "v1");
}

/// An update canceled before its turn fails at once with `E_ABORT` and is
/// not written; its block is free for a new update, which the stale one
/// does not complete.
#[test]
fn an_update_canceled_before_its_turn_is_not_written() {
    let root = scratch("cancel");
    let slot = slot(&root);
    let (mut b0, mut b1) = (block(), block());
    assert_eq!(submit(update(&slot, &[("value", b"old")]), &mut b0, now(), false, &WRITES), S_OK);

    let held = saves_lock();
    let first = submit(update(&slot, &[("value", b"canceled")]), &mut b1, now(), true, &WRITES);
    XAsyncCancel(&mut b1);
    let canceled = XAsyncGetStatus(&mut b1, false);
    let again = submit(update(&slot, &[("value", b"new")]), &mut b1, now(), true, &WRITES);
    let pending = XAsyncGetStatus(&mut b1, false);
    drop(held);
    let done = XAsyncGetStatus(&mut b1, true);
    let blobs = read(&slot, None).map(text);
    let version = version(&slot);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!((first, canceled), (S_OK, E_ABORT));
    assert_eq!((again, pending, done), (S_OK, E_PENDING, S_OK));
    assert_eq!(blobs, Ok(pairs(&[("value", "new")])));
    // old, new: the canceled update made no version.
    assert_eq!(version, "v2");
}

/// The title changes its update handle, then closes it, while its submitted
/// update waits: what was submitted is written.
#[test]
fn a_submitted_update_is_written_as_it_was_submitted() {
    let root = scratch("snapshot");
    let slot = slot(&root);
    let mut b1 = block();
    let mut handle: *mut Arc<Update> = null_mut();
    assert_eq!(create_update(null(), &slot, c"Slot".as_ptr(), &mut handle), S_OK);
    assert_eq!(write_blob(null(), handle, c"value".as_ptr(), b"submitted".as_ptr(), 9), S_OK);

    let held = saves_lock();
    // As `submit_async` does.
    // SAFETY: the handle just made.
    let submitted = submit(Arc::clone(unsafe { &*handle }), &mut b1, now(), true, &WRITES);
    assert_eq!(write_blob(null(), handle, c"value".as_ptr(), b"later".as_ptr(), 5), S_OK);
    assert_eq!(write_blob(null(), handle, c"extra".as_ptr(), b"x".as_ptr(), 1), S_OK);
    close_update(null(), handle);
    drop(held);
    let done = XAsyncGetStatus(&mut b1, true);
    let blobs = read(&slot, None).map(text);
    let display = current_named(&slot.dir, "slot").unwrap().map(|v| v.display);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!((submitted, done), (S_OK, S_OK));
    assert_eq!(blobs, Ok(pairs(&[("value", "submitted")])));
    assert_eq!(display.as_deref(), Some("Slot"));
}

struct Routine {
    slot: Container,
    sent: Mutex<mpsc::Sender<(bool, Result<Vec<(String, String)>, HRESULT>)>>,
}

/// The completion routine runs off the writer thread, so a save call it
/// makes waits for the updates behind its own without holding them up: the
/// first update's routine (an immediate completion port) reads the
/// container and sees the second update, submitted before the read.
#[test]
fn a_completion_routine_can_read_while_later_updates_wait() {
    extern "system" fn completed(block: *mut AsyncBlock) {
        // SAFETY: the test's context outlives the call.
        let routine = unsafe { &*(*block).context.cast::<Routine>() };
        let on_writer = std::thread::current().name() == Some("xgamesave: writer");
        let read = read(&routine.slot, None).map(text);
        let _ = routine.sent.lock().unwrap().send((on_writer, read));
    }
    let root = scratch("routine");
    let (sent, got) = mpsc::channel();
    let routine = Routine { slot: slot(&root), sent: Mutex::new(sent) };
    let mut queue = null();
    // Work on the thread pool, completions on the thread that completes.
    assert_eq!(XTaskQueueCreate(1, 3, &mut queue), S_OK);
    let (mut b1, mut b2) = (block(), block());
    b1.queue = queue;
    b1.callback = Some(completed);
    b1.context = (&raw const routine).cast_mut().cast();

    let held = saves_lock();
    let first = submit(update(&routine.slot, &[("value", b"first")]), &mut b1, now(), true, &WRITES);
    let second = submit(update(&routine.slot, &[("value", b"second")]), &mut b2, now(), true, &WRITES);
    drop(held);
    let seen = got.recv_timeout(TIMEOUT);
    let done = (XAsyncGetStatus(&mut b1, true), XAsyncGetStatus(&mut b2, true));
    XTaskQueueCloseHandle(queue);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!((first, second), (S_OK, S_OK));
    assert_eq!(seen, Ok((false, Ok(pairs(&[("value", "second")])))));
    assert_eq!(done, (S_OK, S_OK));
}

static ROUTINE_RAN: AtomicBool = AtomicBool::new(false);

/// Terminating the block's queue, waiting, waits for a pending update's
/// completion routine (run at once, the queue being terminated): the title
/// may free the block when the termination returns.
#[test]
fn terminating_the_queue_waits_for_a_pending_update() {
    extern "system" fn completed(_: *mut AsyncBlock) {
        std::thread::sleep(Duration::from_millis(50));
        ROUTINE_RAN.store(true, Ordering::SeqCst);
    }
    let root = scratch("terminate");
    let slot = slot(&root);
    let mut queue = null();
    assert_eq!(XTaskQueueCreate(1, 1, &mut queue), S_OK);
    let mut b1 = block();
    b1.queue = queue;
    b1.callback = Some(completed);

    let held = saves_lock();
    let submitted = submit(update(&slot, &[("value", b"v")]), &mut b1, now(), true, &WRITES);
    let handle = queue as usize;
    let (sent, got) = mpsc::channel();
    let terminating = std::thread::spawn(move || {
        let hr = XTaskQueueTerminate(handle as *const xasync::Queue, true, null_mut(), None);
        let _ = sent.send(());
        (hr, ROUTINE_RAN.load(Ordering::SeqCst))
    });
    std::thread::sleep(Duration::from_millis(200));
    let early = got.try_recv().is_ok();
    drop(held);
    let (terminated, ran) = terminating.join().unwrap();
    let status = XAsyncGetStatus(&mut b1, false);
    XTaskQueueCloseHandle(queue);
    let blobs = read(&slot, None).map(text);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(submitted, S_OK);
    assert!(!early);
    assert_eq!((terminated, ran, status), (S_OK, true, S_OK));
    assert_eq!(blobs, Ok(pairs(&[("value", "v")])));
}

/// An exit waits for the updates submitted so far: when it returns, they
/// are on disk.
#[test]
fn an_exit_waits_for_the_submitted_updates() {
    let root = scratch("drain");
    let slot = slot(&root);
    let mut b1 = block();
    let held = saves_lock();
    let submitted = submit(update(&slot, &[("value", b"last")]), &mut b1, now(), true, &WRITES);
    let dir = slot.dir.clone();
    let (sent, got) = mpsc::channel();
    let exiting = std::thread::spawn(move || {
        let all = WRITES.drain("test", TIMEOUT, After::Open);
        let on_disk = current_named(&dir, "slot").unwrap().map(|v| v.blobs);
        let _ = sent.send(());
        (all, on_disk)
    });
    std::thread::sleep(Duration::from_millis(200));
    let early = got.try_recv().is_ok();
    drop(held);
    let (all, on_disk) = exiting.join().unwrap();
    let status = XAsyncGetStatus(&mut b1, true);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(submitted, S_OK);
    assert!(!early);
    assert!(all);
    assert_eq!(on_disk, Some(vec!["value".to_owned()]));
    assert_eq!(status, S_OK);
}

/// An exit that cannot wait longer says so; after it, an update is written
/// on the submitting thread (after the one still queued); after a fatal
/// stop, one is refused, and a later exit does not open admission again.
#[test]
fn after_an_exit_updates_are_written_inline_and_after_a_stop_refused() {
    let root = scratch("seal");
    let slot = slot(&root);
    let writes = own_writes();
    let (mut b1, mut b2, mut b3) = (block(), block(), block());

    let held = saves_lock();
    let queued = submit(update(&slot, &[("value", b"queued")]), &mut b1, now(), true, writes);
    let all = writes.drain("test", Duration::from_millis(100), After::Inline);
    drop(held);
    let inline = submit(update(&slot, &[("value", b"inline")]), &mut b2, now(), true, writes);
    let inline_status = XAsyncGetStatus(&mut b2, false);
    let counts = writes.counts();
    let queued_status = XAsyncGetStatus(&mut b1, true);
    let blobs = read(&slot, None).map(text);

    writes.drain("test", Duration::ZERO, After::Refused);
    writes.drain("test", Duration::ZERO, After::Inline);
    let refused = submit(update(&slot, &[("value", b"refused")]), &mut b3, now(), true, writes);
    let refused_status = XAsyncGetStatus(&mut b3, false);
    let after = read(&slot, None).map(text);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!(queued, S_OK);
    assert!(!all);
    assert_eq!((inline, inline_status), (S_OK, S_OK));
    assert_eq!(counts, (1, 1));
    assert_eq!(queued_status, S_OK);
    assert_eq!(blobs, Ok(pairs(&[("value", "inline")])));
    assert_eq!((refused, refused_status), (S_OK, E_ABORT));
    assert_eq!(after, Ok(pairs(&[("value", "inline")])));
}

/// `LARP_SAVE_WORKER=0` (or another off word) writes an update on the
/// submitting thread: on disk, with its result, when the call returns, and
/// nothing goes to the writer. With the worker on, the same call goes to
/// the writer.
#[test]
fn with_the_worker_off_an_update_is_on_disk_when_the_call_returns() {
    for (value, on) in [
        (None, true),
        (Some("1"), true),
        (Some("on"), true),
        (Some("0"), false),
        (Some(" Off "), false),
        (Some("no"), false),
        (Some("false"), false),
    ] {
        assert_eq!(worker_switch(value), on, "{value:?}");
    }
    let root = scratch("switch");
    let slot = slot(&root);
    let writes = own_writes();
    let (mut b1, mut b2) = (block(), block());
    let off = submit(update(&slot, &[("value", b"inline")]), &mut b1, now(), false, writes);
    let off_status = XAsyncGetStatus(&mut b1, false);
    let on_disk = current_named(&slot.dir, "slot").unwrap().map(|v| v.blobs);
    let off_counts = writes.counts();

    let held = saves_lock();
    let on = submit(update(&slot, &[("value", b"writer")]), &mut b2, now(), true, writes);
    let on_status = XAsyncGetStatus(&mut b2, false);
    let on_counts = writes.counts();
    drop(held);
    let on_done = XAsyncGetStatus(&mut b2, true);
    let blobs = read(&slot, None).map(text);
    let _ = std::fs::remove_dir_all(&root);

    assert_eq!((off, off_status), (S_OK, S_OK));
    assert_eq!(on_disk, Some(vec!["value".to_owned()]));
    assert_eq!(off_counts, (0, 0));
    assert_eq!((on, on_status, on_done), (S_OK, E_PENDING, S_OK));
    assert_eq!(on_counts.0, 1);
    assert_eq!(blobs, Ok(pairs(&[("value", "writer")])));
}
