//! The disk part of submitted updates, on one thread of its own, one update
//! after the other in the order they were submitted, so the title's thread
//! that saves goes on at once (vodka v0.7.0: "Write saves on a separate
//! worker so the game can keep rendering during disk writes"; our own code
//! on our save layout). `LARP_SAVE_WORKER=0` writes them on the submitting
//! thread instead, as before.
//!
//! - A submitted update is a snapshot of the title's update handle: the
//!   title may change, close or reuse its handle and its async block's
//!   queue at once.
//! - Its call stays `E_PENDING` until the version is committed (or failed),
//!   then gets that result. The completion routine runs on a thread of its
//!   own, never on the writer, so title code it runs never holds up the
//!   updates behind it.
//! - Every other save call the title makes (open, quota, enumerate, read,
//!   delete) first waits for the updates submitted before it to be on disk
//!   ([`Writes::enter`]): what it reads, counts or deletes includes them.
//! - An exit waits for the updates submitted so far ([`Writes::drain`]).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::modules::xasync::{self, AsyncBlock, Pending};
use super::{NO_ACCESS, Update, caller_thread, log_update, saves_lock};

/// What a submit does once an exit has drained the writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum After {
    /// To the writer still (the console's events: the process may go on).
    Open,
    /// On the submitting thread, as with the writer off (an exit).
    Inline,
    /// Refused, with `E_ABORT` (a fatal stop: the title's state is not saved
    /// any more while the queue drains).
    Refused,
}

/// Why [`Writes::schedule`] did not take an update.
pub(super) enum NotTaken {
    /// Write it on the submitting thread.
    Inline(Arc<Update>),
    /// Fail the call.
    Refused,
}

struct Job {
    update: Arc<Update>,
    call: Pending,
    submitted: Instant,
    /// The submitting thread's time in the call, to the hand-off.
    caller: Duration,
    thread: String,
}

struct State {
    jobs: VecDeque<Job>,
    /// Updates handed to the writer.
    accepted: u64,
    /// Updates whose disk part is over (committed, failed or skipped).
    finished: u64,
    /// The writer thread runs.
    started: bool,
    after: After,
}

pub(super) struct Writes {
    state: Mutex<State>,
    changed: Condvar,
}

impl Writes {
    pub(super) const fn new() -> Writes {
        Writes {
            state: Mutex::new(State {
                jobs: VecDeque::new(),
                accepted: 0,
                finished: 0,
                started: false,
                after: After::Open,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits until every update handed to the writer before this call is on
    /// disk (or failed), then takes the saves lock: what the title's call
    /// `op` reads, lists, counts or deletes includes the updates it
    /// submitted before. A wait is one line in the log.
    pub(super) fn enter(&self, op: &'static str) -> MutexGuard<'static, ()> {
        let state = self.lock();
        let through = state.accepted;
        if state.finished < through {
            let ahead = through - state.finished;
            let began = Instant::now();
            let state = self
                .changed
                .wait_while(state, |s| s.finished < through)
                .unwrap_or_else(|e| e.into_inner());
            drop(state);
            tracing::info!(
                op,
                updates = ahead,
                thread = %caller_thread(),
                waited_ms = super::ms(began.elapsed()),
                "game save: waited for submitted updates"
            );
        } else {
            drop(state);
        }
        saves_lock()
    }

    /// Hands `update` to the writer as `block`'s call (`identity`'s), which
    /// stays pending until its disk part is over. Not taken when an exit
    /// drained the writer, when the writer cannot start, or when the call
    /// cannot begin (its block is in use, its queue terminated): the caller
    /// then writes it on its own thread, as before the writer.
    pub(super) fn schedule(
        &'static self,
        update: Arc<Update>,
        block: *mut AsyncBlock,
        identity: *const c_void,
        submitted: Instant,
    ) -> Result<(), NotTaken> {
        let thread = caller_thread();
        let mut state = self.lock();
        match state.after {
            After::Open => {}
            After::Inline => return Err(NotTaken::Inline(update)),
            After::Refused => return Err(NotTaken::Refused),
        }
        if !state.started {
            let spawned = std::thread::Builder::new()
                .name("xgamesave: writer".into())
                .spawn(move || self.work());
            if let Err(e) = spawned {
                tracing::warn!(%e, "game save: no writer thread; updates are written on the title's thread");
                return Err(NotTaken::Inline(update));
            }
            state.started = true;
        }
        // Begun under the lock: no exit drains between the call's start and
        // its update's place in the queue. Our own provider runs, no title
        // code.
        let call = match xasync::pending(block, identity) {
            Ok(call) => call,
            Err(_) => return Err(NotTaken::Inline(update)),
        };
        state.accepted += 1;
        let caller = submitted.elapsed();
        state.jobs.push_back(Job { update, call, submitted, caller, thread });
        drop(state);
        self.changed.notify_all();
        Ok(())
    }

    /// The writer: each update's disk part in turn. Its result is published
    /// after the update counts as finished, so a call the completion makes
    /// at once does not wait for it; the completion routine runs on a thread
    /// of its own.
    fn work(&'static self) {
        larp_tracy::thread_name("xgamesave: writer");
        loop {
            let job = {
                let state = self.lock();
                let mut state = self
                    .changed
                    .wait_while(state, |s| s.jobs.is_empty())
                    .unwrap_or_else(|e| e.into_inner());
                state.jobs.pop_front().expect("waited for a job")
            };
            let Job { update, call, submitted, caller, thread } = job;
            let written = update.written();
            let saves = saves_lock();
            let began = Instant::now();
            // A call canceled before its turn (asked under the lock, the last
            // moment before the disk part) is not written: its status,
            // `E_ABORT`, then says what is on disk. One canceled later is
            // written all the same.
            let canceled = call.ended();
            let (hr, disk) = if canceled {
                (xasync::E_ABORT, Duration::ZERO)
            } else {
                let applied = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| update.apply()));
                let disk = began.elapsed();
                let hr = applied.unwrap_or_else(|_| {
                    tracing::error!("game save: an update's disk part panicked; reported as failed");
                    NO_ACCESS
                });
                (hr, disk)
            };
            drop(saves);
            // The snapshot goes: a title still holding the handle writes to
            // it again without a copy.
            drop(update);
            self.lock().finished += 1;
            self.changed.notify_all();
            let delivery = call.publish(hr);
            if delivery.has_routine() {
                let spawned = std::thread::Builder::new()
                    .name("xgamesave: completion".into())
                    .spawn(move || {
                        larp_tracy::thread_name("xgamesave: completion");
                        // The title's completion routine runs here.
                        crate::modules::placement::title_thread();
                        delivery.deliver();
                    });
                if let Err(e) = spawned {
                    tracing::warn!(%e, "game save: no completion thread; the routine is lost");
                }
            } else {
                delivery.deliver();
            }
            if canceled {
                tracing::info!(thread = %thread, "game save: update canceled before its turn, not written");
            } else {
                log_update(true, &thread, caller, began - submitted, disk, written, hr);
            }
        }
    }

    /// Waits up to `grace` for every update handed to the writer so far to
    /// be on disk; from now on a submit does as `after` says (the later of
    /// two exits wins). True when nothing is left. One line in the log
    /// when there was something to wait for.
    pub(super) fn drain(&self, why: &'static str, grace: Duration, after: After) -> bool {
        let mut state = self.lock();
        state.after = state.after.max(after);
        let through = state.accepted;
        let ahead = through - state.finished;
        if ahead == 0 {
            return true;
        }
        let began = Instant::now();
        let (state, _) = self
            .changed
            .wait_timeout_while(state, grace, |s| s.finished < through)
            .unwrap_or_else(|e| e.into_inner());
        let left = through.saturating_sub(state.finished);
        drop(state);
        let waited_ms = super::ms(began.elapsed());
        if left == 0 {
            tracing::info!(why, updates = ahead, waited_ms, "game save: submitted updates written before the end");
        } else {
            tracing::warn!(why, updates = ahead, left, waited_ms, "game save: the process ends before every submitted update is written");
        }
        left == 0
    }

    #[cfg(test)]
    pub(super) fn counts(&self) -> (u64, u64) {
        let state = self.lock();
        (state.accepted, state.finished)
    }
}
