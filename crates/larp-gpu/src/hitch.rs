//! One line for each long frame, with what its time went on.
//!
//! The times between presents are logged every five seconds as a median, a
//! 99th percentile and the longest: a freeze shows there with no cause. Here
//! the counters that tell the causes apart are read at each present, and a
//! frame of `LARP_HITCH_LOG_MS` or more (120 by default; 0: never) is said
//! with their change over it:
//!
//! - the time threads stood for a pipeline (`crate::pipeline::blocked`);
//! - the presenting thread's own processor time: near the frame's length it
//!   computed, near none it waited;
//! - the process's processor time, in cores: near none, everything waited
//!   for something outside (the card, the disk, the system);
//! - what the process read from files, and how many pages the whole system
//!   read back from disk (memory paged out, files mapped);
//! - the memory new to it: heaps of placed buffers that threads which asked
//!   for a buffer made or waited for (`crate::heaps`) and streamed memory committed
//!   (`crate::pager`), which the system finds and zeroes;
//! - what our threads waited for while it lasted, from `crate::stall`'s
//!   slots, as the watching thread saw them ([`look`]).
//!
//! A present costs some microseconds of queries. Runtime only: nothing of
//! it reaches a pipeline.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Frames said at most before only each power of two is.
const SAID_MOST: u64 = 400;

/// What [`presented`] reads at each present.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Counters {
    /// The presenting thread and its processor time, in microseconds.
    thread: u32,
    thread_us: u64,
    /// The process's processor time, in microseconds.
    process_us: u64,
    /// Bytes the process read from files and devices.
    read: u64,
    /// Pages the system read from disk for page faults.
    paged_in: u32,
    /// Page faults of the process, those served from memory included.
    faults: u32,
    /// Microseconds and number of the waits for pipelines.
    pipeline_us: u64,
    pipelines: u64,
    /// Microseconds takers spent making heaps, and how many they made.
    heap_us: u64,
    heaps: u64,
    /// Bytes of streamed memory committed.
    streamed: u64,
}

/// What changed from `before` to `now`, as the line says it; the presenting
/// thread's time only where both were read on one thread.
fn changes(before: &Counters, now: &Counters, ms: f64) -> String {
    let own = if before.thread == now.thread {
        format!("{:.0} ms", now.thread_us.saturating_sub(before.thread_us) as f64 / 1e3)
    } else {
        "unknown (another than before)".to_owned()
    };
    format!(
        "waited {:.0} ms for pipelines ({} waits); processor time: presenting thread {own}, process {:.1} cores; \
         {:.1} MB read, {} pages read back by the system, {} page faults; {} takes waited for a heap of placed buffers, {:.0} ms, {:.1} MB of \
         streamed memory committed",
        now.pipeline_us.saturating_sub(before.pipeline_us) as f64 / 1e3,
        now.pipelines.saturating_sub(before.pipelines),
        now.process_us.saturating_sub(before.process_us) as f64 / 1e3 / ms.max(0.001),
        now.read.saturating_sub(before.read) as f64 / 1e6,
        now.paged_in.wrapping_sub(before.paged_in),
        now.faults.wrapping_sub(before.faults),
        now.heaps.saturating_sub(before.heaps),
        now.heap_us.saturating_sub(before.heap_us) as f64 / 1e3,
        now.streamed.saturating_sub(before.streamed) as f64 / 1e6,
    )
}

/// `LARP_HITCH_LOG_MS`: 120 when unset or not a number.
fn parse_log_ms(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(120)
}

fn log_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| parse_log_ms(std::env::var("LARP_HITCH_LOG_MS").ok().as_deref()))
}

/// When the last present was counted (`crate::host::now_ms`, never 0 then).
static PRESENTED_MS: AtomicU64 = AtomicU64::new(0);

/// What the watching thread saw during the frame under way: the present it
/// follows, and what it saw first and last.
static SEEN: Mutex<(u64, String, String)> = Mutex::new((0, String::new(), String::new()));

/// A time of the system's (100 ns units), in microseconds.
fn micros(t: windows_sys::Win32::Foundation::FILETIME) -> u64 {
    ((u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)) / 10
}

/// Pages the system has read from disk since its start (`PageReadCount` of
/// `SystemPerformanceInformation`); 0 if it cannot be read.
fn system_paged_in() -> u32 {
    const SYSTEM_PERFORMANCE_INFORMATION: u32 = 2;
    /// `IdleProcessTime` and three transfer counts (8 bytes each), then
    /// counts of 4: `PageReadCount` is the thirteenth.
    const PAGE_READ_COUNT: usize = 32 + 12 * 4;
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQuerySystemInformation(class: u32, info: *mut std::ffi::c_void, length: u32, returned: *mut u32) -> i32;
    }
    let mut buffer = [0u64; 128];
    let mut returned = 0u32;
    // SAFETY: the buffer and its length describe writable memory.
    let status = unsafe {
        NtQuerySystemInformation(
            SYSTEM_PERFORMANCE_INFORMATION,
            buffer.as_mut_ptr().cast(),
            size_of_val(&buffer) as u32,
            &mut returned,
        )
    };
    if status < 0 || (returned as usize) < PAGE_READ_COUNT + 4 {
        return 0;
    }
    (buffer[PAGE_READ_COUNT / 8] >> (PAGE_READ_COUNT % 8 * 8)) as u32
}

fn counters() -> Counters {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, GetProcessIoCounters, GetProcessTimes, GetThreadTimes,
        IO_COUNTERS,
    };
    let none = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut a, mut b, mut kernel, mut user) = (none, none, none, none);
    let mut c = Counters::default();
    // SAFETY: queries about this thread and this process into locals, each
    // given its own size where it asks for one.
    unsafe {
        c.thread = GetCurrentThreadId();
        if GetThreadTimes(GetCurrentThread(), &mut a, &mut b, &mut kernel, &mut user) != 0 {
            c.thread_us = micros(kernel) + micros(user);
        }
        if GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut kernel, &mut user) != 0 {
            c.process_us = micros(kernel) + micros(user);
        }
        let mut io: IO_COUNTERS = std::mem::zeroed();
        if GetProcessIoCounters(GetCurrentProcess(), &mut io) != 0 {
            c.read = io.ReadTransferCount;
        }
        let mut memory: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        memory.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut memory, memory.cb) != 0 {
            c.faults = memory.PageFaultCount;
        }
    }
    c.paged_in = system_paged_in();
    (c.pipeline_us, c.pipelines) = crate::pipeline::blocked();
    (c.heap_us, c.heaps) = crate::heaps::waited();
    c.streamed = crate::pager::NEW.load(Relaxed);
    c
}

/// The title presented a frame, `ms` after the one before (none: the
/// first). On the presenting thread.
pub(crate) fn presented(ms: Option<f64>) {
    if log_ms() == 0 {
        return;
    }
    static LAST: Mutex<Option<Counters>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    let now = counters();
    let before = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now);
    let began = PRESENTED_MS.swap(crate::host::now_ms().max(1), Relaxed);
    let (Some(before), Some(ms)) = (before, ms) else { return };
    if ms < log_ms() as f64 || crate::pipeline::in_startup() {
        return;
    }
    let nth = SAID.fetch_add(1, Relaxed) + 1;
    if nth > SAID_MOST && !nth.is_power_of_two() {
        return;
    }
    let seen = {
        let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 == began { format!("; first {}; last {}", seen.1, seen.2) } else { String::new() }
    };
    tracing::info!(
        "long frame {nth}: {ms:.0} ms (frame {}): {}{seen}",
        crate::frame::current(),
        changes(&before, &now, ms)
    );
}

/// The watching thread's look, every 100 ms: while a present is late, what
/// our threads wait for.
pub(crate) fn look() {
    let (limit, began) = (log_ms(), PRESENTED_MS.load(Relaxed));
    if limit == 0 || began == 0 {
        return;
    }
    let late = crate::host::now_ms().saturating_sub(began);
    // A frame stopped for long is the stall report's.
    if late < limit.min(80) || late > 20_000 {
        return;
    }
    static LOOKED: Mutex<Option<Instant>> = Mutex::new(None);
    {
        // Once each 80 ms though the watcher may look more often.
        let mut looked = LOOKED.lock().unwrap_or_else(|e| e.into_inner());
        if looked.is_some_and(|at| at.elapsed().as_millis() < 80) {
            return;
        }
        *looked = Some(Instant::now());
    }
    let text = format!("at {late} ms: {}", crate::stall::waits_now());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.0 != began {
        (seen.0, seen.1) = (began, text.clone());
    }
    seen.2 = text;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_ms_defaults_and_turns_off() {
        assert_eq!(parse_log_ms(None), 120);
        assert_eq!(parse_log_ms(Some(" 250 ")), 250);
        assert_eq!(parse_log_ms(Some("0")), 0);
        assert_eq!(parse_log_ms(Some("soon")), 120);
    }

    #[test]
    fn changes_are_over_the_frame() {
        let before =
            Counters { thread: 7, thread_us: 10_000, process_us: 1_000, paged_in: u32::MAX, ..Default::default() };
        let now = Counters {
            thread: 7,
            thread_us: 13_000,
            process_us: 1_001_000,
            read: 5_000_000,
            paged_in: 9,
            faults: 4,
            pipeline_us: 480_000,
            pipelines: 2,
            heap_us: 95_000,
            heaps: 1,
            streamed: 7_000_000,
        };
        let text = changes(&before, &now, 500.0);
        for part in [
            "waited 480 ms for pipelines (2 waits)",
            "presenting thread 3 ms",
            "process 2.0 cores",
            "5.0 MB read",
            "10 pages",
            "1 takes waited for a heap of placed buffers, 95 ms, 7.0 MB of streamed memory",
        ] {
            assert!(text.contains(part), "{part} in {text}");
        }
        let other = Counters { thread: 8, ..now };
        assert!(changes(&before, &other, 500.0).contains("presenting thread unknown"));
    }

    /// The fields are where the query is read: this process has faulted and
    /// the system has read pages since its start.
    #[test]
    fn counters_read_something() {
        let c = counters();
        assert_ne!(c.thread, 0);
        assert!(c.faults > 0 && c.paged_in > 0, "{c:?}");
    }
}
