//! Barriers recorded on the host lists, counted per frame
//! (`LARP_BARRIER_STATS=1`), and a diagnostic arm that leaves out the
//! title's shader-to-shader buffer barriers (`LARP_BARRIER_SKIP=shading`).
//! Both are off by default.
//!
//! The skip is a measurement, not a setting: it gives the upper bound of
//! what those barriers cost the card. Work the title ordered with them can
//! then race (wrong pixels, a frame's culling or lighting read half
//! written). Barriers that order execute-indirect, copies, graphics stages
//! or everything are kept, and so is every texture barrier.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::barriers::Global;

/// What is counted.
#[derive(Clone, Copy)]
pub(crate) enum K {
    /// Title barrier calls recorded to the host (one `Barrier` call each).
    TitleCalls,
    /// The title's global barriers by kind ([`crate::barriers::kind`]).
    Shading,
    Indirect,
    Copy,
    All,
    Other,
    /// The title's texture barriers.
    Textures,
    /// Shader-to-shader globals left out (`LARP_BARRIER_SKIP=shading`).
    Skipped,
    /// The title's wait for earlier work (sync 0x420): a full barrier.
    SyncWaits,
    /// The UAV barrier on everything that stands for a legacy barrier of a
    /// title buffer.
    LegacyUav,
    /// The layer's own waits (`crate::barriers::wait`).
    LayerWaits,
    /// Constants copied on the card behind a global barrier before a copy
    /// (`HostList::card_constants_at`): barrier, two transitions, a copy.
    CardConstants,
    Dispatches,
    /// Dispatches with a barrier recorded on the thread since its last
    /// draw or dispatch.
    DispatchesBehind,
    Draws,
    DrawsBehind,
}

const N: usize = 16;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// The title's global barriers by their four values, while counting.
static PAIRS: Mutex<Vec<(Global, u64)>> = Mutex::new(Vec::new());

/// (counting, skipping shader-to-shader globals), read once.
fn flags() -> (bool, bool) {
    static FLAGS: OnceLock<(bool, bool)> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        let set = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase());
        let stats = set("LARP_BARRIER_STATS").is_some_and(|v| !matches!(v.as_str(), "" | "0" | "off"));
        let skip = set("LARP_BARRIER_SKIP").is_some_and(|v| v == "shading");
        if stats || skip {
            tracing::info!(stats, skip_shading = skip, "barriers: counted per frame (LARP_BARRIER_STATS); the title's shader-to-shader buffer barriers left out (LARP_BARRIER_SKIP=shading, a measurement: work may race)");
        }
        (stats || skip, skip)
    })
}

pub(crate) fn on() -> bool {
    flags().0
}

pub(crate) fn skip_shading() -> bool {
    flags().1
}

thread_local! {
    static BEHIND: Cell<bool> = const { Cell::new(false) };
}

fn add(k: K, n: u64) {
    COUNTS[k as usize].fetch_add(n, Ordering::Relaxed);
}

/// `n` barriers of kind `k` recorded on this thread's list.
pub(crate) fn barrier(k: K, n: u64) {
    if !on() || n == 0 {
        return;
    }
    add(k, n);
    BEHIND.set(true);
}

/// A title global barrier of kind `k` (also counted by its values).
pub(crate) fn title_global(k: K, g: &Global) {
    if !on() {
        return;
    }
    barrier(k, 1);
    let mut pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = pairs.iter_mut().find(|p| p.0 == *g) {
        p.1 += 1;
    } else if pairs.len() < 64 {
        pairs.push((*g, 1));
    }
}

/// Counted without marking the thread (a call, a skipped barrier).
pub(crate) fn note(k: K, n: u64) {
    if on() && n > 0 {
        add(k, n);
    }
}

/// A draw (`dispatch` false) or dispatch recorded on this thread.
pub(crate) fn work(dispatch: bool) {
    if !on() {
        return;
    }
    let behind = BEHIND.replace(false);
    let (k, b) = if dispatch { (K::Dispatches, K::DispatchesBehind) } else { (K::Draws, K::DrawsBehind) };
    add(k, 1);
    if behind {
        add(b, 1);
    }
}

/// The counts per frame over `frames` frames, one line; nothing when off.
pub(crate) fn report(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let mut pairs = std::mem::take(&mut *PAIRS.lock().unwrap_or_else(|e| e.into_inner()));
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    let top: Vec<String> = pairs
        .iter()
        .take(8)
        .map(|(g, n)| {
            format!(
                "{:.0} sync {:#x}>{:#x} access {:#x}>{:#x}",
                *n as f64 / frames,
                g.sync[0],
                g.sync[1],
                g.access[0],
                g.access[1]
            )
        })
        .collect();
    tracing::info!(
        "barriers per frame (LARP_BARRIER_STATS): title calls {:.0}; title globals shader-to-shader {:.0}, indirect {:.0}, copy {:.0}, all {:.0}, other {:.0}; title textures {:.0}; skipped {:.0}; full waits 0x420 {:.0}; legacy buffer UAV {:.0}; layer waits {:.0}; card constants {:.0}; dispatches {:.0} ({:.0} behind a barrier), draws {:.0} ({:.0} behind a barrier); most common title globals: {}",
        c[K::TitleCalls as usize],
        c[K::Shading as usize],
        c[K::Indirect as usize],
        c[K::Copy as usize],
        c[K::All as usize],
        c[K::Other as usize],
        c[K::Textures as usize],
        c[K::Skipped as usize],
        c[K::SyncWaits as usize],
        c[K::LegacyUav as usize],
        c[K::LayerWaits as usize],
        c[K::CardConstants as usize],
        c[K::Dispatches as usize],
        c[K::DispatchesBehind as usize],
        c[K::Draws as usize],
        c[K::DrawsBehind as usize],
        top.join("; "),
    );
}
