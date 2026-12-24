//! The host code of translated shaders, held only while pipelines are made.
//!
//! A translation is kept for the life of the process ([`super::Translated`]):
//! what it binds is read at every bind. Its code is not: the driver takes it
//! while a pipeline is made and nothing reads it afterwards. Kept with the
//! rest it was 468 MB in the player's game (24/12, 8 000 programs), of the
//! 16 GB of a PC the title fills on its own: in the long frames of a flight
//! over the city Windows compresses and brings back memory on one core.
//!
//! So the code stands in an object of its own ([`Code`]). A thread lets every
//! one go once no pipeline has been waiting for [`IDLE_MS`], and a pipeline
//! made later reads it again from the shader cache on disk, which held it in
//! the first place. A replacement's code, a stage made here, and every
//! program of a run that found nothing in the shader cache keep theirs.
//! `LARP_KEEP_CODE=1` keeps all of it, as before; `never` (a test) lets each
//! one go at once, so that every pipeline reads its code again.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// How long no code was asked for and no pipeline waited before it is let go.
const IDLE_MS: u64 = 3_000;

/// How often the thread looks.
const LOOK: Duration = Duration::from_millis(1_000);

/// One program's code: in memory, or to be read again.
pub(crate) struct Code {
    /// The quad mask variant's ([`super::Shader::quad_translated`]).
    quad: bool,
    len: usize,
    /// Its BLAKE3: what is read again is this code or none.
    digest: [u8; 32],
    held: Mutex<Option<Arc<Vec<u8>>>>,
}

/// The code as a pipeline's description points at it.
pub(crate) enum Bytes<'a> {
    Here(&'a [u8]),
    Held(Arc<Vec<u8>>),
}

impl std::ops::Deref for Bytes<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Here(b) => b,
            Bytes::Held(b) => b,
        }
    }
}

/// The codes in memory, to let go.
static HELD: Mutex<Vec<Arc<Code>>> = Mutex::new(Vec::new());
/// When one was last put there (`crate::host::now_ms`).
static LAST_MS: AtomicU64 = AtomicU64::new(0);
/// Programs read again since the start, the time it took in µs, and the longest.
static AGAIN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Gives the allocator's empty pages back to Windows ([`give_back_with`]).
static GIVE_BACK: OnceLock<fn()> = OnceLock::new();

/// `f` runs after codes were let go: the allocator's own collection, which
/// this crate does not know.
pub fn give_back_with(f: fn()) {
    let _ = GIVE_BACK.set(f);
}

/// `LARP_KEEP_CODE`: kept for good (`Some(true)`), never (`Some(false)`), or
/// until the pipelines are made.
fn kept() -> Option<bool> {
    static KEEP: OnceLock<Option<bool>> = OnceLock::new();
    *KEEP.get_or_init(|| parse_kept(std::env::var("LARP_KEEP_CODE").ok().as_deref()))
}

fn parse_kept(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1") => Some(true),
        Some("never") => Some(false),
        _ => None,
    }
}

/// Takes `dxil` out of a translation that the shader cache can give again;
/// `None`, with `dxil` left where it is, for one that stays.
pub(crate) fn put_away(dxil: &mut Vec<u8>, quad: bool) -> Option<Arc<Code>> {
    // No entry read since the start: no cache, or an empty one, whose first
    // run translates everything and needs its memory less than its time.
    if kept() == Some(true) || dxil.is_empty() || crate::shader_cache::counts().0 == 0 {
        return None;
    }
    let code = Arc::new(Code::new(std::mem::take(dxil), quad));
    if kept() == Some(false) {
        code.let_go();
    } else {
        hold(&code);
    }
    Some(code)
}

/// `code` is in memory: to be let go in its turn.
fn hold(code: &Arc<Code>) {
    LAST_MS.store(crate::host::now_ms(), Ordering::Relaxed);
    HELD.lock().unwrap_or_else(|e| e.into_inner()).push(code.clone());
    keeper();
}

impl Code {
    fn new(dxil: Vec<u8>, quad: bool) -> Code {
        Code {
            quad,
            len: dxil.len(),
            digest: *blake3::hash(&dxil).as_bytes(),
            held: Mutex::new(Some(Arc::new(dxil))),
        }
    }

    /// Its bytes, read again from the shader cache with `read` when they
    /// were let go. An error if what is read is another code: the bindings
    /// kept with the translation are not its own.
    fn bytes_with(
        self: &Arc<Self>,
        read: impl FnOnce(bool) -> Result<Vec<u8>, String>,
    ) -> Result<Arc<Vec<u8>>, String> {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = held.as_ref() {
            return Ok(bytes.clone());
        }
        let began = std::time::Instant::now();
        let bytes = read(self.quad)?;
        if bytes.len() != self.len || *blake3::hash(&bytes).as_bytes() != self.digest {
            return Err(format!("read again as another code ({} bytes for {})", bytes.len(), self.len));
        }
        let bytes = Arc::new(bytes);
        let keep = kept() != Some(false);
        *held = keep.then(|| bytes.clone());
        drop(held);
        let us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
        AGAIN[0].fetch_add(1, Ordering::Relaxed);
        AGAIN[1].fetch_add(us, Ordering::Relaxed);
        AGAIN[2].fetch_max(us, Ordering::Relaxed);
        if keep {
            hold(self);
        } else if AGAIN[0].load(Ordering::Relaxed) % 2_000 == 0 {
            let again = AGAIN.each_ref().map(|n| n.load(Ordering::Relaxed));
            tracing::info!(read = again[0], us = again[1], longest_us = again[2], "shader code: read again (LARP_KEEP_CODE=never)");
        }
        Ok(bytes)
    }

    /// Its bytes, for the program of `container`.
    pub(crate) fn bytes(self: &Arc<Self>, container: &[u8]) -> Result<Arc<Vec<u8>>, String> {
        self.bytes_with(|quad| {
            let _zone = larp_tracy::zone!("shader code: read again");
            let host = if quad {
                crate::shader_cache::host_shader_quad_masked(container)?
            } else {
                crate::shader_cache::host_shader(container)?
            };
            Ok(host.dxil)
        })
    }

    fn let_go(&self) -> usize {
        let taken = self.held.lock().unwrap_or_else(|e| e.into_inner()).take();
        taken.map_or(0, |bytes| bytes.len())
    }
}

/// Lets go of every code in memory; the programs and their bytes.
fn let_go_of_all() -> (u64, u64) {
    let codes = std::mem::take(&mut *HELD.lock().unwrap_or_else(|e| e.into_inner()));
    let mut bytes = 0;
    for code in &codes {
        bytes += code.let_go() as u64;
    }
    (codes.len() as u64, bytes)
}

fn idle(now_ms: u64, last_ms: u64, waiting: u64) -> bool {
    waiting == 0 && now_ms.saturating_sub(last_ms) >= IDLE_MS
}

/// Starts the thread that lets the codes go, once.
fn keeper() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    // The tests let go themselves.
    if cfg!(test) || STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-shader-code".into()).spawn(|| {
        loop {
            std::thread::sleep(LOOK);
            let last = LAST_MS.load(Ordering::Relaxed);
            if !idle(crate::host::now_ms(), last, super::make::waiting())
                || HELD.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            {
                continue;
            }
            let began = std::time::Instant::now();
            let (programs, bytes) = let_go_of_all();
            // Not for a handful in play: its cost is every free page's.
            if bytes >= 32 << 20
                && let Some(give_back) = GIVE_BACK.get()
            {
                give_back();
            }
            let again = AGAIN.each_ref().map(|n| n.load(Ordering::Relaxed));
            tracing::info!(
                programs,
                kb = bytes >> 10,
                ms = began.elapsed().as_millis() as u64,
                read_again = again[0],
                read_again_ms = again[1] / 1000,
                read_again_longest_ms = format_args!("{:.1}", again[2] as f64 / 1e3),
                "shader code: let go, the shader cache has it"
            );
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "shader code: its thread did not start, the code stays in memory");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_let_go_is_read_again_once() {
        let code = Arc::new(Code::new(vec![1, 2, 3, 4], true));
        let first = code.bytes_with(|_| panic!("it is in memory")).unwrap();
        assert_eq!(*first, [1, 2, 3, 4]);
        assert_eq!(code.let_go(), 4);
        assert_eq!(code.let_go(), 0);
        // A description that still points at it keeps it alive.
        assert_eq!(*first, [1, 2, 3, 4]);
        let again = code
            .bytes_with(|quad| {
                assert!(quad, "the variant's own entry");
                Ok(vec![1, 2, 3, 4])
            })
            .unwrap();
        assert_eq!(*again, [1, 2, 3, 4]);
        assert_eq!(*code.bytes_with(|_| panic!("it was read again")).unwrap(), [1, 2, 3, 4]);
    }

    #[test]
    fn another_code_is_refused() {
        let code = Arc::new(Code::new(vec![1, 2, 3, 4], false));
        code.let_go();
        assert!(code.bytes_with(|_| Ok(vec![1, 2, 3, 5])).is_err());
        assert!(code.bytes_with(|_| Ok(vec![1, 2, 3])).is_err());
        assert!(code.bytes_with(|_| Err("no entry".into())).is_err());
        assert!(code.bytes_with(|_| Ok(vec![1, 2, 3, 4])).is_ok());
    }

    #[test]
    fn it_is_let_go_unless_told() {
        assert_eq!(parse_kept(None), None);
        assert_eq!(parse_kept(Some("0")), None);
        assert_eq!(parse_kept(Some(" 1 ")), Some(true));
        assert_eq!(parse_kept(Some("never")), Some(false));
    }

    #[test]
    fn it_waits_for_the_pipelines() {
        assert!(!idle(10_000, 8_000, 0));
        assert!(!idle(20_000, 8_000, 1));
        assert!(idle(11_000, 8_000, 0));
        // A clock read before the other thread's store.
        assert!(!idle(8_000, 8_001, 0));
    }
}
