//! Hair colour uploads read when their copy is recorded (vodka v0.9.0-rc.3
//! 31c12b6f7 and 2d2073bad, their #4932).
//!
//! The title fills two small textures from a buffer every frame: each
//! character names rows of them, and the rows move as characters come and
//! go. A copy into a texture from title memory reads its bytes when the
//! list is submitted (`crate::host::HostList::defer_fill`); at 30 fps the
//! title can write the next frame's rows into the buffer before that, so the
//! copy paired this frame's row numbers with the next frame's colours: grey
//! hair flashes.
//!
//! The hair resolve's first table names the two textures ([`note_with`], at
//! its dispatches); a later copy into either reads its bytes at recording
//! (`crate::list`'s `copy_texture_region`, [`read_at_recording`]).

use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};

use crate::descriptor::View;

/// The hair resolve's programs (`CS_ResolveToGBufferTiled_0` to `_7`).
const RESOLVE: [&str; 8] = [
    "1c8165626a581de4",
    "0ccc14877cbec21e",
    "a83a0864ccef9b67",
    "738350c1a01b713a",
    "d240837d597ce9d1",
    "f7fecc64e2b98ed5",
    "0c0380d9ec648626",
    "54bcc8478432ba15",
];

/// Where the resolve's first table (root slot 0) holds the two views, in
/// bytes from its start.
pub(crate) const VIEWS_AT: [u64; 2] = [31 * 32, 32 * 32];

/// The two textures, as the last resolve named them (0: none yet).
///
/// [`Tables::holds`] takes no lock (it is asked at copies into textures);
/// [`Tables::note_with`] and [`Tables::forget`] meet at `lock`, and
/// `forgets` counts the releases, so a resolve that read a view just before
/// the title released its texture never names the texture after the
/// release was taken in.
struct Tables {
    slots: [AtomicUsize; 2],
    forgets: AtomicU64,
    lock: Mutex<()>,
}

static TABLES: Tables = Tables::new();

impl Tables {
    const fn new() -> Tables {
        Tables { slots: [const { AtomicUsize::new(0) }; 2], forgets: AtomicU64::new(0), lock: Mutex::new(()) }
    }

    /// The views `read_views` reads (outside the lock: the descriptor
    /// registry's locks are never taken under it) noted, unless a texture
    /// was released between the read and the note: then read again, once;
    /// nothing noted if a release came between again.
    fn note_with(&self, mut read_views: impl FnMut() -> [Option<View>; 2]) {
        for _ in 0..2 {
            let before = self.forgets.load(Acquire);
            let views = read_views();
            let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.forgets.load(Acquire) != before {
                continue;
            }
            for (table, view) in self.slots.iter().zip(views) {
                if let Some(View::Shader(resource, _)) = view {
                    table.store(resource, Release);
                }
            }
            return;
        }
    }

    fn holds(&self, resource: usize) -> bool {
        resource != 0 && self.slots.iter().any(|t| t.load(Relaxed) == resource)
    }

    /// The title released `resource`: another object made at its address
    /// is no table until a resolve names it.
    fn forget(&self, resource: usize) {
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.forgets.fetch_add(1, Release);
        for table in &self.slots {
            if table.load(Relaxed) == resource {
                table.store(0, Release);
            }
        }
    }
}

/// Whether the program `hash` is one of the hair resolve's.
pub(crate) fn resolves(hash: &str) -> bool {
    RESOLVE.contains(&hash)
}

/// The hair resolve is dispatched with the views `read_views` reads at
/// [`VIEWS_AT`] of its first table.
pub(crate) fn note_with(read_views: impl FnMut() -> [Option<View>; 2]) {
    TABLES.note_with(read_views);
}

/// The title released the object `resource` (`crate::resource`).
pub(crate) fn forget(resource: usize) {
    if resource != 0 {
        TABLES.forget(resource);
    }
}

/// Whether a copy from title memory into `resource` reads its bytes at
/// recording: a copy into one of the two textures. A destination given by
/// a footprint (`footprint`) is a buffer: never.
pub(crate) fn read_at_recording(footprint: bool, resource: usize) -> bool {
    let read = !footprint && TABLES.holds(resource);
    if read {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!("hair tables: their colour uploads are read when their copy is recorded"));
    }
    read
}

#[cfg(test)]
pub(crate) fn note(views: [Option<View>; 2]) {
    TABLES.note_with(|| views.clone());
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Tables {
        fn note(&self, views: [Option<View>; 2]) {
            self.note_with(|| views.clone());
        }
    }

    #[test]
    fn only_the_textures_the_last_resolve_named_are_tables() {
        let tables = Tables::new();
        // Before the first resolve none is, the null object never.
        assert!(!tables.holds(0) && !tables.holds(0x10));
        tables.note([Some(View::Shader(0x10, None)), Some(View::Shader(0x20, None))]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && !tables.holds(0x30));
        // A view missing or of another kind leaves the one known.
        tables.note([None, Some(View::Constant(0x30, 256))]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && !tables.holds(0x30));
        // Made again by the title: the new one, and the old no longer.
        tables.note([Some(View::Shader(0x40, None)), None]);
        assert!(tables.holds(0x40) && !tables.holds(0x10));
    }

    #[test]
    fn a_released_table_is_forgotten_and_only_it() {
        let tables = Tables::new();
        tables.note([Some(View::Shader(0x10, None)), Some(View::Shader(0x20, None))]);
        tables.forget(0x10);
        assert!(!tables.holds(0x10) && tables.holds(0x20));
        // Another object released: the tables stay.
        tables.forget(0x30);
        assert!(tables.holds(0x20));
        // Named again by a later resolve: a table again.
        tables.note([Some(View::Shader(0x10, None)), None]);
        assert!(tables.holds(0x10) && tables.holds(0x20));
    }

    #[test]
    fn a_release_between_the_read_and_the_note_is_never_undone() {
        let tables = Tables::new();
        let mut calls = 0;
        // The first read sees a texture the title releases right after; the
        // read again sees its slot empty, its sibling still there.
        tables.note_with(|| {
            calls += 1;
            if calls == 1 {
                tables.forget(0x90);
                [Some(View::Shader(0x90, None)), Some(View::Shader(0xa0, None))]
            } else {
                [None, Some(View::Shader(0xa0, None))]
            }
        });
        assert_eq!(calls, 2);
        assert!(!tables.holds(0x90), "a released texture named again");
        assert!(tables.holds(0xa0));
        // A release at both reads: nothing noted.
        tables.note_with(|| {
            tables.forget(0xb0);
            [Some(View::Shader(0xb0, None)), None]
        });
        assert!(!tables.holds(0xb0));
    }

    #[test]
    fn only_a_copy_into_a_table_texture_is_read_at_recording() {
        note([Some(View::Shader(0x7a10, None)), Some(View::Shader(0x7a20, None))]);
        assert!(read_at_recording(false, 0x7a10) && read_at_recording(false, 0x7a20));
        // Into a buffer by footprint, or into another texture: at the
        // submission.
        assert!(!read_at_recording(true, 0x7a10));
        assert!(!read_at_recording(false, 0x7a30) && !read_at_recording(false, 0));
        forget(0x7a10);
        assert!(!read_at_recording(false, 0x7a10) && read_at_recording(false, 0x7a20));
        forget(0x7a20);
    }

    #[test]
    fn the_resolve_is_told_by_its_whole_hash() {
        for hash in RESOLVE {
            assert!(resolves(hash), "{hash}");
        }
        assert!(!resolves("1c81") && !resolves("") && !resolves("9a33a94e28209a2f"));
    }

    #[test]
    fn a_table_copy_keeps_the_rows_it_had_when_recorded() {
        // The title's buffer of this frame's rows, read into the list's
        // upload memory when the copy is recorded.
        let mut rows = vec![0x11u8; 64 * 4 * 150];
        let mut upload = vec![0u8; rows.len() + 2];
        crate::host::fill_at_recording(upload[1..].as_mut_ptr(), rows.as_ptr(), rows.len());
        // The title writes the next frame's rows there before the list is
        // submitted.
        rows.fill(0x22);
        assert!(upload[1..=rows.len()].iter().all(|&b| b == 0x11), "the copy took the next frame's rows");
        // Nothing written outside it.
        assert_eq!((upload[0], upload[rows.len() + 1]), (0, 0));
    }
}
