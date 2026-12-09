//! The multimedia class scheduler's "Games" task for a few of our frame
//! threads (the lander and the relay worker), from vodka (skuza-oss/vodka
//! 7bb21547): a thread registered there gets the processor ahead of the
//! process's ordinary threads when it wakes, so landed lists are reset and
//! relayed calls go out without waiting behind the title's busy threads.
//! Where `avrt.dll` is missing or refuses, the thread runs above normal
//! priority instead. `LARP_MMCSS=0` leaves the threads as they are.
//!
//! `avrt.dll` is looked up at run time, so that it is never one of the
//! executable's imports.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::core::w;

type SetFn = unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void;
type RevertFn = unsafe extern "system" fn(*mut c_void) -> i32;

struct Avrt {
    set: SetFn,
    revert: RevertFn,
}

fn avrt() -> Option<&'static Avrt> {
    static AVRT: OnceLock<Option<Avrt>> = OnceLock::new();
    AVRT.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows::core::s;
        // SAFETY: the library stays loaded for the process's life; both
        // entries have the documented signatures above.
        unsafe {
            let module = LoadLibraryW(w!("avrt.dll")).ok()?;
            let set = GetProcAddress(module, s!("AvSetMmThreadCharacteristicsW"))?;
            let revert = GetProcAddress(module, s!("AvRevertMmThreadCharacteristics"))?;
            Some(Avrt { set: std::mem::transmute::<_, SetFn>(set), revert: std::mem::transmute::<_, RevertFn>(revert) })
        }
    })
    .as_ref()
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARP_MMCSS").is_ok_and(|v| v.trim() == "0" || v.trim().eq_ignore_ascii_case("off")))
}

/// The calling thread's registration, undone when dropped.
#[must_use]
pub(crate) struct Games(Option<*mut c_void>);

impl Drop for Games {
    fn drop(&mut self) {
        if let (Some(task), Some(avrt)) = (self.0.take(), avrt()) {
            // SAFETY: `task` came from `AvSetMmThreadCharacteristicsW` on
            // this thread.
            unsafe {
                (avrt.revert)(task);
            }
        }
    }
}

/// Registers the calling thread in the "Games" task (see the module's notes);
/// nothing under Wine or with `LARP_MMCSS=0`.
pub(crate) fn games() -> Games {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    if !on() || crate::host::on_wine() {
        return Games(None);
    }
    if let Some(avrt) = avrt() {
        let mut index = 0u32;
        // SAFETY: a null-terminated task name and a live index.
        let task = unsafe { (avrt.set)(w!("Games").as_ptr(), &mut index) };
        if !task.is_null() {
            return Games(Some(task));
        }
    }
    // SAFETY: the calling thread's pseudo handle.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    Games(None)
}
