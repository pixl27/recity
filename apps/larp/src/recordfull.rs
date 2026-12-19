//! The record allocator's end when even the grown record pool is full
//! (`poolfix.rs` grows it to 40,000 records), from vodka v0.8.0 15449c1f3
//! (vodka #3802 by @sanleesam, its exhaustion guard; the growth is ours).
//!
//! With every record in use, the allocator (title+0x4F3FAD0) looks once
//! more under its lock, returns null and its caller writes the record
//! there: an access violation writing `+0x10` at title+0x4F3FC13, on every
//! thread that wants a record at that moment. Here the null record is
//! turned into a scratch record of the thread's own and the index of the
//! title's record for none (made first, what each set is created with, and
//! never given back). The affected draw may lack textures until the title
//! rebuilds its record; the run goes on. Off with the pool's growth
//! (`LARP_RECORD_POOL=0`).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// One record's room for a thread: the allocator releases its lock before
/// the caller writes the record, so every thread needs its own until that
/// write ends. 64 bytes, more than a record (48). No scratch address
/// enters the pool.
#[repr(align(64))]
struct Scratch {
    cell: UnsafeCell<[u8; 64]>,
}

thread_local! {
    static SCRATCH: Scratch = const { Scratch { cell: UnsafeCell::new([0; 64]) } };
}

/// Records asked for with none left.
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// The pool is full: where the caller writes the record instead.
extern "system" fn full() -> *mut u8 {
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(count = n, "record pool: full; the draws concerned may lack textures until rebuilt");
    }
    SCRATCH.with(|scratch| scratch.cell.get().cast())
}

/// In place of the allocator's `mov [rsi],eax; mov rax,rdi`: the same,
/// after a null record (rdi) is turned into [`full`]'s memory and eax into
/// the index of the record for none (the u32 at `none`).
fn taken_stub(full: usize, none: usize) -> Vec<u8> {
    let mut stub = vec![0x48, 0x85, 0xFF, 0x75, 0]; // test rdi,rdi; jnz behind
    stub.extend([0x48, 0x83, 0xEC, 0x28, 0x48, 0xB8]); // sub rsp,28h; mov rax, full
    stub.extend((full as u64).to_le_bytes());
    stub.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0x48, 0x89, 0xC7, 0x48, 0xB9]); // call rax; add rsp,28h; mov rdi,rax; mov rcx, none
    stub.extend((none as u64).to_le_bytes());
    stub.extend([0x8B, 0x01]); // mov eax,[rcx]
    stub[4] = (stub.len() - 5) as u8;
    stub.extend([0x89, 0x06, 0x48, 0x89, 0xF8, 0xC3]); // mov [rsi],eax; mov rax,rdi; ret
    stub
}

/// Catches the allocator's end in the image at `base`, if it is a build
/// there is a table for. Call before the title runs.
pub fn install(hash: &str, base: usize) {
    if crate::poolfix::switched_off(std::env::var("LARP_RECORD_POOL").ok().as_deref()) {
        return;
    }
    let Some(r) = larp_game::hooks::hooks(hash).and_then(|h| h.record_full) else {
        return;
    };
    let stub = taken_stub(full as *const () as usize, base + r.none);
    // SAFETY: two whole instructions of this exact image, whose bytes are
    // compared, entered by no branch but at the first; the stub does the
    // same and leaves what the allocator's last lines need (rsi and rdi are
    // its own; it sets rcx, rdx and xmm0 again or not at all); the stack is
    // aligned there; no title code runs yet.
    match unsafe { larp_loader::call_stub(base + r.taken.rva, r.taken.entry, &stub) } {
        Ok(()) => tracing::debug!("record pool: its end is caught"),
        Err(e) => tracing::warn!("record pool: its end not caught ({e})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static NONE: u32 = 77;
    type Allocator = extern "system" fn(&mut u32, *mut u8, u32) -> *mut u8;

    /// Runs the stub as the title does: rsi points at the caller's index,
    /// rdi is the record or null, eax its index.
    fn with_stub(test: impl FnOnce(Allocator)) {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(at: *const u8, bytes: usize, how: u32, protect: u32) -> *mut u8;
            fn VirtualFree(at: *mut u8, bytes: usize, how: u32) -> i32;
        }
        let stub = taken_stub(full as *const () as usize, &raw const NONE as usize);
        // The stub ends with the instructions it replaces, then `ret`.
        let table = larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .and_then(|h| h.record_full)
            .expect("1.0.2.1 record_full table");
        assert_eq!(table.taken.entry, &stub[stub.len() - 6..stub.len() - 1]);
        // push rsi; push rdi; sub rsp,28h; mov rsi,rcx; mov rdi,rdx;
        // mov eax,r8d; call behind; add rsp,28h; pop rdi; pop rsi; ret. The
        // call leaves the stack as the title's own does.
        let mut code = vec![0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7, 0x44, 0x89, 0xC0];
        code.extend([0xE8, 7, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3]);
        code.extend(&stub);
        // SAFETY: code of ours in a page of its own, called with the
        // signature it is written for.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, 0x3000, 0x40); // reserve and commit, executable
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            test(std::mem::transmute::<*mut u8, Allocator>(page));
            assert_ne!(VirtualFree(page, 0, 0x8000), 0); // MEM_RELEASE once every worker joined
        }
    }

    #[test]
    fn a_full_pool_gives_the_record_for_none_and_memory_of_ours() {
        with_stub(|run| {
            let mut index = 0;
            let mut record = [0u8; 48];
            // A record there: as the title's own code.
            assert_eq!(run(&mut index, record.as_mut_ptr(), 5), record.as_mut_ptr());
            assert_eq!(index, 5);
            // None left: the thread's scratch and the index for none.
            let fallback = run(&mut index, std::ptr::null_mut(), 0xDEAD);
            assert_eq!(fallback, SCRATCH.with(|scratch| scratch.cell.get().cast()));
            assert_eq!(index, NONE);
        });
    }

    #[test]
    fn threads_with_no_record_left_write_apart() {
        const WORKERS: usize = 8;
        assert_eq!(size_of::<Scratch>(), 64);
        let ready = std::sync::Barrier::new(WORKERS);
        with_stub(|run| {
            std::thread::scope(|scope| {
                let mut workers = Vec::new();
                for pattern in 1..=WORKERS as u8 {
                    let ready = &ready;
                    workers.push(scope.spawn(move || {
                        let mut index = 0;
                        let ptr = run(&mut index, std::ptr::null_mut(), 0xDEAD);
                        // Every thread's scratch alive before addresses are compared.
                        ready.wait();
                        assert_eq!(index, NONE);
                        assert_eq!(ptr.addr() % 64, 0);
                        // SAFETY: this thread's own 64-byte scratch.
                        unsafe {
                            ptr.write_bytes(pattern, 48);
                            assert_eq!(ptr.cast::<[u8; 48]>().read(), [pattern; 48]);
                        }
                        ptr.addr()
                    }));
                }
                let addresses: std::collections::HashSet<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
                assert_eq!(addresses.len(), WORKERS);
            })
        });
    }

    #[test]
    fn it_is_off_with_the_pools_growth() {
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert!(crate::poolfix::switched_off(Some(off)), "{off}");
        }
        for on in [None, Some(""), Some("1"), Some("auto"), Some("32000"), Some("many")] {
            assert!(!crate::poolfix::switched_off(on), "{on:?}");
        }
    }
}
