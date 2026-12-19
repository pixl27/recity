//! The graphics driver's shader cache files, mapped into the process, kept
//! out of its working set.
//!
//! NVIDIA's driver maps its disk cache of compiled shaders
//! (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`) whole into the process, and the
//! pages it has read stay in the process's working set: in one run at 1440p,
//! views of 8 and 2 GB with 6.9 GB of them in memory, of a working set of
//! 17.5 GB, while the PC had under 1 GB available and paged the layer's own
//! memory out (hundreds of reads from disk a second). They are pages of a
//! file, shared, so a task manager's private column never shows them.
//!
//! The driver reads its whole cache file in at the start (5 of the 8 GB in
//! the first two minutes, stale entries of earlier shader builds included)
//! and afterwards only the entries of the pipelines it makes. So each view
//! is taken out of the working set once, at the first look that finds it,
//! and never again: what the start-up read and nothing used since leaves,
//! and every page the driver reads after that stays where it is. A thread of
//! its own looks [`LOOKS`] times, [`every`] seconds apart (the driver maps
//! one of its files only once loading is under way), then ends.
//! `VirtualUnlock` on memory that is not locked takes the pages out. They are
//! clean pages of a file, never in the page file: they go to the standby
//! list, still in memory and counted as available, and one read again is a
//! soft fault (or a read of the cache file, if the system has reused it).
//! Pieces of [`PIECE`] bytes with a pause between keep page faults of other
//! threads from waiting on the working set's lock for long.
//!
//! `LARP_DRIVER_CACHE_TRIM`: seconds between looks, 0 for none (default
//! [`DEFAULT_EVERY`]).
//!
//! A look passes over the process's address space a whole allocation at a
//! time ([`find`]), on a thread at idle priority: the title reserves memory
//! in allocations of thousands of regions, and a walk region by region held
//! the address space's lock against its own `VirtualProtect`s (vodka's
//! measure: some 80 s and 35 % kernel time a look, under 50 ms this way).
//! `LARP_DRIVER_CACHE_SCAN=0`: the walk region by region ([`find_walk`]) at
//! normal priority, as before.
//!
//! The driver keeps two files a program's name. It maps the first with the
//! device and the second only at the first pipeline it looks up there, and
//! reads all it holds of each then: with files grown to 8 and 16 GB that
//! second one is a freeze of 18 to 20 s, in play when the start-up's
//! pipelines asked for none of it. So:
//! - the start-up makes one pipeline no cache can hold ([`probe`]), on a
//!   thread of its own, and the world's load waits for it
//!   ([`wait_until_mapped`]; `LARP_DRIVER_CACHE_PROBE=0` for neither);
//! - `LARP_DRIVER_CACHE_MAX_MB` (0, off, by default): before the device is
//!   made, the program's own two files are deleted once they hold more than
//!   this together ([`keep_small`]). The driver makes them again; what it
//!   kept of our pipelines is in our own blobs, all but the part it adds at
//!   each one's first load, so the next start-up is slower once.
//!
//! (`ID3D12Device9::ShaderCacheControl`, which should turn the driver's
//! cache off for a device, returns success on 616.92 and changes nothing.)

use std::time::{Duration, Instant};

const DEFAULT_EVERY: u64 = 60;
/// Looks for views not yet taken out, then the thread ends.
const LOOKS: u32 = 5;
const PIECE: usize = 64 << 20;
const PAGE: usize = 4096;
/// The smallest view [`find`] names: the driver's cache files are views of
/// gigabytes, and asking a view's file name is a lookup in the kernel.
const MIN_VIEW: usize = 4 << 20;

/// Seconds between looks, 0 for none.
fn every() -> u64 {
    std::env::var("LARP_DRIVER_CACHE_TRIM")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_EVERY)
}

/// Whether a mapped file is the driver's shader cache, by its path as the
/// system gives it (`\Device\HarddiskVolume3\Users\...\NVIDIA\DXCache\x.nvph`).
/// A relocated cache (`%LOCALAPPDATA%\NVIDIA\DXCache` a junction or link
/// to another folder) maps under its target's path, so a view under the
/// folder it resolves to counts too. From vodka v0.8.0 15449c1f3 (upstream
/// #3816 by @HombaGay420, #3815).
fn is_driver_cache(path: &str) -> bool {
    in_driver_cache(path, resolved_cache_dir())
}

fn in_driver_cache(path: &str, resolved: Option<&str>) -> bool {
    let path = path.to_ascii_lowercase();
    path.contains("\\nvidia\\dxcache\\") || resolved.is_some_and(|dir| path.starts_with(dir))
}

/// The `\Device\...\` path (lowercase, one trailing backslash) of the folder
/// `%LOCALAPPDATA%\NVIDIA\DXCache` resolves to, once. The system follows
/// junctions and links while opening it; this only widens which mapped
/// views count, and nothing is written or deleted there.
fn resolved_cache_dir() -> Option<&'static str> {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = driver_folder()?;
        let resolved = final_nt_path(&dir)?;
        tracing::debug!(dir = %dir.display(), %resolved, "driver shader cache folder");
        Some(resolved)
    })
    .as_deref()
}

/// The final `\Device\...` path of folder `dir`, as [`cache_prefix`] has it.
fn final_nt_path(dir: &std::path::Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        GetFinalPathNameByHandleW, OPEN_EXISTING, VOLUME_NAME_NT,
    };
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: a NUL-terminated path; no access asked, only to name the folder.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return None;
    }
    let mut name = [0u16; 1024];
    // SAFETY: the handle opened above; at most `name.len()` words written.
    let n = unsafe { GetFinalPathNameByHandleW(handle, name.as_mut_ptr(), name.len() as u32, VOLUME_NAME_NT) } as usize;
    // SAFETY: the handle opened above.
    unsafe { CloseHandle(handle) };
    (n > 0 && n < name.len()).then(|| cache_prefix(&String::from_utf16_lossy(&name[..n])))?
}

/// Lowercase with one trailing backslash, so `...\DXCache2` never matches;
/// none for a volume's root, which would take every mapped file on it.
fn cache_prefix(nt: &str) -> Option<String> {
    let trimmed = nt.trim_end_matches('\\');
    let rest = trimmed.strip_prefix("\\Device\\")?;
    (rest.matches('\\').count() >= 1).then(|| format!("{}\\", trimmed.to_ascii_lowercase()))
}

/// Whether the start-up's [`probe`] is under way, and who waits for its end.
static PROBING: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// The start-up's [`probe`], on a thread of its own: NVIDIA's cards alone
/// have these files.
fn probe_at_startup() {
    if !crate::enabled_by_default("LARP_DRIVER_CACHE_PROBE") {
        return;
    }
    let Some(host) = crate::host::host_if_initialized().filter(|h| h.is_discrete_nvidia()) else {
        return;
    };
    let set = |on: bool| {
        *PROBING.0.lock().unwrap_or_else(|e| e.into_inner()) = on;
        PROBING.1.notify_all();
    };
    set(true);
    let spawned = std::thread::Builder::new()
        .name("larp driver cache probe".into())
        .spawn(move || {
            match probe(&host.device) {
                Ok(took) => tracing::info!(
                    ms = took.as_millis() as u64,
                    "driver shader cache: the driver opened it at the start (LARP_DRIVER_CACHE_PROBE=0 leaves that to \
                     the first pipeline that needs it)"
                ),
                Err(e) => tracing::warn!(error = %e, "driver shader cache: the start-up's pipeline was not made"),
            }
            set(false);
            remember(&find());
        });
    if spawned.is_err() {
        set(false);
    }
}

/// Waits for the end of the start-up's [`probe`], `limit` at most: while it
/// runs the driver holds every other pipeline's creation, so the world would
/// freeze at its first one.
pub(crate) fn wait_until_mapped(limit: Duration) {
    let began = Instant::now();
    let probing = PROBING.0.lock().unwrap_or_else(|e| e.into_inner());
    if !*probing {
        return;
    }
    let (_guard, out) = PROBING
        .1
        .wait_timeout_while(probing, limit, |p| *p)
        .unwrap_or_else(|e| e.into_inner());
    tracing::info!(
        ms = began.elapsed().as_millis() as u64,
        timed_out = out.timed_out(),
        "driver shader cache: the world's load waited for the driver to open it"
    );
}

/// The driver's folder of these files.
fn driver_folder() -> Option<std::path::PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty())?;
    Some(std::path::PathBuf::from(local).join("NVIDIA").join("DXCache"))
}

/// Where the names of this program's files are kept between runs.
fn names_file() -> Option<std::path::PathBuf> {
    larp_core::config::env_path("LARP_CACHE_DIR").map(|dir| dir.join("driver-cache-files.txt"))
}

/// This program's name as the driver knows it.
fn program() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    Some(exe.file_name()?.to_string_lossy().to_ascii_lowercase())
}

/// Whether `name` is one of the driver's file names (16 hexadecimal digits
/// and `.nvph`): nothing else is ever deleted.
fn is_driver_file(name: &str) -> bool {
    name.strip_suffix(".nvph")
        .is_some_and(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// The file names `text` keeps for `program` (a line each: the program, a
/// tab, the name).
fn names_of<'a>(text: &'a str, program: &str) -> Vec<&'a str> {
    text.lines()
        .filter_map(|l| l.split_once('\t'))
        .filter(|(p, name)| *p == program && is_driver_file(name))
        .map(|(_, name)| name)
        .collect()
}

/// Keeps the names of the driver's files this process has mapped, for the
/// next start's [`keep_small`].
fn remember(views: &[(usize, usize)]) {
    let (Some(file), Some(program)) = (names_file(), program()) else {
        return;
    };
    let mut text = std::fs::read_to_string(&file).unwrap_or_default();
    let mut added = false;
    for path in views.iter().filter_map(|v| mapped_path(v.0)) {
        let name = path.rsplit('\\').next().unwrap_or("").to_ascii_lowercase();
        if is_driver_file(&name) && !names_of(&text, &program).contains(&name.as_str()) {
            text.push_str(&format!("{program}\t{name}\n"));
            added = true;
        }
    }
    if added && let Err(e) = std::fs::write(&file, text) {
        tracing::warn!(error = %e, file = %file.display(), "driver shader cache: its files' names were not kept");
    }
}

/// Deletes this program's own files of the driver once they hold more than
/// `LARP_DRIVER_CACHE_MAX_MB` together: called before the device is made,
/// while nothing of them is mapped.
pub(crate) fn keep_small() {
    let max_mb = std::env::var("LARP_DRIVER_CACHE_MAX_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let (Some(folder), Some(file), Some(program)) = (driver_folder(), names_file(), program()) else {
        return;
    };
    let text = std::fs::read_to_string(&file).unwrap_or_default();
    keep_small_in(&folder, &names_of(&text, &program), max_mb);
}

/// [`keep_small`] of `names` in `folder`; the megabytes deleted.
fn keep_small_in(folder: &std::path::Path, names: &[&str], max_mb: u64) -> u64 {
    let files: Vec<_> = names
        .iter()
        .map(|n| folder.join(n))
        .filter_map(|f| std::fs::metadata(&f).ok().filter(|m| m.is_file()).map(|m| (f, m.len() >> 20)))
        .collect();
    let total: u64 = files.iter().map(|f| f.1).sum();
    if max_mb == 0 || total <= max_mb {
        if total > 0 {
            tracing::info!(
                mb = total,
                max_mb,
                "driver shader cache: this program's files on disk (over LARP_DRIVER_CACHE_MAX_MB they are deleted at \
                 the start, 0 for never)"
            );
        }
        return 0;
    }
    let mut gone = 0;
    for (file, mb) in &files {
        match std::fs::remove_file(file) {
            Ok(()) => gone += mb,
            Err(e) => tracing::warn!(error = %e, file = %file.display(), "driver shader cache: not deleted, in use?"),
        }
    }
    tracing::info!(
        mb = total,
        max_mb,
        deleted_mb = gone,
        "driver shader cache: this program's files had grown over LARP_DRIVER_CACHE_MAX_MB and were deleted, the driver \
         makes them again (this start is slower once)"
    );
    gone
}

/// Starts the thread once (the frame line's second calls this).
pub(crate) fn second() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        probe_at_startup();
        let every = every();
        if every == 0 {
            tracing::info!(
                "driver shader cache: left in the working set (LARP_DRIVER_CACHE_TRIM=0)"
            );
            return;
        }
        let fast = crate::enabled_by_default("LARP_DRIVER_CACHE_SCAN");
        if fast {
            tracing::info!(
                min_view_mib = MIN_VIEW >> 20,
                "driver shader cache: looks pass over whole allocations at idle priority (LARP_DRIVER_CACHE_SCAN=0 \
                 walks every region as before)"
            );
        } else {
            tracing::info!("driver shader cache: looks walk every region at normal priority (LARP_DRIVER_CACHE_SCAN=0)");
        }
        let _ = std::thread::Builder::new()
            .name("larp driver cache trim".into())
            .spawn(move || run(every, fast));
    });
}

fn run(every: u64, fast: bool) {
    if fast {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_IDLE,
        };
        // Below every thread of the title's and ours: the looks can wait.
        // SAFETY: a plain call on our own thread's pseudo handle.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE) };
    }
    let mut done = Vec::new();
    let mut taken: Vec<(usize, usize)> = Vec::new();
    for look in 1..=LOOKS {
        std::thread::sleep(Duration::from_secs(every));
        // Not while the driver reads them in.
        wait_until_mapped(Duration::from_secs(60));
        let began = Instant::now();
        let found = if fast { find() } else { find_walk() };
        let look_ms = began.elapsed().as_millis() as u64;
        let views = fresh(found, &done);
        if views.is_empty() {
            tracing::info!(
                look,
                look_ms,
                "driver shader cache: no view not taken out already"
            );
            continue;
        }
        let before = working_set();
        for &(base, len) in &views {
            take_out(base, len, Duration::from_millis(2));
        }
        let after = working_set();
        done.extend(views.iter().map(|v| v.0));
        remember(&views);
        taken.extend(views.iter().copied());
        let mb = |b: u64| b >> 20;
        tracing::info!(
            "driver shader cache: {} views of {} MB taken out of the working set once; the working set {} -> {} MB \
             (look {look}, found in {look_ms} ms)",
            views.len(),
            mb(views.iter().map(|v| v.1 as u64).sum()),
            mb(before),
            mb(after),
        );
    }
    after_bursts(&taken);
}

/// Makes a compute pipeline no cache can hold: its one literal changes with
/// every call and is written out, so it outlives the optimizer (vodka
/// v0.7.7's startup probe). The driver maps the second of its cache files
/// only at the first pipeline it looks up there. Returns the time it took.
pub(crate) fn probe(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
) -> windows::core::Result<Duration> {
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_SHADER_BYTECODE,
        ID3D12PipelineState,
    };
    let literal = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_micros() as u32;
    let source = format!(
        "RWByteAddressBuffer u : register(u0); [numthreads(1,1,1)] void main() {{ u.Store(0, {literal}u); }}"
    );
    let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
    let params = [crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)];
    let root = crate::host::root_signature_from_params(device, &params)?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    let began = Instant::now();
    // SAFETY: the signature and the shader's bytes live through the call.
    let made = unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
    let took = began.elapsed();
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
    made.map(|_| took)
}

/// Whether pipelines were made since the last pass ([`pipeline_made`]).
static MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The trim thread, once its looks are done and it waits for bursts.
static WAITING: std::sync::OnceLock<std::thread::Thread> = std::sync::OnceLock::new();
/// After the first creation of a burst, before a pass.
const SETTLE: Duration = Duration::from_millis(150);
/// Between two passes, at least.
const COOLDOWN: Duration = Duration::from_secs(5);

/// A pipeline was made by the driver (from its blob or compiled): the pages
/// of the driver's cache it read stay in the working set until the next
/// pass ([`after_bursts`]). Cheap: a flag, and a wake-up of the thread only
/// for the first of a burst.
pub(crate) fn pipeline_made() {
    if let Some(t) = WAITING.get()
        && !MADE.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        t.unpark();
    }
}

/// Whether the passes after bursts run (`LARP_DRIVER_CACHE_LATER=0`: the
/// views are taken out at the looks only, as before).
fn later_on() -> bool {
    std::env::var("LARP_DRIVER_CACHE_LATER").map_or(true, |v| v.trim() != "0")
}

/// After the looks, the pages the driver reads for the pipelines it makes in
/// play stay in the working set: on a PC of 16 GB the system then pages the
/// title's own memory out sooner. Each burst of creations brings one more
/// pass over the views taken out ([`SETTLE`] after its first, at most one a
/// [`COOLDOWN`]); a view is passed over only while it still shows the
/// driver's cache at the same length (vodka v0.7.2, cold driver cache pages
/// after bursts of pipeline compilation).
fn after_bursts(taken: &[(usize, usize)]) {
    if taken.is_empty() || !later_on() {
        return;
    }
    tracing::info!(
        views = taken.len(),
        "driver shader cache: taken out again after each burst of pipelines made in play \
         (LARP_DRIVER_CACHE_LATER=0 for the looks only)"
    );
    let _ = WAITING.set(std::thread::current());
    let mut passes = 0u64;
    loop {
        std::thread::park();
        if !MADE.load(std::sync::atomic::Ordering::Relaxed) {
            continue;
        }
        std::thread::sleep(SETTLE);
        MADE.store(false, std::sync::atomic::Ordering::Relaxed);
        let before = working_set();
        let mut views = 0;
        for &(base, len) in taken {
            if view_len(base) == len && mapped_path(base).is_some_and(|p| is_driver_cache(&p)) {
                take_out(base, len, Duration::from_millis(2));
                views += 1;
            }
        }
        let after = working_set();
        passes += 1;
        if passes <= 3 || passes.is_power_of_two() {
            tracing::info!(
                passes,
                views,
                before_mb = before >> 20,
                after_mb = after >> 20,
                "driver shader cache: taken out again after pipelines made in play"
            );
        }
        std::thread::sleep(COOLDOWN);
    }
}

/// The views of `found` whose base is not among those taken out already.
fn fresh(found: Vec<(usize, usize)>, done: &[usize]) -> Vec<(usize, usize)> {
    found.into_iter().filter(|v| !done.contains(&v.0)).collect()
}

/// The views of the driver's shader cache in the process: base and length.
fn find() -> Vec<(usize, usize)> {
    find_by(is_driver_cache, MIN_VIEW, Duration::from_millis(1))
}

/// The address space's regions at `at`, or `None` past its end.
fn query(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
}

/// The file a view at `at` shows, as the system names it; `None` for no
/// file, or a name longer than the buffer.
fn mapped_path(at: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 1024];
    // SAFETY: our own process; `name` holds that many characters.
    let n = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            at as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    (n > 0 && (n as usize) < name.len()).then(|| String::from_utf16_lossy(&name[..n as usize]))
}

/// The end of the allocation whose base is `alloc_base`, from `from` (an
/// address at or past its first region): the queries go out by doubling
/// steps from 64 KiB while they land in it, then halve the step between the
/// last address in it and the first out of it, so an allocation of tens of
/// thousands of regions costs some tens of queries, not one each. An
/// allocation is one range of addresses, so every address between its base
/// and one in it is in it too (vodka 8d16ed31).
fn skip_allocation(alloc_base: usize, from: usize) -> usize {
    let within = |at: usize| query(at).filter(|m| m.AllocationBase as usize == alloc_base);
    let mut lo = from;
    let mut step = 64usize << 10;
    let mut hi = None;
    while let Some(probe) = lo.checked_add(step) {
        if let Some(m) = within(probe) {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            step = step.saturating_mul(2).min(1 << 30);
        } else {
            hi = Some(probe);
            break;
        }
    }
    let Some(mut hi) = hi else {
        return lo;
    };
    // `lo` is the end of a region of it (or `from`), `hi` an address out of it.
    while lo < hi {
        let mid = (lo + (hi - lo) / 2) & !(PAGE - 1);
        if mid <= lo {
            if let Some(m) = within(lo) {
                lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            }
            break;
        }
        if let Some(m) = within(mid) {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        } else {
            hi = mid;
        }
    }
    lo
}

/// The views of at least `min` bytes whose file `wanted` names: base and
/// length. Each allocation is passed over whole ([`skip_allocation`]); a
/// view's file is asked at its first region; `pause` every 128 steps.
fn find_by(wanted: impl Fn(&str) -> bool, min: usize, pause: Duration) -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::MEM_MAPPED;
    let mut views = Vec::new();
    let mut at = 0usize;
    let mut steps = 0u32;
    while let Some(m) = query(at) {
        let base = m.BaseAddress as usize;
        let alloc = m.AllocationBase as usize;
        let mut next = base.checked_add(m.RegionSize);
        if m.Type == MEM_MAPPED && alloc == base {
            // A view's length first: its first region can be a page of
            // another protection, smaller than the floor.
            let len = view_len(base);
            if len >= min && mapped_path(base).is_some_and(|p| wanted(&p)) {
                views.push((base, len));
            }
            if len > 0 {
                next = base.checked_add(len);
            }
        } else if alloc != 0 {
            // The rest of the allocation (free memory has none).
            let end = skip_allocation(alloc, base.saturating_add(m.RegionSize));
            if end > base {
                next = Some(end);
            }
        }
        steps = steps.wrapping_add(1);
        if steps.is_multiple_of(128) && !pause.is_zero() {
            std::thread::sleep(pause);
        }
        match next {
            Some(n) if n > at => at = n,
            _ => break,
        }
    }
    views
}

/// The length of the view at `base` ([`skip_allocation`]); 0 if no view
/// starts there.
fn view_len(base: usize) -> usize {
    let Some(m) = query(base).filter(|m| m.AllocationBase as usize == base) else {
        return 0;
    };
    skip_allocation(base, (m.BaseAddress as usize).saturating_add(m.RegionSize))
        .saturating_sub(base)
}

/// [`find`] as it was, region by region (`LARP_DRIVER_CACHE_SCAN=0`).
fn find_walk() -> Vec<(usize, usize)> {
    find_walk_by(is_driver_cache)
}

/// [`find_walk`] of the views whose file `wanted` names.
fn find_walk_by(wanted: impl Fn(&str) -> bool) -> Vec<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut views = Vec::new();
    let mut at = 0usize;
    let mut name = [0u16; 1024];
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let base = m.BaseAddress as usize;
        // One entry per view: its first region (a view's regions share its allocation base).
        if m.Type == MEM_MAPPED && m.AllocationBase as usize == base {
            // SAFETY: our own process; `name` holds that many characters.
            let n = unsafe {
                K32GetMappedFileNameW(
                    GetCurrentProcess(),
                    base as *const _,
                    name.as_mut_ptr(),
                    name.len() as u32,
                )
            };
            if n > 0 && wanted(&String::from_utf16_lossy(&name[..n as usize])) {
                views.push((base, view_len_walk(base)));
            }
        }
        match base.checked_add(m.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    views
}

/// The length of the view at `base`: its regions while they share it as
/// their allocation base, one by one ([`find_walk`]).
fn view_len_walk(base: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut at = base;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0
            || m.AllocationBase as usize != base
        {
            return at - base;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
}

/// Takes `[base, base + len)` out of the working set, [`PIECE`] bytes at a
/// time with `pause` between.
fn take_out(base: usize, len: usize, pause: Duration) {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    let mut at = base;
    while at < base + len {
        let n = PIECE.min(base + len - at);
        // SAFETY: a view of the process's own; on memory that is not locked the call
        // fails with ERROR_NOT_LOCKED and has taken the pages out of the working set.
        unsafe { VirtualUnlock(at as *const _, n) };
        at += n;
        std::thread::sleep(pause);
    }
}

/// The process's working set in bytes.
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.WorkingSetSize as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_programs_own_files_are_deleted_and_only_over_the_limit() {
        let text = "larp.exe\t0002a9db99a368bd.nvph\nother.exe\t0002a9db00000000.nvph\nlarp.exe\t..\\x.nvph\n\
                    larp.exe\t33cba9db99a368bd.nvph\nlarp.exe\tnotes.txt\n";
        let names = names_of(text, "larp.exe");
        assert_eq!(names, ["0002a9db99a368bd.nvph", "33cba9db99a368bd.nvph"]);
        let dir = std::env::temp_dir().join(format!("larp-drivercache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, mb) in [("0002a9db99a368bd.nvph", 2u64), ("33cba9db99a368bd.nvph", 1), ("0002a9db00000000.nvph", 9)] {
            std::fs::File::create(dir.join(name)).unwrap().set_len(mb << 20).unwrap();
        }
        assert_eq!(keep_small_in(&dir, &names, 0), 0);
        assert_eq!(keep_small_in(&dir, &names, 3), 0);
        assert!(dir.join(names[0]).exists());
        assert_eq!(keep_small_in(&dir, &names, 2), 3);
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, ["0002a9db00000000.nvph"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn nothing_waits_once_the_probe_has_ended() {
        let began = Instant::now();
        wait_until_mapped(Duration::from_secs(5));
        assert!(began.elapsed() < Duration::from_secs(1));
    }

    /// What the driver maps of its cache, and when: after the device, after
    /// one pipeline it has never seen, after another. Run by hand from a copy
    /// of the test program named as the program whose cache is asked about
    /// (the driver keeps one pair of files a program's name). 17/12, files
    /// of 8 and 16 GB: the device 8.6 s, the first pipeline 18 s, the working
    /// set 11 GB; the same program under a new name: 0.2 s, 5 ms, 60 MB.
    #[test]
    #[ignore = "needs a card and looks at the driver's own files"]
    fn when_the_driver_maps_its_cache() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};
        let say = |what: &str, began: Instant| {
            let ms = began.elapsed().as_millis();
            let views: Vec<_> = find()
                .iter()
                .map(|v| (v.1 >> 20, mapped_path(v.0).unwrap_or_default()))
                .map(|(mb, p)| format!("{mb} MB {}", p.rsplit('\\').next().unwrap_or("")))
                .collect();
            println!("{what}: {ms} ms, working set {} MB, views {views:?}", working_set() >> 20);
        };
        let began = Instant::now();
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: an out pointer of ours.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
        let device = device.unwrap();
        say("device", began);
        for n in 1..=3 {
            let began = Instant::now();
            let took = probe(&device);
            say(&format!("pipeline {n} ({took:?})"), began);
        }
    }

    #[test]
    fn a_view_is_taken_out_once() {
        let found = vec![(0x1000_0000, 8 << 30), (0x9000_0000, 2 << 30)];
        assert_eq!(fresh(found.clone(), &[]), found);
        assert_eq!(
            fresh(found.clone(), &[0x1000_0000]),
            vec![(0x9000_0000, 2 << 30)]
        );
        assert!(fresh(found, &[0x1000_0000, 0x9000_0000]).is_empty());
    }

    #[test]
    fn names_the_driver_cache() {
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\408da91c99a368bd.nvph"
        ));
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DxCache\0002a91c.nvph"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\31ef\a.dxcache-shm"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume3\Windows\System32\locale.nls"
        ));
    }

    #[test]
    fn names_a_relocated_driver_cache() {
        let dir = cache_prefix(r"\Device\HarddiskVolume7\Shaders\DXCache").unwrap();
        assert_eq!(dir, r"\device\harddiskvolume7\shaders\dxcache\");
        let dir = Some(dir.as_str());
        assert!(in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\408da91c.nvph", dir));
        assert!(in_driver_cache(r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\a.nvph", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache2\a.nvph", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\other.bin", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\a.nvph", None));
    }

    #[test]
    fn a_volume_root_is_never_the_cache_folder() {
        assert_eq!(cache_prefix(r"\Device\HarddiskVolume7\"), None);
        assert_eq!(cache_prefix(r"\Device\HarddiskVolume7"), None);
        assert_eq!(cache_prefix(r"C:\Shaders\DXCache"), None);
        assert_eq!(cache_prefix(r"\Device\HarddiskVolume7\DXCache\").as_deref(), Some(r"\device\harddiskvolume7\dxcache\"));
    }

    #[test]
    fn a_folder_resolves_through_a_junction() {
        // The junction itself goes first (never its target's files through
        // it), then the temporary tree, even when an assert fails.
        struct Cleanup {
            base: std::path::PathBuf,
            link: std::path::PathBuf,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir(&self.link);
                let _ = std::fs::remove_dir_all(&self.base);
            }
        }
        let base = std::env::temp_dir().join(format!("larp-dxcache-{}", std::process::id()));
        let target = base.join("Target").join("DXCache");
        let link = base.join("Link");
        let _cleanup = Cleanup { base: base.clone(), link: link.clone() };
        std::fs::create_dir_all(&target).unwrap();
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&link)
            .arg(&target)
            .output()
            .expect("cmd /C mklink /J could not be started");
        // A junction needs no administrator; failing here, the test checked nothing.
        assert!(made.status.success(), "mklink /J failed ({}): {}", made.status, String::from_utf8_lossy(&made.stdout));
        let via_link = final_nt_path(&link).unwrap();
        assert_eq!(via_link, final_nt_path(&target).unwrap());
        assert!(via_link.ends_with("\\target\\dxcache\\"), "{via_link}");
        assert_eq!(final_nt_path(&base.join("missing")), None);
    }

    /// A touched view of a section is in the working set, and out of it
    /// after `take_out`; its bytes stay readable.
    #[test]
    fn takes_a_view_out_of_the_working_set() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile,
        };
        use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const LEN: usize = 8 << 20;
        let resident = |base: usize| {
            let mut q: Vec<[usize; 2]> = (0..LEN / 4096).map(|i| [base + i * 4096, 0]).collect();
            // SAFETY: our own process; `q` holds that many entries of two words.
            assert!(
                unsafe {
                    K32QueryWorkingSetEx(
                        GetCurrentProcess(),
                        q.as_mut_ptr().cast(),
                        (q.len() * 16) as u32,
                    )
                } != 0
            );
            q.iter().filter(|e| e[1] & 1 != 0).count()
        };
        // SAFETY: a section of ours, mapped, written, read and unmapped here.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                LEN as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as *mut u8;
            assert!(!view.is_null());
            for i in (0..LEN).step_by(4096) {
                view.add(i).write(i as u8 | 1);
            }
            let base = view as usize;
            assert_eq!(resident(base), LEN / 4096);
            assert_eq!(view_len(base), LEN);
            assert_eq!(view_len_walk(base), LEN);
            take_out(base, LEN, Duration::ZERO);
            assert!(
                resident(base) < LEN / 4096 / 8,
                "{} pages still in the working set",
                resident(base)
            );
            assert!(
                (0..LEN)
                    .step_by(4096)
                    .all(|i| view.add(i).read() == i as u8 | 1)
            );
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view.cast() });
            CloseHandle(section);
        }
    }

    /// A reservation split into a region a page by alternate protections
    /// is passed over to its end, from wherever in it the pass starts.
    #[test]
    fn an_allocation_of_many_regions_is_passed_over_whole() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
            VirtualAlloc, VirtualFree,
        };
        // Not a multiple of the first step (64 KiB), nor of a power of two.
        const LEN: usize = (8 << 20) + 3 * 64 * 1024 + 5 * PAGE;
        // SAFETY: a reservation of ours, committed a page at a time and
        // released here; nothing reads or writes it.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(base, 0);
            // Every other page committed, in turn read-write and read-only:
            // a region a page.
            for (i, at) in (base..base + LEN).step_by(2 * PAGE).enumerate() {
                let protect = if i % 2 == 0 {
                    PAGE_READWRITE
                } else {
                    PAGE_READONLY
                };
                assert!(!VirtualAlloc(at as *const _, PAGE, MEM_COMMIT, protect).is_null());
            }
            let regions = {
                let (mut n, mut at) = (0, base);
                while let Some(m) = query(at).filter(|m| m.AllocationBase as usize == base) {
                    n += 1;
                    at = m.BaseAddress as usize + m.RegionSize;
                }
                assert_eq!(at, base + LEN, "the walk's own end");
                n
            };
            assert!(regions >= LEN / PAGE - 1, "{regions} regions");
            for from in [
                base + PAGE,
                base + 2 * PAGE,
                base + LEN / 2,
                base + LEN - PAGE,
                base + LEN,
            ] {
                assert_eq!(
                    skip_allocation(base, from),
                    base + LEN,
                    "from {:#x}",
                    from - base
                );
            }
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The pass over whole allocations finds a file's view as the walk
    /// does, whatever its first region, and leaves out views under the floor.
    #[test]
    fn the_pass_finds_the_views_the_walk_finds() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, UnmapViewOfFile, VirtualProtect,
        };
        const BIG: usize = 6 << 20;
        const SMALL: usize = 1 << 20;
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let names = [
            format!("larp-drivercache-big-{pid}.bin"),
            format!("larp-drivercache-small-{pid}.bin"),
        ];
        let mut mapped = Vec::new();
        for (name, len) in names.iter().zip([BIG, SMALL]) {
            let path = dir.join(name);
            let file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .expect("a file in the temporary folder");
            file.set_len(len as u64).expect("its length");
            // SAFETY: a mapping and a view of our own file, unmapped and
            // closed below; nothing reads or writes the view.
            unsafe {
                let section = CreateFileMappingW(
                    file.as_raw_handle() as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    0,
                    std::ptr::null(),
                );
                assert!(!section.is_null());
                let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                assert_ne!(view, 0);
                // Its first page another protection: a first region of 4 KiB.
                let mut old: PAGE_PROTECTION_FLAGS = 0;
                assert_ne!(
                    VirtualProtect(view as *const _, PAGE, PAGE_READONLY, &mut old),
                    0
                );
                mapped.push((path, file, section, view, len));
            }
        }
        let ours = |p: &str| {
            let p = p.to_ascii_lowercase();
            names.iter().any(|n| p.ends_with(&n.to_ascii_lowercase()))
        };
        let (big, small) = ((mapped[0].3, BIG), (mapped[1].3, SMALL));
        let mut walked = find_walk_by(ours);
        walked.sort_unstable();
        let mut both = vec![big, small];
        both.sort_unstable();
        assert_eq!(walked, both);
        assert_eq!(
            find_by(ours, 0, Duration::ZERO)
                .iter()
                .filter(|&v| both.contains(v))
                .count(),
            2
        );
        let found = find_by(ours, MIN_VIEW, Duration::ZERO);
        assert_eq!(found, vec![big]);
        for (path, file, section, view, _) in mapped {
            // SAFETY: the view and mapping made above, no longer used.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                });
                CloseHandle(section);
            }
            drop(file);
            let _ = std::fs::remove_file(path);
        }
    }
}
