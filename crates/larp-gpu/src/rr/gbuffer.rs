//! The title's G-buffer pass, watched at its render target bindings
//! (`crate::draw`'s `targets_viewed`) while Ray Reconstruction is on: the
//! last binding that fits the map ([`super::Map`]) by render size, and with
//! `LARP_RR_PROBE=<frames>` a file of every binding's formats, to find the
//! pass on an unknown scene or build. Ported from vodka v0.9.0-rc.3
//! (`crates/larp-gpu/src/rr/gbuffer.rs`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{Mutex, OnceLock};

use smallvec::SmallVec;

use super::Map;

/// A colour target of a binding: the title's texture, the format its view
/// names (or the texture's), the host copy's format and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
    resource: usize,
    view_format: u32,
    format: u32,
    width: u64,
    height: u32,
}

impl Slot {
    /// A slot with no target (a null view, or a target with no host copy).
    pub(crate) const NULL: Slot = Slot { resource: 0, view_format: 0, format: 0, width: 0, height: 0 };

    /// The title's texture `resource` bound through a view of format
    /// `view_format` (0: the texture's), its host copy described by `desc`.
    pub(crate) fn of(
        resource: usize,
        view_format: u32,
        desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    ) -> Slot {
        let format = desc.Format.0 as u32;
        Slot {
            resource,
            view_format: if view_format != 0 { view_format } else { format },
            format,
            width: desc.Width,
            height: desc.Height,
        }
    }
}

/// A binding that fits the map: the frame it was seen in, its targets by
/// slot and its size.
#[derive(Clone, Debug)]
pub(crate) struct Bound {
    pub frame: u64,
    pub slots: SmallVec<[usize; 8]>,
    pub size: [u32; 2],
}

const MAX_CACHED_SIZES: usize = 8;

/// The last fitting binding of each size (the main pass and smaller ones,
/// such as a mirror's or a menu's, kept apart).
#[derive(Default)]
struct SizeCache {
    entries: Vec<Bound>,
}

impl SizeCache {
    fn record(&mut self, bound: Bound) {
        if let Some(existing) = self.entries.iter_mut().find(|e| e.size == bound.size) {
            *existing = bound;
            return;
        }
        if self.entries.len() >= MAX_CACHED_SIZES
            && let Some((oldest, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.frame)
        {
            self.entries.swap_remove(oldest);
        }
        self.entries.push(bound);
    }

    fn reset(&mut self, keep_frame: Option<u64>) {
        self.entries.retain(|bound| Some(bound.frame) == keep_frame);
    }

    /// A camera cut at frame `now`: only the bindings of the newest frame
    /// seen, if it is fresh, are kept (a present can come between this
    /// frame's binding and its upscaling).
    fn camera_cut(&mut self, now: u64, limit: u64) -> Option<u64> {
        let newest = self.entries.iter().map(|b| b.frame).max().filter(|&frame| frame >= now.saturating_sub(limit));
        self.reset(newest);
        newest
    }

    fn latest_for(&self, render: [u32; 2]) -> Option<Bound> {
        self.entries.iter().find(|b| b.size == render).cloned()
    }

    fn latest(&self) -> Option<Bound> {
        self.entries.iter().max_by_key(|b| b.frame).cloned()
    }
}

static LATEST: Mutex<SizeCache> = Mutex::new(SizeCache { entries: Vec::new() });

pub(super) fn reset(keep_frame: Option<u64>) {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).reset(keep_frame);
}

/// The title asked the upscaler for a reset at frame `now` (a camera cut):
/// the bindings, hit distance and camera of older frames go.
pub(crate) fn camera_cut(now: u64) {
    let kept = LATEST.lock().unwrap_or_else(|e| e.into_inner()).camera_cut(now, super::fresh_frames());
    let stale = |frame: u64| kept.is_none_or(|first| frame < first);
    let _ = super::HIT.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame)| stale(*frame));
    let _ = super::VIEW.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame)| stale(*frame));
    super::water::forget(stale);
}

pub(crate) fn latest() -> Option<Bound> {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).latest()
}

pub(crate) fn latest_for(render: [u32; 2]) -> Option<Bound> {
    LATEST.lock().unwrap_or_else(|e| e.into_inner()).latest_for(render)
}

pub(crate) fn pass_key(formats: &[u32]) -> String {
    let formats: Vec<String> = formats.iter().map(|&f| if f == 0 { "_".to_owned() } else { f.to_string() }).collect();
    format!("pass:{}", formats.join("/"))
}

/// Whether a binding's key is wanted: for the first match's line, or by a
/// probe (a matched pass is bound every frame, and its key goes nowhere).
fn should_format_pass_key(logged: bool, probe_active: bool) -> bool {
    !logged || probe_active
}

/// Whether a binding of `targets` colour targets is looked at: by a probe,
/// or with depth, Ray Reconstruction ready and the map's number of slots.
pub(crate) fn active(targets: usize, has_depth: bool) -> bool {
    probe_frames().is_some() || tracking_map(targets, has_depth && super::ready(), super::map).is_some()
}

fn tracking_map<'a>(
    targets: usize,
    eligible: bool,
    configured: impl FnOnce() -> Option<Result<&'a Map, &'a str>>,
) -> Option<&'a Map> {
    if !eligible {
        return None;
    }
    configured()?.ok().filter(|map| map.pass.len() == targets)
}

/// `LARP_RR_PROBE`: the frames a probe records (1: 120; 0 or unset: none),
/// from the first G-buffer-like binding after an upscaling, until done.
fn probe_frames() -> Option<u64> {
    static FRAMES: OnceLock<Option<u64>> = OnceLock::new();
    let frames = (*FRAMES.get_or_init(|| {
        let val = std::env::var("LARP_RR_PROBE").ok()?;
        match val.trim().parse::<u64>().ok()? {
            0 => None,
            1 => Some(120),
            n => Some(n.min(10_000)),
        }
    }))?;
    (!PROBE.finished.load(Relaxed) && super::has_evaluated()).then_some(frames)
}

/// `LARP_RR_PROBE_DIR`, or the temporary folder.
fn probe_dir() -> PathBuf {
    std::env::var_os("LARP_RR_PROBE_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

#[derive(Default)]
struct Entry {
    count: u64,
    first_order: usize,
    last_frame: u64,
    depth_format: u32,
    depth_resource: usize,
    example: Vec<Slot>,
}

struct Probe {
    frames: u64,
    first_frame: Option<u64>,
    bindings: u64,
    entries: BTreeMap<String, Entry>,
}

#[derive(Default)]
struct Capture {
    finished: AtomicBool,
    probe: Mutex<Option<Probe>>,
}

static PROBE: Capture = Capture { finished: AtomicBool::new(false), probe: Mutex::new(None) };
/// A probe starts at a binding of at least 3 live targets of 640x360 or more.
const G_BUFFER_LIKE: (usize, u64, u32) = (3, 640, 360);

fn looks_like_gbuffer(slots: &[Slot]) -> bool {
    let mut live = 0;
    for slot in slots.iter().filter(|s| s.resource != 0) {
        if slot.width < G_BUFFER_LIKE.1 || slot.height < G_BUFFER_LIKE.2 {
            return false;
        }
        live += 1;
    }
    live >= G_BUFFER_LIKE.0
}

/// The size of a binding that fits `map`: depth bound, the same slots null,
/// the others' views of the map's formats, and the guides' slots of one size.
fn fits(slots: &[Slot], map: &Map, has_depth: bool) -> Option<[u32; 2]> {
    if !has_depth || slots.len() != map.pass.len() {
        return None;
    }
    if !slots
        .iter()
        .zip(&map.pass)
        .all(|(s, &f)| if f == 0 { s.resource == 0 } else { s.resource != 0 && s.view_format == f })
    {
        return None;
    }
    let mut size: Option<[u32; 2]> = None;
    for (_, slot) in map.slots() {
        let s = slots.get(slot)?;
        if s.resource == 0 || s.width == 0 || s.height == 0 {
            return None;
        }
        let target = [u32::try_from(s.width).ok()?, s.height];
        if *size.get_or_insert(target) != target {
            return None;
        }
    }
    size
}

impl Capture {
    fn record(
        &self,
        frame: u64,
        slots: &[Slot],
        depth_resource: usize,
        depth_format: u32,
        key: &str,
        frames: u64,
    ) -> Option<(u64, Probe)> {
        let mut guard = self.probe.lock().unwrap_or_else(|e| e.into_inner());
        // Another thread may have finished between the check and this lock.
        if self.finished.load(Relaxed) {
            return None;
        }
        let probe = guard.get_or_insert_with(|| Probe { frames, first_frame: None, bindings: 0, entries: BTreeMap::new() });
        if probe.first_frame.is_none() {
            if !looks_like_gbuffer(slots) {
                return None;
            }
            probe.first_frame = Some(frame);
        }
        let first = probe.first_frame.unwrap_or(frame);
        if frame < first + probe.frames {
            probe.bindings += 1;
            let order = probe.entries.len() + 1;
            let entry = probe.entries.entry(key.to_owned()).or_insert_with(|| Entry { first_order: order, ..Default::default() });
            entry.count += 1;
            entry.last_frame = frame;
            entry.depth_format = depth_format;
            entry.depth_resource = depth_resource;
            slots.clone_into(&mut entry.example);
            return None;
        }
        self.finished.store(true, Relaxed);
        guard.take().map(|probe| (first, probe))
    }
}

fn record_probe(frame: u64, slots: &[Slot], depth_resource: usize, depth_format: u32, key: &str, frames: u64) {
    if let Some((start, probe)) = PROBE.record(frame, slots, depth_resource, depth_format, key, frames) {
        let end = start + probe.frames - 1;
        let mut rows: Vec<_> = probe.entries.iter().collect();
        rows.sort_by_key(|(_, e)| (std::cmp::Reverse(e.count), e.first_order));
        let mut body = String::new();
        let _ = writeln!(
            body,
            "# Ray Reconstruction G-buffer probe: {} bindings across frames {start}..{}",
            probe.bindings,
            start + probe.frames
        );
        for (k, e) in rows {
            let _ = writeln!(
                body,
                "{}  (count={}, order={}, last_frame={}, depth={:#x} f{})",
                k, e.count, e.first_order, e.last_frame, e.depth_resource, e.depth_format
            );
            for (i, s) in e.example.iter().enumerate() {
                let _ = writeln!(
                    body,
                    "  slot {i}: res={:#x} view=f{} tex=f{} {}x{}",
                    s.resource, s.view_format, s.format, s.width, s.height
                );
            }
        }
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let path = probe_dir().join(format!("rr-gbuffer-{secs}.txt"));
        match std::fs::write(&path, body) {
            Ok(()) => tracing::info!(
                path = %path.display(),
                frames = format_args!("{start}..={end}"),
                "LARP_RR_PROBE: the G-buffer bindings written"
            ),
            Err(e) => tracing::warn!(path = %path.display(), "LARP_RR_PROBE: not written: {e}"),
        }
    }
}

/// A render target binding (`crate::draw`): its colour targets by slot,
/// its depth texture and format. `complete`: every slot the title named is
/// there (a missing record shifts the host's slots: shown to a probe, never
/// matched).
pub(crate) fn bound(slots: &[Slot], depth_resource: usize, depth_format: u32, complete: bool) {
    let eligible = complete && depth_resource != 0 && super::ready();
    let map = tracking_map(slots.len(), eligible, super::map);
    let want_probe = probe_frames();
    if map.is_none() && want_probe.is_none() {
        return;
    }
    let frame = crate::queue::presented() + 1;
    static LOGGED: AtomicBool = AtomicBool::new(false);
    let key = should_format_pass_key(LOGGED.load(Relaxed), want_probe.is_some()).then(|| {
        let formats: SmallVec<[u32; 8]> = slots.iter().map(|s| if s.resource == 0 { 0 } else { s.view_format }).collect();
        pass_key(&formats)
    });
    if let Some(map) = map
        && let Some(size) = fits(slots, map, depth_resource != 0)
    {
        if !LOGGED.swap(true, Relaxed) {
            let slot_desc: Vec<(usize, u32, u32)> =
                slots.iter().enumerate().map(|(i, s)| (i, s.view_format, s.format)).collect();
            tracing::info!(
                pass = %key.as_deref().unwrap_or_default(),
                ?size,
                slots = ?slot_desc,
                "Ray Reconstruction: the title's G-buffer pass found (said once)"
            );
        }
        LATEST.lock().unwrap_or_else(|e| e.into_inner()).record(Bound {
            frame,
            slots: slots.iter().map(|s| s.resource).collect(),
            size,
        });
    }
    if let (Some(frames), Some(key)) = (want_probe, &key) {
        record_probe(frame, slots, depth_resource, depth_format, key, frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(format: u32, width: u64, height: u32) -> Slot {
        Slot { resource: format as usize, view_format: format, format, width, height }
    }

    #[test]
    fn tracking_needs_eligibility_and_the_maps_slot_count() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let configured = || Some(Ok(&map));
        assert!(tracking_map(6, false, || panic!("not asked when not eligible")).is_none());
        assert_eq!(tracking_map(6, true, configured), Some(&map));
        assert!(tracking_map(5, true, configured).is_none());
        assert!(tracking_map(7, true, configured).is_none());
        assert!(tracking_map(6, true, || None).is_none());
        assert!(tracking_map(6, true, || Some(Err("invalid"))).is_none());
    }

    #[test]
    fn the_titles_gbuffer_binding_fits_the_built_in_map() {
        let map = Map::parse(super::super::BUILT_IN).unwrap();
        let mut slots = [29, 28, 28, 28, 34, 28].map(|f| slot(f, 1280, 720));
        assert_eq!(fits(&slots, &map, true), Some([1280, 720]));
        assert_eq!(fits(&slots, &map, false), None, "no depth: not the pass");
        // The decals' six RGBA8 targets: slot 4 is not RG16F.
        slots[4] = slot(28, 1280, 720);
        assert_eq!(fits(&slots, &map, true), None);
        // A guide slot of another size: not one pass.
        let mut slots = [29, 28, 28, 28, 34, 28].map(|f| slot(f, 1280, 720));
        slots[2].width = 640;
        assert_eq!(fits(&slots, &map, true), None);
        // A slot the map does not read may be of any size.
        let mut slots = [29, 28, 28, 28, 34, 28].map(|f| slot(f, 1280, 720));
        slots[5].width = 640;
        assert_eq!(fits(&slots, &map, true), Some([1280, 720]));
    }

    #[test]
    fn separate_roughness_must_match_size_but_unused_targets_need_only_match_format() {
        let map = Map::parse("pass:10/28/41/34,albedo:1,specular:1,normals:0,roughness:2").unwrap();
        let mut slots = [10, 28, 41, 34].map(|f| slot(f, 1280, 720));
        slots[3].width = 640;
        assert_eq!(fits(&slots, &map, true), Some([1280, 720]));
        slots[3].view_format = 28;
        assert_eq!(fits(&slots, &map, true), None);
        slots[3].view_format = 34;
        slots[2].width = 640;
        assert_eq!(fits(&slots, &map, true), None);
        for s in &mut slots {
            s.width = u64::from(u32::MAX) + 1;
        }
        assert_eq!(fits(&slots, &map, true), None);
        for s in &mut slots {
            s.width = 0;
        }
        assert_eq!(fits(&slots, &map, true), None);
    }

    #[test]
    fn mapped_slots_keep_their_nulls() {
        let map = Map::parse("pass:10/_/28/34,albedo:2,specular:2,normals:0,roughness:0a,specmv:3").unwrap();
        let mut slots = [10, 0, 28, 34].map(|f| slot(f, 1280, 720));
        slots[1] = Slot::NULL;
        assert_eq!(fits(&slots, &map, true), Some([1280, 720]));
        assert_eq!(fits(&slots[..3], &map, true), None);
        slots[1].resource = 1;
        assert_eq!(fits(&slots, &map, true), None);
        slots[1].resource = 0;
        slots[3].height = 360;
        assert_eq!(fits(&slots, &map, true), None);
    }

    #[test]
    fn a_slot_takes_its_views_format_or_its_textures() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        let desc = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT(27), Width: 1280, Height: 720, ..Default::default() };
        assert_eq!(Slot::of(7, 29, &desc), Slot { resource: 7, view_format: 29, format: 27, width: 1280, height: 720 });
        assert_eq!(Slot::of(7, 0, &desc).view_format, 27);
    }

    #[test]
    fn a_completed_probe_detaches_its_samples_and_cannot_restart() {
        let capture = Capture::default();
        let slots = [slot(28, 1280, 720); 3];
        assert!(capture.record(1, &slots[..2], 1, 40, "small", 2).is_none());
        let mut small = slots;
        small[2].width = 639;
        assert!(capture.record(2, &small, 1, 40, "small", 2).is_none());
        assert!(capture.record(5, &slots, 1, 40, "main", 2).is_none());
        assert!(capture.record(5, &[], 0, 0, "depthless", 2).is_none());
        assert!(capture.record(6, &slots, 2, 40, "main", 2).is_none());
        let (first, report) = std::thread::scope(|scope| {
            let finish = || capture.record(7, &[], 0, 0, "later", 2);
            let other = scope.spawn(finish);
            finish().xor(other.join().unwrap()).expect("exactly one report")
        });
        assert_eq!((first, report.bindings), (5, 3));
        assert_eq!(report.entries.len(), 2);
        assert_eq!(report.entries["depthless"].first_order, 2);
        assert_eq!(report.entries["main"].count, 2);
        assert_eq!(report.entries["main"].example, slots);
        assert_eq!(report.entries["main"].depth_resource, 2);
        assert!(capture.finished.load(Relaxed));
        assert!(capture.record(8, &slots, 1, 40, "late", 2).is_none());
        assert!(capture.probe.lock().unwrap().is_none());
    }

    #[test]
    fn a_reset_keeps_only_the_frame_asked() {
        let mut cache = SizeCache::default();
        let (main, aux) = ([1920, 1080], [1280, 720]);
        cache.record(Bound { frame: 12, slots: smallvec::smallvec![1], size: main });
        cache.record(Bound { frame: 13, slots: smallvec::smallvec![2], size: aux });
        cache.reset(Some(13));
        assert!(cache.latest_for(main).is_none());
        assert_eq!(cache.latest_for(aux).unwrap().frame, 13);
        cache.reset(None);
        assert!(cache.latest().is_none());
    }

    #[test]
    fn a_cut_keeps_the_newest_fresh_frame_and_never_extends_it() {
        let mut cache = SizeCache::default();
        assert_eq!(cache.camera_cut(10, 4), None);
        for (frame, width) in [(11, 900), (12, 1920), (12, 1280)] {
            cache.record(Bound { frame, size: [width, 720], slots: smallvec::smallvec![1] });
        }
        assert_eq!(cache.camera_cut(13, 4), Some(12));
        assert!(cache.latest_for([900, 720]).is_none());
        assert!(cache.latest_for([1920, 720]).is_some());
        assert!(cache.latest_for([1280, 720]).is_some());
        assert_eq!(cache.camera_cut(16, 4), Some(12));
        assert_eq!(cache.camera_cut(17, 4), None);
        assert!(cache.latest().is_none());
    }

    #[test]
    fn another_size_does_not_replace_the_main_one() {
        let mut cache = SizeCache::default();
        cache.record(Bound { frame: 100, slots: smallvec::smallvec![1, 2, 3], size: [1280, 720] });
        cache.record(Bound { frame: 100, slots: smallvec::smallvec![9, 8, 7], size: [1024, 1024] });
        let main = cache.latest_for([1280, 720]).expect("the main size kept");
        assert_eq!(main.slots.as_slice(), &[1, 2, 3]);
        assert!(cache.latest_for([1920, 1080]).is_none());
    }

    #[test]
    fn the_same_size_is_replaced_and_the_oldest_size_goes_past_the_most() {
        let mut cache = SizeCache::default();
        cache.record(Bound { frame: 10, slots: smallvec::smallvec![1], size: [1280, 720] });
        cache.record(Bound { frame: 11, slots: smallvec::smallvec![2], size: [1280, 720] });
        let updated = cache.latest_for([1280, 720]).unwrap();
        assert_eq!((updated.frame, updated.slots.as_slice()), (11, &[2][..]));
        for i in 1..=MAX_CACHED_SIZES {
            cache.record(Bound { frame: 20 + i as u64, slots: smallvec::smallvec![i], size: [640 + i as u32, 480] });
        }
        assert!(cache.latest_for([1280, 720]).is_none(), "the oldest size goes");
    }

    #[test]
    fn the_key_is_formatted_only_for_the_first_match_or_a_probe() {
        assert!(should_format_pass_key(false, false));
        assert!(should_format_pass_key(false, true));
        assert!(should_format_pass_key(true, true));
        assert!(!should_format_pass_key(true, false));
        assert_eq!(pass_key(&[29, 0, 34]), "pass:29/_/34");
    }
}
