//! DLSS Ray Reconstruction (NGX `SuperSamplingDenoising`, feature 13) in
//! place of DLSS Super Resolution, with `LARP_RR=1` (off by default).
//! Ported from vodka v0.9.0-rc.3 (`crates/larp-gpu/src/rr.rs`, its PR #930
//! and later fixes), onto this engine's DLSS path (`crate::dlss`).
//!
//! Ray Reconstruction denoises and upscales in one pass, and needs guides
//! the title does not hand its FidelityFX upscaler: diffuse albedo,
//! specular albedo, world normals and roughness. They come from the title's
//! own G-buffer, found where its deferred pass binds it
//! ([`gbuffer::bound`], from `crate::draw`'s `OMSetRenderTargets`): six
//! colour targets with depth, `[29, 28, 28, 28, 34, 28]` (vodka's map
//! [`BUILT_IN`]; larp-more-better v0.8.0's `gbuffer.rs` reads the same set
//! and encodings from the title's pixel shaders):
//!
//! - 0, RGBA8 sRGB: the diffuse albedo;
//! - 1, RGBA8: red the smoothness (`1 - roughness`), green, blue and alpha
//!   a 24-bit octahedral world normal, 12 bits a side;
//! - 2, RGBA8: the specular reflectance F0, stored as
//!   `x = sqrt(1 - sqrt(1 - F0))`, so `F0 = x^2 (2 - x^2)`.
//!
//! A compute pass of ours ([`convert`]) turns them into the linear guides
//! NGX takes (RGBA16F, render size), with the specular albedo integrated
//! over the hemisphere (`EnvBRDFApprox2`). The camera's rotation and
//! position come from the constants of one of the title's compute programs
//! ([`note_view`]), and the reflections' hit distance from a texture another
//! one reads ([`note_hit_distance`]), both found by program hash
//! (`crate::pipeline::host::ByProgram`).
//!
//! Nothing here changes a translation: the guides are read at run time from
//! the title's targets, so the shader cache's keys are as they were.
//!
//! Whenever the guides are missing or stale (menus, loading), NGX refuses
//! the feature, or an evaluation fails, the dispatch goes to DLSS Super
//! Resolution as before ([`fallback`]); 30 refusals of the evaluation in a
//! row give Ray Reconstruction up for the run.

mod convert;
pub(crate) mod gbuffer;
pub(crate) mod water;

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::host::HostList;

/// The G-buffer map used unless `LARP_RR_GBUFFER` names another: the pass's
/// colour formats, then which slot holds each guide and how it is encoded.
pub const BUILT_IN: &str = "pass:29/28/28/28/34/28,albedo:0,specular:2f0sq,normals:1oct24,roughness:1gloss";

/// FidelityFX's context flag: the colour is linear HDR.
const FFX_HDR: u32 = 1 << 0;
/// Evaluations refused in a row before Ray Reconstruction is given up.
const GIVE_UP_AFTER: u64 = 30;

/// The most title frames a G-buffer binding stays good for an upscaling:
/// the guides are title addresses, not resource identities, and a target
/// rebuilt in between would be another texture.
const MAX_FRESH_FRAMES: u64 = 4;

/// `LARP_RR_FRESH_FRAMES`: a shorter life for a binding (1 to 4 frames);
/// anything else is the longest.
fn guide_age_limit(value: &str) -> u64 {
    value.trim().parse::<u64>().unwrap_or(MAX_FRESH_FRAMES).clamp(1, MAX_FRESH_FRAMES)
}

fn fresh_frames() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| guide_age_limit(&std::env::var("LARP_RR_FRESH_FRAMES").unwrap_or_default()))
}

static GIVEN_UP: AtomicBool = AtomicBool::new(false);
static FAILED_IN_A_ROW: AtomicU64 = AtomicU64::new(0);
/// Since the start: Ray Reconstruction evaluations that succeeded, and
/// dispatches that went to Super Resolution while it was asked.
static USED: AtomicU64 = AtomicU64::new(0);
static FELL_BACK: AtomicU64 = AtomicU64::new(0);
/// Which denoiser took the last dispatch: 0 none yet, 1 SR, 2 RR.
static LAST_TAKEN: AtomicU8 = AtomicU8::new(0);
static SWITCHES: AtomicU64 = AtomicU64::new(0);
/// The reflections' hit distance texture and the camera, with the frame
/// they were seen in.
static HIT: Mutex<Option<(Noted, u64)>> = Mutex::new(None);
static VIEW: Mutex<Option<(View, u64)>> = Mutex::new(None);
/// The view constants noted so far ([`view_noted`]).
static VIEWS_NOTED: AtomicU64 = AtomicU64::new(0);
/// Why the last dispatch went to Super Resolution, for the periodic line.
static LAST_REASON: Mutex<String> = Mutex::new(String::new());

/// A texture of the title's to be read later in the frame: its address, and the host copy it had
/// when noted, since the address of one released can be another's by then.
#[derive(Clone)]
pub(crate) struct Noted {
    resource: usize,
    copy: std::sync::Weak<crate::resource::HostTexture>,
}

impl Noted {
    pub(crate) fn of(resource: usize) -> Option<Noted> {
        let held = crate::resource::held_texture(resource)?;
        let copy = std::sync::Arc::downgrade(&crate::resource::host_copy_made(held.get())?);
        Some(Noted { resource, copy })
    }

    /// Its host copy, held for `list`, if it is still the same texture and `list` has not left it
    /// in a layout no shader reads. What submitted lists say of the layout is no reason to do
    /// without it: those recorded but not submitted yet are not seen here.
    fn texture(&self, list: &HostList, name: &str, held: &mut Vec<crate::resource::Held>) -> Result<ID3D12Resource, String> {
        let texture = prepared_texture(list, self.resource, name, held, [1, 1])?;
        let copy = self.copy.upgrade().filter(|copy| copy.texture == texture).ok_or_else(|| format!("{name}: another texture now"))?;
        let layout = list.layout_of_now(&copy, 0);
        let readable = |layout| crate::barriers::holds(layout, crate::barriers::ACCESS_SHADER_RESOURCE);
        // One of the layer's own rests: its use above queued what makes it readable.
        if copy.rest().is_some() || layout == copy.layout_of(0) || layout.is_some_and(readable) {
            Ok(texture)
        } else {
            Err(format!("{name}: in layout {layout:?}, not one to read"))
        }
    }
}

/// A switch's value read as on or off: `1`, `on`, `true`, `yes` (any
/// case, spaces around) are on, `0`, `off`, `false`, `no` off, anything
/// else neither.
fn switch_word(value: Option<&str>) -> Option<bool> {
    let v = value?.trim();
    if ["1", "on", "true", "yes"].iter().any(|w| v.eq_ignore_ascii_case(w)) {
        Some(true)
    } else if ["0", "off", "false", "no"].iter().any(|w| v.eq_ignore_ascii_case(w)) {
        Some(false)
    } else {
        None
    }
}

fn env_flag(name: &str) -> Option<bool> {
    switch_word(std::env::var(name).ok().as_deref())
}

/// `LARP_RR`: Ray Reconstruction asked for (off unless on; read once).
pub fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("LARP_RR").unwrap_or(false))
}

/// Asked, NGX has the feature, and it was not given up.
pub(crate) fn ready() -> bool {
    asked() && crate::live::rr() && crate::dlss::rr_available() && !GIVEN_UP.load(Relaxed)
}

/// The start's line: on or off, and why.
pub(crate) fn start_line(available: Result<String, String>) -> String {
    let value = std::env::var("LARP_RR").unwrap_or_default();
    match (asked(), available) {
        (false, _) if value.trim().is_empty() => {
            "Ray Reconstruction (LARP_RR): off, not asked; DLSS Super Resolution upscales".to_owned()
        }
        (false, _) => format!(
            "Ray Reconstruction (LARP_RR={}): off, not asked; DLSS Super Resolution upscales",
            value.trim()
        ),
        (true, Ok(found)) => format!(
            "Ray Reconstruction (LARP_RR=1): on, preset {}, G-buffer map {}; {found}; DLSS Super Resolution \
             takes any dispatch it cannot",
            preset_name(preset()),
            map_said()
        ),
        (true, Err(why)) => format!("Ray Reconstruction (LARP_RR=1): off, {why}; DLSS Super Resolution upscales"),
    }
}

fn map_said() -> String {
    match map() {
        None => "none (LARP_RR_GBUFFER=none)".to_owned(),
        Some(Err(why)) => format!("invalid ({why})"),
        Some(Ok(_)) if std::env::var("LARP_RR_GBUFFER").is_ok() => "from LARP_RR_GBUFFER".to_owned(),
        Some(Ok(_)) => "built in".to_owned(),
    }
}

/// The periodic line's text: how often Ray Reconstruction ran and fell
/// back since the start, and why it last fell back.
pub(crate) fn counts_line() -> String {
    let reason = LAST_REASON.lock().unwrap_or_else(|e| e.into_inner()).clone();
    format!(
        "Ray Reconstruction (LARP_RR): used {} times, fell back to DLSS SR {} times, given up {}, {} switches between \
         them; last fallback: {}",
        USED.load(Relaxed),
        FELL_BACK.load(Relaxed),
        if GIVEN_UP.load(Relaxed) { "yes (NGX refused 30 evaluations in a row)" } else { "no" },
        SWITCHES.load(Relaxed),
        if reason.is_empty() { "none" } else { reason.as_str() },
    )
}

/// The period of [`report_now`].
const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

/// True at most once every [`REPORT_EVERY`], while it is asked and NGX has
/// it (the start's line says why not otherwise): the caller says
/// [`counts_line`].
pub(crate) fn report_now() -> bool {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    if !asked() || !crate::dlss::rr_available() {
        return false;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    match *last {
        Some(at) if now.duration_since(at) < REPORT_EVERY => false,
        _ => {
            *last = Some(now);
            true
        }
    }
}

const PRESET_E: u32 = 5;
const PRESET_F: u32 = 6;
/// Preset F asks a driver of 580.00 or later (vodka v0.9.0-rc.3 07f9db808).
const PRESET_F_MIN_DRIVER: u32 = 58000;
/// Preset F also asks `nvngx_dlssd.dll` 310.9 or later: vodka rc.3 ships
/// 310.9.16, and 310.5.2.0 crashes making the feature with F (a read of 0
/// in nvngx_dlssd.dll, measured 21/12), E there works.
const PRESET_F_MIN_RUNTIME: [u16; 4] = [310, 9, 0, 0];

/// Why E is asked in place of F.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NotF {
    /// The NVIDIA driver's version, below 580.00.
    Driver(u32),
    /// `nvngx_dlssd.dll`'s version, below 310.9, or none read.
    Runtime(Option<[u16; 4]>),
}

/// `LARP_RR_PRESET`'s preset for the feature (read once): F by default, E
/// with an NVIDIA driver below 580.00 or an `nvngx_dlssd.dll` below 310.9.
pub(crate) fn preset() -> u32 {
    if let Some(live) = crate::live::rr_preset() {
        return live;
    }
    static PRESET: OnceLock<u32> = OnceLock::new();
    *PRESET.get_or_init(|| {
        let raw = std::env::var("LARP_RR_PRESET").unwrap_or_default();
        let driver = || crate::host::host().and_then(|h| h.nvidia_driver_version());
        let (preset, fallback) = preset_for(&raw, driver, crate::dlss::rr_runtime_version);
        match fallback {
            Some(NotF::Driver(version)) => tracing::warn!(
                "Ray Reconstruction: NVIDIA driver {}.{:02} is below 580.00, preset E is asked in place of F",
                version / 100,
                version % 100
            ),
            Some(NotF::Runtime(Some(v))) => tracing::info!(
                "Ray Reconstruction: nvngx_dlssd.dll {}.{}.{}.{} is below 310.9 and has no preset F, preset E is asked \
                 in place of it (LARP_RR_PRESET names another)",
                v[0],
                v[1],
                v[2],
                v[3]
            ),
            Some(NotF::Runtime(None)) => tracing::info!(
                "Ray Reconstruction: nvngx_dlssd.dll's version not read, preset E is asked in place of F \
                 (LARP_RR_PRESET names another)"
            ),
            None => {}
        }
        preset
    })
}

/// The preset asked by `raw` and, where E is asked in place of F, why: a
/// driver below 580.00 (an unknown one, none read as under Wine, keeps F),
/// or a runtime below 310.9 or of no version read.
fn preset_for(
    raw: &str,
    driver: impl FnOnce() -> Option<u32>,
    runtime: impl FnOnce() -> Option<[u16; 4]>,
) -> (u32, Option<NotF>) {
    let requested = match raw.trim().to_ascii_lowercase().as_str() {
        "default" => return (0, None),
        "a" => 1,
        "b" => 2,
        "c" => 3,
        "d" => 4,
        "e" => PRESET_E,
        "g" => 7,
        "j" => 10,
        "k" => 11,
        "l" => 12,
        "m" => 13,
        _ => PRESET_F,
    };
    if requested != PRESET_F {
        return (requested, None);
    }
    match runtime() {
        Some(v) if v >= PRESET_F_MIN_RUNTIME => {}
        other => return (PRESET_E, Some(NotF::Runtime(other))),
    }
    match driver() {
        Some(v) if v != 0 && v < PRESET_F_MIN_DRIVER => (PRESET_E, Some(NotF::Driver(v))),
        _ => (PRESET_F, None),
    }
}

pub(crate) fn preset_name(preset: u32) -> String {
    match preset {
        0 => "NGX's default".to_owned(),
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Roughness {
    /// In the normals' texture's alpha.
    Packed,
    Slot(usize),
    /// `1 - ` the slot's red.
    Gloss(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Normals {
    Plain,
    /// 24-bit octahedral in green, blue and alpha.
    Oct24,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Specular {
    /// The specular albedo itself.
    Albedo,
    /// F0, integrated over the hemisphere here.
    F0,
    /// F0 stored as `sqrt(1 - sqrt(1 - F0))`.
    F0Squared,
}

/// Which slots of the title's G-buffer pass hold the guides, and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Map {
    /// The pass's colour formats by slot (0: a null slot).
    pub pass: Vec<u32>,
    pub albedo: usize,
    pub specular: usize,
    pub specular_kind: Specular,
    pub normals: usize,
    pub normals_kind: Normals,
    pub roughness: Roughness,
    pub specular_motion: Option<usize>,
}

fn slot_and_suffix(key: &str, value: &str) -> Result<(usize, String), String> {
    let digits = value.chars().take_while(char::is_ascii_digit).count();
    let slot = value[..digits].parse::<usize>().map_err(|_| format!("{key}: `{value}` is not a slot number"))?;
    Ok((slot, value[digits..].trim().to_ascii_lowercase()))
}

impl Map {
    pub(crate) fn parse(spec: &str) -> Result<Map, String> {
        let mut pass = None;
        let (mut albedo, mut specular, mut normals, mut roughness, mut specular_motion) = (None, None, None, None, None);
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once(':').ok_or_else(|| format!("`{part}` is not key:value"))?;
            let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
            let plain = |v: &str| match slot_and_suffix(&key, v)? {
                (n, s) if s.is_empty() => Ok(n),
                (_, s) => Err(format!("{key}: `{s}` after the slot means nothing here")),
            };
            match key.as_str() {
                "pass" => {
                    let formats = value
                        .split('/')
                        .map(|f| match f.trim() {
                            "_" => Ok(0),
                            f => f.parse::<u32>().map_err(|_| format!("pass: `{f}` is not a format number")),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    pass = Some(formats);
                }
                "albedo" => albedo = Some(plain(value)?),
                "specular" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Specular::Albedo,
                        "f0" => Specular::F0,
                        "f0sq" => Specular::F0Squared,
                        _ => return Err(format!("specular: `{s}` is not f0 or f0sq")),
                    };
                    specular = Some((n, kind));
                }
                "normals" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    let kind = match s.as_str() {
                        "" => Normals::Plain,
                        "oct24" => Normals::Oct24,
                        _ => return Err(format!("normals: `{s}` is not oct24")),
                    };
                    normals = Some((n, kind));
                }
                "roughness" => {
                    let (n, s) = slot_and_suffix(&key, value)?;
                    if !matches!(s.as_str(), "" | "a" | "gloss") {
                        return Err(format!("roughness: `{s}` is not a or gloss"));
                    }
                    roughness = Some((n, s));
                }
                "specmv" => specular_motion = Some(plain(value)?),
                _ => return Err(format!("unknown key `{key}`")),
            }
        }
        let missing = |name: &str| format!("no {name}");
        let pass = pass.ok_or_else(|| missing("pass"))?;
        let albedo = albedo.ok_or_else(|| missing("albedo"))?;
        let (specular, specular_kind) = specular.ok_or_else(|| missing("specular"))?;
        let (normals, normals_kind) = normals.ok_or_else(|| missing("normals"))?;
        let (rough_slot, how) = roughness.ok_or_else(|| missing("roughness"))?;
        let red_free = normals_kind == Normals::Oct24;
        let roughness = match (how.as_str(), rough_slot == normals) {
            ("a", true) if red_free => return Err(format!("roughness:{rough_slot}a conflicts with oct24 normals")),
            ("a", true) => Roughness::Packed,
            ("a", false) => return Err(format!("roughness:{rough_slot}a must match normals slot ({normals})")),
            (_, true) if !red_free => return Err(format!("roughness:{rough_slot} collides with plain normals")),
            ("gloss", _) => Roughness::Gloss(rough_slot),
            _ => Roughness::Slot(rough_slot),
        };
        let map = Map { pass, albedo, specular, specular_kind, normals, normals_kind, roughness, specular_motion };
        for (name, slot) in map.slots() {
            match map.pass.get(slot) {
                None => return Err(format!("{name}:{slot}: slot past pass length {}", map.pass.len())),
                Some(0) => return Err(format!("{name}:{slot}: null slot")),
                Some(_) => {}
            }
        }
        Ok(map)
    }

    fn slots(&self) -> impl Iterator<Item = (&'static str, usize)> {
        let roughness = match self.roughness {
            Roughness::Packed => None,
            Roughness::Slot(s) | Roughness::Gloss(s) => Some(("roughness", s)),
        };
        [("albedo", self.albedo), ("specular", self.specular), ("normals", self.normals)]
            .into_iter()
            .chain(roughness)
            .chain(self.specular_motion.map(|s| ("specmv", s)))
    }

    fn roughness_slot(&self) -> usize {
        match self.roughness {
            Roughness::Packed => self.normals,
            Roughness::Slot(s) | Roughness::Gloss(s) => s,
        }
    }

    /// Whether the targets need the conversion pass (any encoding NGX does
    /// not take as it is).
    pub(crate) fn converts(&self) -> bool {
        self.normals_kind != Normals::Plain
            || self.specular_kind != Specular::Albedo
            || matches!(self.roughness, Roughness::Gloss(_))
            || self.roughness_slot() == self.normals && self.roughness != Roughness::Packed
            || self.pass.get(self.albedo).is_some_and(|&f| srgb(f))
    }

    fn plain_normals_refused(&self, format: u32) -> Option<String> {
        (self.normals_kind == Normals::Plain && !matches!(format, 2 | 6 | 10))
            .then(|| format!("format {format} is not RGB16F, RGBA16F or RGBA32F"))
    }
}

/// `LARP_RR_GBUFFER`, or [`BUILT_IN`]; `none` turns the guides off.
fn map() -> Option<Result<&'static Map, &'static str>> {
    static MAP: OnceLock<Option<Result<Map, String>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let raw = std::env::var("LARP_RR_GBUFFER").ok();
        let spec = raw.as_deref().unwrap_or(BUILT_IN).trim();
        if spec.eq_ignore_ascii_case("none") { None } else { Some(Map::parse(spec)) }
    })
    .as_ref()
    .map(|r| r.as_ref().map_err(String::as_str))
}

fn srgb(format: u32) -> bool {
    matches!(format, 29 | 72 | 75 | 78 | 91 | 93 | 99)
}

/// Whether a DXGI format number is a typeless one (a view names the type).
pub(crate) fn typeless(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 83 | 90 | 92 | 94 | 97)
}

/// The camera, from the title's view constants: world to view (row
/// vectors, `v * M`), view to world, position and the projection's scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View {
    pub world_to_view: [[f32; 4]; 4],
    pub view_to_world: [[f32; 4]; 4],
    pub position: [f32; 3],
    pub scale: [f32; 2],
    /// The projection's own jitter, in clip space ([`View::jitter_pixels`]).
    pub jitter: [f32; 2],
}

impl View {
    /// From the first 51 words of the view constants: a rotation at 0, its
    /// inverse at 32, the projection at 16 (its scales at 16 and 21, its
    /// jitter at 24 and 25), and at 48 the world's origin from the camera:
    /// the position with its signs turned (larp-more-better 0.8.1 reads it
    /// so; as it stands it puts the camera on the other side of the world's
    /// origin, and its moves the wrong way round). None where the rotation
    /// is not one.
    pub(crate) fn of_constants(words: &[u32]) -> Option<View> {
        if words.len() < 51 {
            return None;
        }
        let w = |i: usize| f32::from_bits(words[i]);
        let block = |at: usize| -> [[f32; 4]; 4] { std::array::from_fn(|r| std::array::from_fn(|c| w(at + r * 4 + c))) };
        let (rotation, inverse) = (block(0), block(32));
        let dot = |a: &[f32; 4], b: &[f32; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let rotation_rows = (0..3).all(|i| {
            (0..3).all(|j| (dot(&rotation[i], &rotation[j]) - f32::from(u8::from(i == j))).abs() < 1e-3) && rotation[i][3] == 0.0
        });
        let no_translation = rotation[3] == [0.0, 0.0, 0.0, 1.0] && inverse[3] == [0.0, 0.0, 0.0, 1.0];
        let transposed = (0..3).all(|i| (0..3).all(|j| (rotation[i][j] - inverse[j][i]).abs() < 1e-4));
        let scale = [w(16), w(21)].map(|s| if s.is_finite() && s > 0.0 { s } else { 0.0 });
        if !(rotation_rows && no_translation && transposed) {
            return None;
        }
        let position = [w(48), w(49), w(50)].map(|offset| -offset);
        if !position.iter().all(|p| p.is_finite()) {
            return None;
        }
        let mut world_to_view = rotation;
        // Row vectors: row 3 holds `-position * R`, so `[position, 1] * M` is the origin.
        for j in 0..3 {
            world_to_view[3][j] = -(position[0] * rotation[0][j] + position[1] * rotation[1][j] + position[2] * rotation[2][j]);
        }
        world_to_view[3][3] = 1.0;
        Some(View { world_to_view, view_to_world: inverse, position, scale, jitter: [w(24), w(25)] })
    }

    /// From the title's camera record (rows right, up, back and position).
    pub(crate) fn of_camera(camera: &crate::dlssfg::Camera) -> View {
        let m = &camera.matrix;
        let position = [m[3][0], m[3][1], m[3][2]];
        let (mut view_to_world, mut world_to_view) = ([[0.0; 4]; 4], [[0.0; 4]; 4]);
        for i in 0..3 {
            for j in 0..3 {
                view_to_world[i][j] = m[i][j];
                world_to_view[j][i] = m[i][j];
            }
            world_to_view[3][i] = -(0..3).map(|j| f64::from(position[j]) * f64::from(m[i][j])).sum::<f64>() as f32;
        }
        (view_to_world[3][3], world_to_view[3][3]) = (1.0, 1.0);
        let up = 1.0 / (camera.fov_degrees.to_radians() / 2.0).tan();
        View { world_to_view, view_to_world, position, scale: [up / camera.aspect, up], jitter: [0.0; 2] }
    }

    /// The jitter in pixels of a render of this size, as the title gives it
    /// to its upscaler.
    pub(crate) fn jitter_pixels(&self, render: [u32; 2]) -> [f32; 2] {
        [self.jitter[0] * render[0] as f32 * -0.5, self.jitter[1] * render[1] as f32 * 0.5]
    }
}

/// A dispatch of the title's program that holds the view constants
/// (`crate::draw`): its first 120 words.
pub(crate) fn note_view(words: &[u32]) {
    if let Some(view) = View::of_constants(words) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                forward = ?view.view_to_world[2],
                position = ?view.position,
                "Ray Reconstruction: the camera's view found in the title's constants (said once)"
            );
        }
        let mut noted = VIEW.lock().unwrap_or_else(|e| e.into_inner());
        *noted = Some((view, crate::queue::presented() + 1));
        VIEWS_NOTED.fetch_add(1, Relaxed);
    }
}

/// The view constants last noted and their number, from 1: the same number
/// again, and none came since (`crate::fgcamera`).
pub(crate) fn view_noted() -> Option<(View, u64)> {
    let noted = VIEW.lock().unwrap_or_else(|e| e.into_inner());
    noted.map(|(view, _)| (view, VIEWS_NOTED.load(Relaxed)))
}

/// A dispatch of the title's program that reads the reflections' hit
/// distance (`crate::draw`): the texture's address.
pub(crate) fn note_hit_distance(resource: usize) {
    if let Some(noted) = Noted::of(resource) {
        *HIT.lock().unwrap_or_else(|e| e.into_inner()) = Some((noted, crate::queue::presented() + 1));
    }
}

/// Whether `LARP_RR_<name>=0` turns a part of the guides off (read once).
fn turned_off(cell: &OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| env_flag(name) == Some(false))
}

fn camera_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_CAMERA")
}

fn translation_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_TRANSLATION")
}

/// Whether the guides are to have the title's water ([`water`]).
pub(crate) fn wants_water() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    ready() && !turned_off(&OFF, "LARP_RR_WATER")
}

fn hit_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    turned_off(&OFF, "LARP_RR_HIT")
}

fn view(picture: Option<View>, fresh: &std::ops::RangeInclusive<u64>) -> Option<View> {
    if camera_off() {
        return None;
    }
    let seen = || {
        let (view, frame) = (*VIEW.lock().unwrap_or_else(|e| e.into_inner()))?;
        fresh.contains(&frame).then_some(view)
    };
    let mut v = picture.or_else(seen)?;
    if translation_off() {
        v.world_to_view[3] = [0.0, 0.0, 0.0, 1.0];
    }
    Some(v)
}

/// Whether a dispatch has been upscaled by either (a probe waits for one).
fn has_evaluated() -> bool {
    LAST_TAKEN.load(Relaxed) != 0
}

/// A dispatch was upscaled, by Ray Reconstruction or by SR: a change of the
/// two is counted (the periodic line says how many), and said for the
/// first ten.
pub(crate) fn took(by_rr: bool) {
    let want = if by_rr { 2 } else { 1 };
    let before = LAST_TAKEN.swap(want, Relaxed);
    if before != 0 && before != want {
        let switches = SWITCHES.fetch_add(1, Relaxed) + 1;
        if switches <= 10 {
            tracing::info!(
                switches,
                to = if by_rr { "Ray Reconstruction" } else { "DLSS SR" },
                "DLSS: the denoiser changed (said for the first 10; the periodic line counts them all)"
            );
        }
    }
}

/// Has the guides' pass made on its thread, ahead of the first dispatch: one
/// that finds it still being made goes to SR.
pub(crate) fn prepare() {
    if ready()
        && let Some(host) = crate::host::host()
    {
        let _ = convert::made_for_map(&host.device);
    }
}

/// Whether the guides pack the roughness in the normals' alpha, as the
/// feature is to be made for them ([`Guides::packed`]); none without a
/// usable map.
pub(crate) fn packed_guides() -> Option<bool> {
    match map()? {
        Ok(map) => Some(map.converts() || map.roughness == Roughness::Packed),
        Err(_) => None,
    }
}

/// Ray Reconstruction cannot be used any more in this run (given up):
/// its guide textures and views go. Lists still to run keep the ones they
/// name ([`HostList::keep`]) until they have run and are reset. Said once,
/// where something was held.
pub(crate) fn release_guides() {
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Relaxed) {
        return;
    }
    if let_go() {
        tracing::info!("Ray Reconstruction: given up; its guide textures and views released");
    }
}

/// The title's frame reset took an upscaler that is not DLSS: no dispatch
/// asks for the guides until DLSS is taken again, which makes them again.
pub(crate) fn release_idle_guides() {
    if let_go() {
        tracing::info!("Ray Reconstruction: DLSS is not the upscaler; its guide textures and views released");
    }
}

fn let_go() -> bool {
    water::release();
    convert::release_targets()
}

pub(crate) fn eval_succeeded() {
    FAILED_IN_A_ROW.store(0, Relaxed);
    USED.fetch_add(1, Relaxed);
}

/// NGX did not make the feature: this dispatch goes to SR (the caller keeps
/// the refused request so as not to ask it again).
pub(crate) fn creation_failed() {
    fallback("NGX could not create the Ray Reconstruction feature");
}

/// The camera cut and target rebuilds: the addresses seen are forgotten,
/// except those of the frame `keep_frame`.
pub(crate) fn reset_guides(keep_frame: Option<u64>) {
    gbuffer::reset(keep_frame);
    let _ = HIT.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame)| Some(*frame) != keep_frame);
    let _ = VIEW.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(_, frame)| Some(*frame) != keep_frame);
    water::forget(|frame| Some(frame) != keep_frame);
}

/// An evaluation failed with NGX's `code`: this dispatch goes to SR, and
/// [`GIVE_UP_AFTER`] in a row give Ray Reconstruction up for the run.
pub(crate) fn eval_failed(code: u32) {
    fallback(&format!("NGX refused to evaluate Ray Reconstruction ({})", crate::dlss::result_text(code)));
    if FAILED_IN_A_ROW.fetch_add(1, Relaxed) + 1 >= GIVE_UP_AFTER && !GIVEN_UP.swap(true, Relaxed) {
        tracing::warn!(
            "Ray Reconstruction: NGX refused {GIVE_UP_AFTER} evaluations in a row; given up for this run, DLSS SR \
             upscales"
        );
    }
}

/// The two masks the conversion may combine into the reactive mask: the
/// title's reactive mask and its transparency and composition mask, each
/// with the format of its view.
pub(crate) type RrMasks = [Option<(ID3D12Resource, DXGI_FORMAT)>; 2];

/// What a Ray Reconstruction evaluation is given beside the upscaler's
/// own inputs.
pub(crate) struct Guides {
    pub albedo: ID3D12Resource,
    pub specular: ID3D12Resource,
    pub normals: ID3D12Resource,
    /// None: packed in the normals' alpha.
    pub roughness: Option<ID3D12Resource>,
    pub hit: Option<ID3D12Resource>,
    /// The conversion's reactive mask (the title's masks combined, or the
    /// colour's highlights where the title gives none).
    pub reactive: Option<ID3D12Resource>,
    pub specular_mv: Option<ID3D12Resource>,
    pub packed: bool,
    /// The conversion pass was recorded: the list's state is ours.
    pub converted: bool,
    pub view: Option<View>,
    _held: Vec<crate::resource::Held>,
}

/// Distinct fallback reasons said so far (a reason is said once, the
/// first [`REASONS_SAID`]).
static REASONS: Mutex<Vec<String>> = Mutex::new(Vec::new());
const REASONS_SAID: usize = 24;

/// Whether `why` is said: the first time it is seen, among the first
/// `most` distinct reasons.
fn first_seen(seen: &mut Vec<String>, why: &str, most: usize) -> bool {
    if seen.len() >= most || seen.iter().any(|s| s == why) {
        return false;
    }
    seen.push(why.to_owned());
    true
}

/// This dispatch goes to Super Resolution because of `why`: counted, kept
/// for the periodic line and said the first time it is seen.
pub(crate) fn fallback(why: &str) {
    FELL_BACK.fetch_add(1, Relaxed);
    {
        let mut last = LAST_REASON.lock().unwrap_or_else(|e| e.into_inner());
        if *last != why {
            why.clone_into(&mut last);
        }
    }
    if first_seen(&mut REASONS.lock().unwrap_or_else(|e| e.into_inner()), why, REASONS_SAID) {
        tracing::info!(
            used = USED.load(Relaxed),
            fell_back = FELL_BACK.load(Relaxed),
            "Ray Reconstruction: a dispatch goes to DLSS SR: {why} (each reason said once)"
        );
    }
}

fn missed<T>(why: &str) -> Option<T> {
    fallback(why);
    None
}

/// A G-buffer target's host copy for this list, at least `least` in size,
/// with a reference of ours on the title's texture in `held`.
fn prepared_texture(
    list: &HostList,
    resource: usize,
    name: &str,
    held: &mut Vec<crate::resource::Held>,
    least: [u32; 2],
) -> Result<ID3D12Resource, String> {
    let Some(pinned) = crate::resource::held_texture(resource) else {
        return Err(format!("{name}: texture released"));
    };
    let this = pinned.get();
    held.push(pinned);
    let Some(tex) = crate::dlss::input_resource(list, this) else {
        return Err(format!("{name}: no host copy"));
    };
    // SAFETY: a live D3D12 resource.
    let desc = unsafe { tex.GetDesc() };
    if desc.Width < u64::from(least[0]) || desc.Height < least[1] {
        return Err(format!("{name} is {}x{}, smaller than render {}x{}", desc.Width, desc.Height, least[0], least[1]));
    }
    list.keep(tex);
    Ok(tex.clone())
}

/// The `water` taken for this upscaling, for the conversion; `None` leaves every pixel as the
/// G-buffer, bound in `frame`, has it.
fn water_inputs(
    water: Option<water::Taken>,
    frame: u64,
    render: [u32; 2],
    flags: u32,
    scene_depth: Option<&ID3D12Resource>,
) -> Option<convert::Water> {
    // The pass takes the larger depth for the nearer.
    if !wants_water() || flags & crate::dlss::FFX_DEPTH_INVERTED == 0 {
        return None;
    }
    // The title draws its G-buffer first: older water is of a frame before.
    let water::Taken { surface, depth, turn, .. } = water.filter(|water| water.frame >= frame)?;
    let scene_depth = scene_depth?;
    // SAFETY: live D3D12 resource.
    let desc = unsafe { scene_depth.GetDesc() };
    let view = water::depth_view(&desc).filter(|_| desc.Width >= u64::from(render[0]) && desc.Height >= render[1])?;
    Some(convert::Water { surface, depth, turn, scene_depth: (scene_depth.clone(), view) })
}

fn said_once(why: String) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 16 && !said.contains(&why) {
        tracing::info!("Ray Reconstruction: left out of the guides: {why} (said once)");
        said.push(why);
    }
}

/// The guides for an upscaling of `render` on `list`, the conversion pass
/// recorded into it where the map asks one: none (and the reason counted)
/// where Ray Reconstruction cannot take this dispatch. `flags` are the
/// context's, `color` the colour input's host copy, `masks` the title's
/// masks the conversion may combine, `depth` the scene's depth, for the
/// water ([`water`]), none for an upscaling off the graphics queue,
/// `picture` the picture's camera where it is known (`crate::framecamera`),
/// else the constants last seen are taken.
pub(crate) fn gather(
    list: &HostList,
    render: [u32; 2],
    flags: u32,
    color: Option<&ID3D12Resource>,
    masks: &RrMasks,
    depth: Option<&ID3D12Resource>,
    picture: Option<View>,
) -> Option<Guides> {
    if !ready() {
        return None;
    }
    let taken_water = water::take(render);
    let map = match map() {
        None => return missed("LARP_RR_GBUFFER=none turns the guides off"),
        Some(Err(why)) => return missed(&format!("LARP_RR_GBUFFER is invalid: {why}")),
        Some(Ok(map)) => map,
    };
    if flags & FFX_HDR == 0 {
        return missed("the colour input is not HDR");
    }
    let now = crate::queue::presented() + 1;
    let bound = if let Some(bound) = gbuffer::latest_for(render) {
        bound
    } else if let Some(other) = gbuffer::latest() {
        return missed(&format!(
            "the G-buffer is {}x{}, the render {}x{}",
            other.size[0], other.size[1], render[0], render[1]
        ));
    } else {
        return missed(&format!("G-buffer {} not seen yet", gbuffer::pass_key(&map.pass)));
    };
    let limit = fresh_frames();
    let fresh = now.saturating_sub(limit)..=now;
    if !fresh.contains(&bound.frame) {
        return missed(&format!("G-buffer {} not bound in the last {limit} frames", gbuffer::pass_key(&map.pass)));
    }
    let mut held = Vec::new();
    let mut hit_tex = None;
    if !hit_off() {
        let noted = HIT.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((noted, frame)) = noted
            && fresh.contains(&frame)
            && let Ok(tex) = noted.texture(list, "specular hit distance", &mut held).map_err(said_once)
            // SAFETY: a live texture.
            && matches!(unsafe { tex.GetDesc() }.Format.0 as u32, 41 | 54)
        {
            hit_tex = Some(tex);
        }
    }
    let slot_tex = |slot: usize, name: &str, held: &mut Vec<crate::resource::Held>| -> Result<ID3D12Resource, String> {
        let &addr = bound.slots.get(slot).ok_or_else(|| format!("{name}: slot {slot} missing"))?;
        prepared_texture(list, addr, name, held, render)
    };
    let view = view(picture, &fresh);
    if map.converts() {
        let mut cache: Vec<(usize, ID3D12Resource)> = Vec::new();
        let mut get_slot = |slot: usize, name: &str, held: &mut Vec<crate::resource::Held>| -> Result<ID3D12Resource, String> {
            if let Some((_, t)) = cache.iter().find(|(s, _)| *s == slot) {
                return Ok(t.clone());
            }
            let t = slot_tex(slot, name, held)?;
            cache.push((slot, t.clone()));
            Ok(t)
        };
        let albedo_in = match get_slot(map.albedo, "albedo", &mut held) {
            Ok(t) => t,
            Err(why) => return missed(&why),
        };
        let normals_in = match get_slot(map.normals, "normals", &mut held) {
            Ok(t) => t,
            Err(why) => return missed(&why),
        };
        let rough_in = match get_slot(map.roughness_slot(), "roughness", &mut held) {
            Ok(t) => t,
            Err(why) => return missed(&why),
        };
        let specular_in = match get_slot(map.specular, "specular", &mut held) {
            Ok(t) => t,
            Err(why) => return missed(&why),
        };
        let inputs = [
            convert::Input { texture: &albedo_in, view_format: map.pass[map.albedo] },
            convert::Input { texture: &normals_in, view_format: map.pass[map.normals] },
            convert::Input { texture: &rough_in, view_format: map.pass[map.roughness_slot()] },
            convert::Input { texture: &specular_in, view_format: map.pass[map.specular] },
        ];
        if let Some(why) = map.plain_normals_refused(convert::view_format(&inputs[1]).0 as u32) {
            return missed(&format!("normals: {why}"));
        }
        let specular_mv = map
            .specular_motion
            .and_then(|slot| slot_tex(slot, "specular motion vectors", &mut held).ok())
            // SAFETY: a live texture.
            .filter(|t| matches!(unsafe { t.GetDesc() }.Format.0, 16 | 34));
        let water = water_inputs(taken_water, bound.frame, render, flags, depth);
        let kinds = convert::Kinds::of(map);
        let made = match convert::record(list, render, kinds, &inputs, hit_tex.as_ref(), color, view, masks, water.as_ref()) {
            Ok(m) => m,
            Err(why) => return missed(&why),
        };
        let convert::Outputs { albedo, specular, normals, hit, reactive } = made;
        return Some(Guides {
            albedo,
            specular,
            normals,
            roughness: None,
            hit,
            reactive,
            specular_mv,
            packed: true,
            converted: true,
            view,
            _held: held,
        });
    }
    let albedo = match slot_tex(map.albedo, "albedo", &mut held) {
        Ok(t) => t,
        Err(why) => return missed(&why),
    };
    let specular = match slot_tex(map.specular, "specular", &mut held) {
        Ok(t) => t,
        Err(why) => return missed(&why),
    };
    let normals = match slot_tex(map.normals, "normals", &mut held) {
        Ok(t) => t,
        Err(why) => return missed(&why),
    };
    let roughness = match map.roughness {
        Roughness::Packed => None,
        Roughness::Slot(s) | Roughness::Gloss(s) => match slot_tex(s, "roughness", &mut held) {
            Ok(t) => Some(t),
            Err(why) => return missed(&why),
        },
    };
    let specular_mv = map.specular_motion.and_then(|s| slot_tex(s, "specular motion vectors", &mut held).ok());
    let hit = hit_tex.filter(|t| {
        // SAFETY: a live texture.
        let desc = unsafe { t.GetDesc() };
        desc.Width >= u64::from(render[0]) && desc.Height >= render[1]
    });
    Some(Guides {
        albedo,
        specular,
        normals,
        roughness,
        hit,
        reactive: None,
        specular_mv,
        packed: map.roughness == Roughness::Packed,
        converted: false,
        view,
        _held: held,
    })
}

/// The extra card memory the conversion's targets take at a render size:
/// three RGBA16F guides, the R16F hit distance and the R8 reactive mask
/// (before the driver's alignment).
pub(crate) fn guide_bytes(render: [u32; 2]) -> u64 {
    let texels = u64::from(render[0]) * u64::from(render[1]);
    texels * (3 * 8 + 2 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_on_only_for_an_on_word() {
        for on in ["1", "on", " ON ", "true", "Yes"] {
            assert_eq!(switch_word(Some(on)), Some(true), "{on}");
        }
        for off in ["0", "off", "False", " no "] {
            assert_eq!(switch_word(Some(off)), Some(false), "{off}");
        }
        for neither in ["", "2", "rr", "enable"] {
            assert_eq!(switch_word(Some(neither)), None, "{neither}");
        }
        assert_eq!(switch_word(None), None);
    }

    #[test]
    fn a_guide_life_can_only_be_shortened() {
        for value in ["", "invalid", "-1", "4", "30", "600"] {
            assert_eq!(guide_age_limit(value), 4, "{value}");
        }
        assert_eq!(guide_age_limit(" 2 "), 2);
        assert_eq!(guide_age_limit("0"), 1);
    }

    #[test]
    fn the_built_in_map_is_the_titles_gbuffer() {
        let map = Map::parse(BUILT_IN).unwrap();
        assert_eq!(map.pass, vec![29, 28, 28, 28, 34, 28]);
        assert_eq!((map.albedo, map.specular, map.normals), (0, 2, 1));
        assert_eq!(
            (map.normals_kind, map.specular_kind, map.roughness),
            (Normals::Oct24, Specular::F0Squared, Roughness::Gloss(1))
        );
        assert!(map.converts());
        assert_eq!(map.roughness_slot(), 1);
    }

    #[test]
    fn maps_with_bad_slots_are_refused() {
        for (suffix, expected) in [
            ("roughness:1", "roughness:1: null slot"),
            ("roughness:3gloss", "roughness:3: slot past pass length 3"),
            ("roughness:0a,specmv:1", "specmv:1: null slot"),
            ("roughness:0a,specmv:3", "specmv:3: slot past pass length 3"),
        ] {
            let spec = format!("pass:10/_/28,albedo:2,specular:2,normals:0,{suffix}");
            assert_eq!(Map::parse(&spec).unwrap_err(), expected);
        }
        assert_eq!(Map::parse("pass:28,albedo:0,specular:0,normals:0").unwrap_err(), "no roughness");
        assert!(Map::parse("pass:28,albedo:0,specular:0x,normals:0,roughness:0a").is_err());
        assert!(Map::parse("pass:10/28,albedo:1,specular:1,normals:0oct24,roughness:0a").is_err());
    }

    #[test]
    fn a_plain_map_without_encodings_needs_no_conversion() {
        let map = Map::parse("pass:10/28,albedo:1,specular:1,normals:0,roughness:0a").unwrap();
        assert_eq!(map.roughness, Roughness::Packed);
        assert!(!map.converts());
        assert_eq!(map.plain_normals_refused(28).as_deref(), Some("format 28 is not RGB16F, RGBA16F or RGBA32F"));
        assert_eq!(map.plain_normals_refused(10), None);
    }

    #[test]
    fn preset_f_asks_driver_580_or_later() {
        let new = || Some([310, 9, 16, 0]);
        for raw in ["", " F ", "f", "nonsense"] {
            for version in [57216, 57999] {
                assert_eq!(preset_for(raw, || Some(version), new), (5, Some(NotF::Driver(version))), "{raw} {version}");
            }
            for version in [58000, 58001, 61088] {
                assert_eq!(preset_for(raw, || Some(version), new), (6, None), "{raw} {version}");
            }
            // An unknown driver (none read, or 0) keeps F.
            assert_eq!(preset_for(raw, || None, new), (6, None));
            assert_eq!(preset_for(raw, || Some(0), new), (6, None));
        }
        for (raw, hint) in [("default", 0), ("d", 4), ("E", 5), ("k", 11), ("M", 13)] {
            assert_eq!(
                preset_for(raw, || panic!("no driver needed"), || panic!("no runtime needed")),
                (hint, None),
                "{raw}"
            );
        }
        assert_eq!(preset_name(6), "F");
        assert_eq!(preset_name(0), "NGX's default");
    }

    #[test]
    fn preset_f_asks_runtime_310_9_or_later() {
        let driver = || Some(61692);
        for raw in ["", "f"] {
            // 310.5.2.0 crashed making the feature with F (21/12): E there.
            for v in [[310, 5, 2, 0], [310, 6, 0, 0], [310, 8, 99, 9], [309, 99, 0, 0]] {
                assert_eq!(preset_for(raw, driver, || Some(v)), (5, Some(NotF::Runtime(Some(v)))), "{raw} {v:?}");
            }
            assert_eq!(preset_for(raw, driver, || None), (5, Some(NotF::Runtime(None))), "{raw}");
            for v in [[310, 9, 0, 0], [310, 9, 16, 0], [311, 0, 0, 0]] {
                assert_eq!(preset_for(raw, driver, || Some(v)), (6, None), "{raw} {v:?}");
            }
        }
        // A named preset is asked whatever the runtime.
        assert_eq!(preset_for("e", driver, || Some([310, 5, 2, 0])), (5, None));
        assert_eq!(preset_for("k", driver, || Some([310, 5, 2, 0])), (11, None));
    }

    #[test]
    fn the_view_maps_the_camera_to_the_origin() {
        // A 90-degree turn about Z: the rotation's rows, and its transpose.
        let r = [[0.0f32, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let inv = [[0.0f32, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let pos = [12.5f32, -34.25, 7.75];
        let mut words = vec![0u32; 51];
        for row in 0..4 {
            for col in 0..4 {
                words[row * 4 + col] = r[row][col].to_bits();
                words[32 + row * 4 + col] = inv[row][col].to_bits();
            }
        }
        words[16] = 1.0f32.to_bits();
        words[21] = 1.0f32.to_bits();
        // The constants hold the world's origin from the camera.
        words[48..51].copy_from_slice(&pos.map(|v| (-v).to_bits()));
        let view = View::of_constants(&words).expect("a camera");
        assert_eq!(view.position, pos);
        // The title's record of the same camera gives the same.
        let row = |i: usize| [inv[i][0], inv[i][1], inv[i][2], 0.0];
        let record = crate::dlssfg::Camera {
            matrix: [row(0), row(1), row(2), [pos[0], pos[1], pos[2], 1.0]],
            near: 0.1,
            far: 1000.0,
            fov_degrees: 90.0,
            aspect: 1.0,
        };
        let recorded = View::of_camera(&record);
        assert_eq!((recorded.view_to_world, recorded.position), (view.view_to_world, view.position));
        for (a, b) in recorded.world_to_view.iter().flatten().zip(view.world_to_view.iter().flatten()) {
            assert!((a - b).abs() < 1e-5, "{recorded:?} {view:?}");
        }
        assert!(recorded.scale.iter().zip(view.scale).all(|(a, b)| (a - b).abs() < 1e-6));
        let p = [pos[0], pos[1], pos[2], 1.0f32];
        let moved: [f32; 4] = std::array::from_fn(|j| (0..4).map(|i| p[i] * view.world_to_view[i][j]).sum());
        for (got, want) in moved.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
            assert!((got - want).abs() < 1e-5, "{moved:?}");
        }
        // A point one unit along view-to-world's first row (the view's x axis
        // in the world) lands on the view's x axis.
        let ahead = [pos[0] + inv[0][0], pos[1] + inv[0][1], pos[2] + inv[0][2], 1.0f32];
        let seen: [f32; 4] = std::array::from_fn(|j| (0..4).map(|i| ahead[i] * view.world_to_view[i][j]).sum());
        assert!((seen[0] - 1.0).abs() < 1e-5 && seen[1].abs() < 1e-5, "{seen:?}");
        // Too short, or not a rotation: none.
        assert!(View::of_constants(&words[..50]).is_none());
        let mut skewed = words.clone();
        skewed[0] = 2.0f32.to_bits();
        assert!(View::of_constants(&skewed).is_none());
    }

    #[test]
    fn each_fallback_reason_is_said_once_and_at_most_a_few() {
        let mut seen = Vec::new();
        assert!(first_seen(&mut seen, "a", 2));
        assert!(!first_seen(&mut seen, "a", 2));
        assert!(first_seen(&mut seen, "b", 2));
        assert!(!first_seen(&mut seen, "c", 2), "past the most, nothing more is said");
        assert_eq!(seen, ["a", "b"]);
    }

    #[test]
    fn guides_at_720p_take_about_25_mib() {
        // 1280 x 720 texels: three RGBA16F guides (8 bytes each), an R16F
        // hit distance (2) and an R8 mask (1).
        let bytes = guide_bytes([1280, 720]);
        assert_eq!(bytes, 921_600 * 27);
        assert_eq!(bytes, 24_883_200);
    }
}
