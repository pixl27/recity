//! `dump=<frames>@<folder>` in `LARP_LIVE_FILE` ([`crate::live`]): what the frame generation is given and gives, for
//! some of the title's frames in a row, written to files, so a generator can be run again on them without the title
//! (`crate::mvfg`'s `replay` test). Off, and nothing kept, unless asked for.
//!
//! In the folder, for frame `n`: `n.txt` (`key=value` lines), and the textures' rows without padding: `n.pic` (the
//! title's picture), `n.dep`, `n.mv`, and `n.g1`... (the pictures generated between the frame before and this one).
//! They are the title's pictures: never to be shared.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::transition;

type ReadBack = (String, ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);

struct Kept {
    text: String,
    textures: Vec<ReadBack>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Kept {}

static LEFT: AtomicU32 = AtomicU32::new(0);
static KEPT: Mutex<(PathBuf, Vec<Kept>)> = Mutex::new((PathBuf::new(), Vec::new()));

/// The live file's `dump` value: `<frames>@<folder>`.
pub(crate) fn ask(value: &str) {
    let Some((count, folder)) = value.split_once('@') else { return };
    let Ok(count) = count.parse::<u32>() else { return };
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if LEFT.load(Relaxed) != 0 || kept.0.as_os_str() == folder {
        return;
    }
    *kept = (PathBuf::from(folder), Vec::new());
    LEFT.store(count.min(40), Relaxed);
}

pub(crate) fn wanted() -> bool {
    LEFT.load(Relaxed) != 0
}

/// Records on `list` the reading back of `textures` (name, texture, the state it is in and is left in).
pub(crate) fn frame(list: &ID3D12GraphicsCommandList, text: String, textures: &[(&str, &ID3D12Resource, D3D12_RESOURCE_STATES)]) {
    let Some(host) = crate::host::host() else { return };
    let mut read = Vec::new();
    for (name, texture, state) in textures {
        // SAFETY: an open list; a live texture in `state`, left in it.
        unsafe {
            list.ResourceBarrier(&[transition(texture, *state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            if let Some((buffer, footprint)) = crate::capture::read_back(&host.device, list, texture) {
                read.push(((*name).to_owned(), buffer, footprint));
            }
            list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, *state)]);
        }
    }
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    kept.1.push(Kept { text, textures: read });
    if LEFT.fetch_sub(1, Relaxed) == 1 {
        // The last list has run long before two seconds are over.
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_secs(2));
            let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
            let folder = kept.0.clone();
            let frames = std::mem::take(&mut kept.1);
            drop(kept);
            match write(&folder, &frames) {
                Ok(()) => tracing::info!("frame generation dump: {} frames in {}", frames.len(), folder.display()),
                Err(e) => tracing::warn!("frame generation dump: {e}"),
            }
        });
    }
}

fn write(folder: &std::path::Path, frames: &[Kept]) -> std::io::Result<()> {
    std::fs::create_dir_all(folder)?;
    for (n, frame) in frames.iter().enumerate() {
        let mut text = frame.text.clone();
        for (name, buffer, footprint) in &frame.textures {
            let f = footprint.Footprint;
            let mut data = std::ptr::null_mut();
            let pitch = f.RowPitch as usize;
            // SAFETY: the copy finished; the mapping spans the footprint's rows.
            let bytes = unsafe {
                if buffer.Map(0, None, Some(&mut data)).is_err() {
                    continue;
                }
                let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
                let texel = match f.Format.0 {
                    2 | 10 => 16,                   // R32G32B32A32, R16G16B16A16 (below)
                    _ => 4,
                };
                let texel = if f.Format.0 == 10 { 8 } else { texel };
                let row = (f.Width as usize * texel).min(pitch);
                let bytes: Vec<u8> = rows.chunks(pitch).flat_map(|r| &r[..row.min(r.len())]).copied().collect();
                buffer.Unmap(0, None);
                bytes
            };
            text.push_str(&format!("{name}={} {} {}\n", f.Width, f.Height, f.Format.0));
            std::fs::write(folder.join(format!("{n}.{name}")), bytes)?;
        }
        std::fs::write(folder.join(format!("{n}.txt")), text)?;
    }
    Ok(())
}
