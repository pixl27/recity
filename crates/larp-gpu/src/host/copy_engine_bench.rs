//! What the card's copy engine takes for the fed heap's kind of sends
//! (`crate::heapfeed`): many small copies against the same bytes in few
//! large ones, on a copy queue and on a direct queue, the card otherwise
//! idle. A measurement for this PC, not a check:
//! `cargo test --release -p larp-gpu --lib -- --ignored copy_engine --nocapture`.

use std::time::Instant;

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

fn buffer(device: &ID3D12Device, heap: D3D12_HEAP_TYPE, bytes: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
    let mut resource = None;
    // SAFETY: plain creation with live descriptors.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource) }.unwrap();
    resource.unwrap()
}

/// Copies `(source offset, destination offset, bytes)` recorded into one
/// list, run `runs` times on a queue of `kind`; the median and the best of
/// the CPU's time from the list's submission to its fence's completion.
fn time(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    from: &ID3D12Resource,
    to: &ID3D12Resource,
    copies: &[(u64, u64, u64)],
    runs: usize,
) -> (f64, f64) {
    // SAFETY: every object stays live until its fence completes; the
    // copies lie inside both buffers.
    unsafe {
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None).unwrap();
        for &(src, dst, len) in copies {
            list.CopyBufferRegion(to, dst, from, src, len);
        }
        list.Close().unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        let mut ms = Vec::new();
        for run in 0..runs as u64 + 1 {
            let started = Instant::now();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, run + 1).unwrap();
            fence.SetEventOnCompletion(run + 1, event).unwrap();
            assert_eq!(WaitForSingleObject(event, 10_000), WAIT_OBJECT_0);
            if run > 0 {
                ms.push(started.elapsed().as_secs_f64() * 1e3);
            }
        }
        CloseHandle(event).unwrap();
        ms.sort_by(f64::total_cmp);
        (ms[ms.len() / 2], ms[0])
    }
}

#[test]
#[ignore = "a measurement on the PC's D3D12 hardware adapter"]
fn copy_engine_small_against_large_copies() {
    // SAFETY: the default adapter.
    let device = unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        device.unwrap()
    };
    const SPAN: u64 = 176 << 20;
    let from = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 64 << 20, D3D12_RESOURCE_STATE_GENERIC_READ);
    let to = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, SPAN, D3D12_RESOURCE_STATE_COMMON);
    let total: u64 = 7000 * 2448;
    let mut seed = 12345u64;
    let mut next = |m: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % m
    };
    // 7,000 copies of ~2.4 KB (the cache write-backs of a frame in pan):
    // destinations sorted, 64 bytes to 4 KB apart, as in the sends.
    let mut small = Vec::new();
    let (mut src, mut dst) = (0u64, 0u64);
    for _ in 0..7000 {
        let len = 256 + 16 * next(268);
        small.push((src, dst, len));
        src += len;
        dst += len + 64 + 16 * next(250);
    }
    // The same pattern at 256 bytes, 1 KB and 16 KB a copy.
    let sized = |each: u64, n: u64| -> Vec<(u64, u64, u64)> {
        (0..n).map(|i| (i * each, (i * (each + 512)) % (SPAN - each), each)).collect()
    };
    let cases: Vec<(&str, Vec<(u64, u64, u64)>)> = vec![
        ("7000 copies of ~2.4 KB, gaps", small.clone()),
        ("7000 copies of 256 B", sized(256, 7000)),
        ("7000 copies of 1 KB", sized(1024, 7000)),
        ("1000 copies of 16 KB", sized(16 << 10, 1000)),
        ("120 copies of 140 KB", sized(140 << 10, 120)),
        ("98 copies of 130 KB", sized(130 << 10, 98)),
        ("1 copy of 17 MB", vec![(0, 0, total)]),
    ];
    for (name, copies) in &cases {
        let bytes: u64 = copies.iter().map(|c| c.2).sum();
        for (queue, kind) in [("copy", D3D12_COMMAND_LIST_TYPE_COPY), ("direct", D3D12_COMMAND_LIST_TYPE_DIRECT)] {
            let (median, best) = time(&device, kind, &from, &to, copies, 15);
            eprintln!(
                "{name:32} {:6.2} MB on the {queue:6} queue: median {median:6.3} ms, best {best:6.3} ms ({:5.1} GB/s at the median)",
                bytes as f64 / 1e6,
                bytes as f64 / 1e6 / median,
            );
        }
    }
}

/// The CPU's time to record copies like a driving frame's (350 to a list),
/// by the order they come in and what they are aligned to.
#[test]
#[ignore = "a measurement on the PC's D3D12 hardware adapter"]
fn copy_engine_recording() {
    // SAFETY: the default adapter; every object outlives its use.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let to = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 190 << 20, D3D12_RESOURCE_STATE_COMMON);
        let ups: Vec<_> = (0..8).map(|_| buffer(&device, D3D12_HEAP_TYPE_UPLOAD, 4 << 20, D3D12_RESOURCE_STATE_GENERIC_READ)).collect();
        let kind = D3D12_COMMAND_LIST_TYPE_COPY;
        let mut seed = 3u64;
        let mut rand = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        for (name, grouped, align, most, sources) in [
            ("sorted by place, 8 sources", false, 16, 4000, 8),
            ("by source, then place", true, 16, 4000, 8),
            ("one source", false, 16, 4000, 1),
            ("aligned to 256", true, 256, 4000, 8),
            ("lengths aligned to 256 too", true, 512, 3840, 8),
            ("under 256 bytes", true, 16, 256, 8),
        ] {
            let mut v: Vec<(usize, u64, u64, u64)> = (0..350)
                .map(|_| {
                    let len = if align == 512 { (1 + rand(most / 256)) * 256 } else { 16 + rand(most) / 4 * 4 };
                    (rand(sources) as usize, rand((180 << 20) / align) * align, rand((3 << 20) / align) * align, len)
                })
                .collect();
            v.sort_by_key(|c| if grouped { (c.0, c.1) } else { (0, c.1) });
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None).unwrap();
            list.Close().unwrap();
            let (mut copy, mut close, mut reset) = (0.0, 0.0, 0.0);
            let rounds = 400;
            for round in 0..rounds + 20 {
                let t = Instant::now();
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                let r = t.elapsed().as_secs_f64();
                let t = Instant::now();
                for &(s, at, off, len) in &v {
                    list.CopyBufferRegion(&to, at, &ups[s], off, len);
                }
                let c = t.elapsed().as_secs_f64();
                let t = Instant::now();
                list.Close().unwrap();
                if round >= 20 {
                    copy += c;
                    close += t.elapsed().as_secs_f64();
                    reset += r;
                }
            }
            let us = |s: f64| s * 1e6 / rounds as f64;
            println!("{name}: {:.3} us a copy, close {:.1} us, reset {:.1} us", us(copy) / 350.0, us(close), us(reset));
        }
    }
}
