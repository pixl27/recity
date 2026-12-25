//! The generator run without the title, on inputs `crate::fgdump` wrote: `LARP_FGREPLAY=<jobs file> cargo test --release
//! -p larp-gpu --lib mvfg::replay -- --ignored --nocapture`, with `LARP_MVFG_SOURCE=<mvfg.hlsl>` for a shader changed
//! since the build. The textures are rows without padding: pictures 8-bit RGBA, depth 32-bit float, vectors two halves.
//!
//! One job a line, fields separated by `|`: picture A, depth A, vectors A, picture B, depth B, vectors B, the number of
//! pictures to generate, and the start of the names they are written under (`<start>1`...).

use std::path::Path;
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Context, Frame, HISTORY_REST, texture_desc};
use crate::host::transition;

const SIZE: [u32; 2] = [1920, 1080];
const RENDER: [u32; 2] = [1280, 720];

/// The marks of a timed run: the query heap and each mark's pass.
static MARKS: std::sync::Mutex<Option<(ID3D12QueryHeap, Vec<usize>)>> = std::sync::Mutex::new(None);
const MOST_MARKS: usize = 4096;

/// A mark of the card's clock behind `pass`, in a timed run.
pub(super) fn mark(list: &ID3D12GraphicsCommandList, pass: usize) {
    if let Some((heap, passes)) = MARKS.lock().unwrap().as_mut()
        && passes.len() < MOST_MARKS
    {
        // SAFETY: an open list and a slot of our heap.
        unsafe { list.EndQuery(&*heap, D3D12_QUERY_TYPE_TIMESTAMP, passes.len() as u32) };
        passes.push(pass);
    }
}

struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
}

impl Gpu {
    /// Runs what `record` records, to its end.
    fn run<T>(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList) -> T) -> T {
        // SAFETY: plain creations; the list is closed before it runs and nothing it names is dropped before it has.
        unsafe {
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            let made = record(&list);
            list.Close().unwrap();
            self.queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).unwrap();
            while self.fence.GetCompletedValue() < self.value {
                std::thread::sleep(Duration::from_micros(200));
            }
            made
        }
    }

    fn texture(&self, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        super::make_resource(desc, state, "a texture").unwrap()
    }

    /// `path`'s rows in a texture at [`HISTORY_REST`].
    fn load(&mut self, path: &str, size: [u32; 2], format: DXGI_FORMAT) -> ID3D12Resource {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let row = size[0] as usize * 4;
        assert_eq!(bytes.len(), row * size[1] as usize, "{path}");
        let texture = self.texture(&texture_desc(size, format, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST);
        let pitch = row.next_multiple_of(256);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: (pitch * size[1] as usize) as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let mut upload: Option<ID3D12Resource> = None;
        // SAFETY: plain creation; the mapping spans the buffer; the copy's locations name live resources.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut upload)
                .unwrap();
            let upload = upload.unwrap();
            let mut data = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut data)).unwrap();
            for (y, line) in bytes.chunks(row).enumerate() {
                std::ptr::copy_nonoverlapping(line.as_ptr(), data.cast::<u8>().add(y * pitch), row);
            }
            upload.Unmap(0, None);
            self.run(|list| {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: format,
                                Width: size[0],
                                Height: size[1],
                                Depth: 1,
                                RowPitch: pitch as u32,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                list.ResourceBarrier(&[transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, HISTORY_REST)]);
            });
        }
        texture
    }

    fn save(&mut self, texture: &ID3D12Resource, path: &str) {
        let device = self.device.clone();
        let (buffer, footprint) = self.run(|list| {
            // SAFETY: an open list and a live texture.
            unsafe {
                list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                let read = crate::capture::read_back(&device, list, texture).unwrap();
                list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                read
            }
        });
        let f = footprint.Footprint;
        let mut data = std::ptr::null_mut();
        // SAFETY: the copy has run; the mapping spans the rows.
        let bytes: Vec<u8> = unsafe {
            buffer.Map(0, None, Some(&mut data)).unwrap();
            (0..f.Height as usize)
                .flat_map(|y| std::slice::from_raw_parts(data.cast::<u8>().add(y * f.RowPitch as usize), f.Width as usize * 4))
                .copied()
                .collect()
        };
        std::fs::write(path, bytes).unwrap();
    }
}

#[test]
#[ignore = "needs a card and the files of a dump"]
fn replay() {
    let jobs = std::env::var("LARP_FGREPLAY").expect("LARP_FGREPLAY");
    let jobs = std::fs::read_to_string(Path::new(&jobs)).unwrap();
    let device = crate::host::host().expect("a device").device.clone();
    // SAFETY: plain creations.
    let mut gpu = unsafe {
        Gpu {
            queue: device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .unwrap(),
            fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
            value: 0,
            device,
        }
    };
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let out = texture_desc(SIZE, format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    for job in jobs.lines().filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = job.trim().split('|').collect();
        let context = Context::make(SIZE, format, RENDER).unwrap();
        let count: usize = f[6].parse().unwrap();
        let outputs: Vec<_> = (0..count).map(|_| gpu.texture(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)).collect();
        for side in 0..2 {
            let picture = gpu.load(f[side * 3], SIZE, format);
            let depth = gpu.load(f[side * 3 + 1], RENDER, DXGI_FORMAT_R32_FLOAT);
            let vectors = gpu.load(f[side * 3 + 2], RENDER, DXGI_FORMAT_R16G16_FLOAT);
            let frame = Frame {
                depth: &depth,
                vectors: &vectors,
                picture: &picture,
                outputs: &outputs,
                size: SIZE,
                format,
                render: RENDER,
                vectors_scale: [1.0, 1.0],
                planes: [10000.0, 0.05],
                depth_inverted: true,
                reset: side == 0,
            };
            gpu.run(|list| context.generate(list, &frame)).unwrap();
        }
        if std::env::var("LARP_FGREPLAY_TIMES").is_ok() {
            times(&mut gpu, &context, &f, &outputs);
            continue;
        }
        for (k, texture) in outputs.iter().enumerate() {
            gpu.save(texture, &format!("{}{}", f[7], k + 1));
        }
    }
}

/// Runs the job's generation many times over and prints what each pass takes (medians, ms).
fn times(gpu: &mut Gpu, context: &Context, f: &[&str], outputs: &[ID3D12Resource]) {
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let sides: Vec<_> = (0..2)
        .map(|side| {
            [
                gpu.load(f[side * 3], SIZE, format),
                gpu.load(f[side * 3 + 1], RENDER, DXGI_FORMAT_R32_FLOAT),
                gpu.load(f[side * 3 + 2], RENDER, DXGI_FORMAT_R16G16_FLOAT),
            ]
        })
        .collect();
    let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: MOST_MARKS as u32, NodeMask: 0 };
    let mut heap: Option<ID3D12QueryHeap> = None;
    // SAFETY: plain creations.
    let buffer = unsafe {
        gpu.device.CreateQueryHeap(&desc, &mut heap).unwrap();
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: MOST_MARKS as u64 * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        gpu.device
            .CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
            .unwrap();
        made.unwrap()
    };
    let heap = heap.unwrap();
    *MARKS.lock().unwrap() = Some((heap.clone(), Vec::new()));
    const RUNS: usize = 60;
    gpu.run(|list| {
        for run in 0..RUNS {
            let side = &sides[1 - run % 2];
            let frame = Frame {
                depth: &side[1],
                vectors: &side[2],
                picture: &side[0],
                outputs,
                size: SIZE,
                format,
                render: RENDER,
                vectors_scale: [1.0, 1.0],
                planes: [10000.0, 0.05],
                depth_inverted: true,
                reset: false,
            };
            mark(list, usize::MAX);
            context.generate(list, &frame).unwrap();
        }
        // SAFETY: an open list; the heap and the buffer live until it has run.
        unsafe { list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, MOST_MARKS as u32, &buffer, 0) };
    });
    let passes = MARKS.lock().unwrap().take().unwrap().1;
    // SAFETY: the list has run; the mapping spans the marks.
    let ticks: Vec<u64> = unsafe {
        let mut data = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut data)).unwrap();
        std::slice::from_raw_parts(data.cast::<u64>(), passes.len()).to_vec()
    };
    // SAFETY: a plain query.
    let rate = unsafe { gpu.queue.GetTimestampFrequency() }.unwrap() as f64;
    let mut runs: Vec<[f64; super::PASSES + 1]> = Vec::new();
    for (i, &pass) in passes.iter().enumerate() {
        if pass == usize::MAX {
            runs.push([0.0; super::PASSES + 1]);
            continue;
        }
        let ms = (ticks[i] - ticks[i - 1]) as f64 * 1000.0 / rate;
        let run = runs.last_mut().unwrap();
        run[pass] += ms;
        run[super::PASSES] += ms;
    }
    let runs = &runs[RUNS / 3..runs.len() - 2];
    let names = ["clear", "prep", "keys", "scatter", "down", "up", "resolve", "interface", "soft", "wide", "finish", "mark", "all"];
    let mut line = String::new();
    for (pass, name) in names.iter().enumerate() {
        let mut ms: Vec<f64> = runs.iter().map(|r| r[pass]).collect();
        ms.sort_by(f64::total_cmp);
        line += &format!("{name} {:.3}  ", ms[ms.len() / 2]);
    }
    println!("TIMES {line}");
}
