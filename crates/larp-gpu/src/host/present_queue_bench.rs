//! Whether a picture's small copy put on a second direct queue reaches the
//! end while the first one has a long line of work ahead of it, as frame
//! generation's pictures would on a queue of their own (`crate::dlssfg`):
//! the graphics queue gets `LISTS` lists of compute work (each about a
//! title list's length), then 5 ms later an 8 MB copy goes to the same
//! queue, to a second direct queue at normal priority and to one at high
//! priority, and the CPU's time from the copy's submission to its fence is
//! taken. A measurement for this PC, not a check:
//! `cargo test --release -p larp-gpu --lib -- --ignored present_queue --nocapture`.

use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};

fn buffer(device: &ID3D12Device, bytes: u64, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut resource = None;
    // SAFETY: plain creation with live descriptors.
    unsafe { device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource) }.unwrap();
    resource.unwrap()
}

fn queue(device: &ID3D12Device, priority: D3D12_COMMAND_QUEUE_PRIORITY) -> ID3D12CommandQueue {
    // SAFETY: plain creation.
    unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: priority.0,
            ..Default::default()
        })
    }
    .unwrap()
}

/// A closed direct list.
fn list(device: &ID3D12Device, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
    // SAFETY: plain creation; the list is closed before it is returned.
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        record(&list);
        list.Close().unwrap();
        (allocator, list)
    }
}

/// Waits for `fence` to reach `value`; the CPU's time it was reached at.
fn wait(fence: &ID3D12Fence, value: u64, event: HANDLE) -> Instant {
    // SAFETY: our fence and event.
    unsafe {
        fence.SetEventOnCompletion(value, event).unwrap();
        assert_eq!(WaitForSingleObject(event, 20_000), WAIT_OBJECT_0);
    }
    Instant::now()
}

#[test]
#[ignore = "a measurement on the PC's D3D12 hardware adapter"]
fn present_queue_copy_against_a_busy_graphics_queue() {
    // SAFETY: the default adapter.
    let device = unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        device.unwrap()
    };
    const GROUPS: u32 = 2048;
    let work = buffer(&device, u64::from(GROUPS) * 64 * 4, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let picture = 1920 * 1080 * 4;
    let from = buffer(&device, picture, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    let to = buffer(&device, picture, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    let root = crate::host::root_signature_from_params(&device, &[crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)])
        .unwrap();
    let pso = |iterations: u32| -> ID3D12PipelineState {
        let source = format!(
            "RWStructuredBuffer<float> buf : register(u0);\n\
             [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{\n\
               float x = (float)id.x;\n\
               [loop] for (uint i = 0; i < {iterations}u; i++) {{ x = x * 1.0001f + 0.5f; }}\n\
               buf[id.x] = x;\n\
             }}\n"
        );
        let code = crate::host::compile(&source, s!("main"), s!("cs_5_1")).unwrap();
        // SAFETY: the code's own bytes and a live root signature.
        unsafe {
            device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .unwrap()
        }
    };
    let load_list = |pso: &ID3D12PipelineState| {
        list(&device, |l| {
            // SAFETY: an open list, live objects.
            unsafe {
                l.SetComputeRootSignature(&root);
                l.SetPipelineState(pso);
                l.SetComputeRootUnorderedAccessView(0, work.GetGPUVirtualAddress());
                l.Dispatch(GROUPS, 1, 1);
            }
        })
    };
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    let mut value = 0u64;
    let graphics = queue(&device, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL);
    // A list's time alone, made about 0.25 ms (a title list's order).
    let mut iterations = 2000u32;
    for _ in 0..4 {
        let pso = pso(iterations);
        let (_a, l) = load_list(&pso);
        let mut ms = Vec::new();
        for _ in 0..6 {
            let started = Instant::now();
            value += 1;
            unsafe {
                graphics.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
                graphics.Signal(&fence, value).unwrap();
            }
            ms.push(wait(&fence, value, event).duration_since(started).as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
        let median = ms[ms.len() / 2];
        eprintln!("calibration: {iterations} iterations, one list {median:.3} ms");
        iterations = ((f64::from(iterations) * 0.25 / median.max(0.01)) as u32).clamp(16, 1 << 22);
    }
    let pso = pso(iterations);
    let copy = list(&device, |l| unsafe { l.CopyBufferRegion(&to, 0, &from, 0, picture) });
    let others = [
        ("the graphics queue itself", None),
        ("a second direct queue, normal priority", Some(queue(&device, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL))),
        ("a second direct queue, high priority", Some(queue(&device, D3D12_COMMAND_QUEUE_PRIORITY_HIGH))),
    ];
    let probe_fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let mut probe_value = 0u64;
    for lists in [200usize, 20] {
        // `lists` lists of the same total work: 200 short ones (~0.25 ms) or 20 ten times longer.
        let each = if lists == 200 { pso.clone() } else { self::pso_scaled(&pso, iterations, &device, &root, 10) };
        let loads: Vec<_> = (0..lists).map(|_| load_list(&each)).collect();
        for (name, other) in &others {
            let mut waited = Vec::new();
            let mut behind = Vec::new();
            for _ in 0..5 {
                let started = Instant::now();
                unsafe {
                    for (_, l) in &loads {
                        graphics.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
                    }
                    value += 1;
                    graphics.Signal(&fence, value).unwrap();
                }
                std::thread::sleep(Duration::from_millis(5));
                let target = other.as_ref().unwrap_or(&graphics);
                let sent = Instant::now();
                probe_value += 1;
                unsafe {
                    target.ExecuteCommandLists(&[Some(copy.1.cast().unwrap())]);
                    target.Signal(&probe_fence, probe_value).unwrap();
                }
                let copied = wait(&probe_fence, probe_value, event);
                let loaded = wait(&fence, value, event);
                waited.push(copied.duration_since(sent).as_secs_f64() * 1e3);
                behind.push(loaded.duration_since(started).as_secs_f64() * 1e3);
            }
            waited.sort_by(f64::total_cmp);
            behind.sort_by(f64::total_cmp);
            eprintln!(
                "{lists:3} lists of load ({:6.1} ms in all): the copy on {name}: median {:6.2} ms after it was sent \
                 (best {:6.2}, worst {:6.2})",
                behind[behind.len() / 2],
                waited[waited.len() / 2],
                waited[0],
                waited[waited.len() - 1],
            );
        }
    }
    unsafe { CloseHandle(event).unwrap() };
}

/// The same work `times` as long, as one list.
fn pso_scaled(
    _pso: &ID3D12PipelineState,
    iterations: u32,
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    times: u32,
) -> ID3D12PipelineState {
    let source = format!(
        "RWStructuredBuffer<float> buf : register(u0);\n\
         [numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{\n\
           float x = (float)id.x;\n\
           [loop] for (uint i = 0; i < {}u; i++) {{ x = x * 1.0001f + 0.5f; }}\n\
           buf[id.x] = x;\n\
         }}\n",
        iterations * times
    );
    let code = crate::host::compile(&source, s!("main"), s!("cs_5_1")).unwrap();
    // SAFETY: the code's own bytes and a live root signature.
    unsafe {
        device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
            .unwrap()
    }
}
