use std::cell::{Cell, RefCell};

use windows::Win32::Foundation::{E_ABORT, E_INVALIDARG};

use super::{Fallback, GraphicsState, with_rect_fallback};

/// A state with one input element per record: `[semantic_index, format,
/// input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`.
fn state_with(fields: &[[u32; 6]]) -> GraphicsState {
    let names: Vec<_> = fields
        .iter()
        .map(|f| std::ffi::CString::new(format!("SEM{}", f[0])).unwrap())
        .collect();
    let mut graphics = GraphicsState::default();
    graphics.set_input_layout(names, fields.iter().copied());
    graphics
}

const PER_VERTEX: u32 = 0;

#[test]
fn elements_keeps_the_offsets_of_valid_records() {
    // A 4-byte format at offset 16, then an appended 4-byte element: the
    // offsets the pre-fix code produced must be the ones it still produces.
    let graphics = state_with(&[
        [0, 41, 0, 16, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, 16);
    assert_eq!(elements[1].offset, 20);
    assert_eq!(elements[0].slot, 0);
    assert_eq!(elements[1].slot, 0);
}

#[test]
fn elements_saturates_the_running_offset_near_u32_max() {
    // A record with AlignedByteOffset = u32::MAX - 1 and a 4-byte format,
    // then an appended element: pre-fix the running offset panicked in
    // debug and wrapped to 2 in release, so the appended element read
    // offset 2; it must now saturate at u32::MAX.
    let graphics = state_with(&[
        [0, 41, 0, u32::MAX - 1, PER_VERTEX, 0],
        [1, 41, 0, u32::MAX, PER_VERTEX, 0],
    ]);
    let elements = graphics.elements();
    assert_eq!(elements.len(), 2);
    assert_eq!(elements[0].offset, u32::MAX - 1);
    assert_eq!(elements[1].offset, u32::MAX);
}

/// What a creation does: made, refused by the host, or passed over
/// because its blob is on disk (`super::super::blobs::unless_on_disk`).
#[derive(Clone, Copy)]
enum Outcome {
    Made,
    Refused,
    PassedOver,
}

/// Runs [`with_rect_fallback`] with creations that end as `outcomes`, in
/// order; returns how it ended, the stages asked for, and the retries.
fn run(gs: bool, outcomes: &[Outcome]) -> (Fallback<u32>, Vec<bool>, u32) {
    // Like `super::super::blobs::passed_over`: about the last creation.
    let passed = Cell::new(false);
    let asked = RefCell::new(Vec::new());
    let retries = Cell::new(0);
    let made = with_rect_fallback(
        gs,
        |with_gs| {
            let mut asked = asked.borrow_mut();
            let outcome = outcomes[asked.len()];
            asked.push(with_gs);
            passed.set(matches!(outcome, Outcome::PassedOver));
            match outcome {
                Outcome::Made => Ok(7),
                Outcome::Refused => Err(E_INVALIDARG.into()),
                Outcome::PassedOver => Err(E_ABORT.into()),
            }
        },
        || passed.get(),
        || retries.set(retries.get() + 1),
    );
    (made, asked.into_inner(), retries.get())
}

#[test]
fn the_fallback_without_the_geometry_stage_passed_over_is_not_refused() {
    // The geometry stage refused, the pipeline without it on disk: a warm
    // start, nothing for the host to refuse.
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn a_pipeline_passed_over_with_the_geometry_stage_is_not_tried_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn a_geometry_stage_the_host_refuses_falls_back_without_it() {
    let (made, asked, retries) = run(true, &[Outcome::Refused, Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, false)), "{made:?}");
    assert_eq!(asked, [true, false]);
    assert_eq!(retries, 1);
}

#[test]
fn refused_with_and_without_the_geometry_stage_is_refused() {
    let (made, asked, _) = run(true, &[Outcome::Refused, Outcome::Refused]);
    assert!(
        matches!(made, Fallback::Refused(ref e) if e.code() == E_INVALIDARG),
        "{made:?}"
    );
    assert_eq!(asked, [true, false]);
}

#[test]
fn a_pipeline_made_with_the_geometry_stage_keeps_it() {
    let (made, asked, retries) = run(true, &[Outcome::Made]);
    assert!(matches!(made, Fallback::Made(7, true)), "{made:?}");
    assert_eq!(asked, [true]);
    assert_eq!(retries, 0);
}

#[test]
fn without_a_geometry_stage_a_refusal_is_not_retried() {
    let (made, asked, retries) = run(false, &[Outcome::Refused]);
    assert!(matches!(made, Fallback::Refused(_)), "{made:?}");
    assert_eq!(asked, [false]);
    assert_eq!(retries, 0);
    let (made, ..) = run(false, &[Outcome::PassedOver]);
    assert!(matches!(made, Fallback::PassedOver), "{made:?}");
}

/// Each slot's range of `input_layout`'s inputs holds what a draw of
/// rectangles took before: the slot's per-vertex inputs, in layout order,
/// over random layouts (inputs out of slot order, per-instance ones among
/// them, slots with none).
#[test]
fn input_ranges_give_each_slots_per_vertex_inputs_in_layout_order() {
    let mut seed = 0x853c_49e6_748f_ea9bu64;
    let mut next = |below: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % below) as u32
    };
    for _ in 0..2_000 {
        let layout: Vec<super::Input> = (0..next(33))
            .map(|_| super::Input {
                slot: next(32),
                offset: next(64),
                format: next(100),
                per_instance: next(4) == 0,
            })
            .collect();
        let (inputs, ranges) = super::input_layout(layout.clone());
        for slot in 0..32u32 {
            let before: Vec<(u32, u32)> = layout
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            let (start, end) = ranges[slot as usize];
            let now: Vec<(u32, u32)> =
                inputs[usize::from(start)..usize::from(end)].iter().map(|e| (e.offset, e.format)).collect();
            assert_eq!(now, before, "slot {slot} of {layout:?}");
        }
        assert_eq!(inputs.is_empty(), !layout.iter().any(|e| !e.per_instance));
    }
}

#[test]
fn amd_root_optimizations_stay_off_for_non_amd() {
    assert!(!super::constants_first(false));
    assert!(!super::deny_unused_stages(false));
}

#[test]
fn denied_stages_deny_absent_graphics_stages_and_keep_geometry() {
    use windows::Win32::Graphics::Direct3D12::*;

    let always_denied = D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;

    let vs_ps = super::denied_stages(&[D3D12_SHADER_VISIBILITY_VERTEX, D3D12_SHADER_VISIBILITY_PIXEL]);
    assert_eq!(
        vs_ps,
        always_denied | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS
    );
    assert_eq!(vs_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);

    let ms_ps = super::denied_stages(&[D3D12_SHADER_VISIBILITY_MESH, D3D12_SHADER_VISIBILITY_PIXEL]);
    assert_eq!(
        ms_ps,
        always_denied | D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
    );

    let vs_only = super::denied_stages(&[D3D12_SHADER_VISIBILITY_VERTEX]);
    assert_eq!(
        vs_only,
        always_denied
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS
    );

    let ms_only = super::denied_stages(&[D3D12_SHADER_VISIBILITY_MESH]);
    assert_eq!(
        ms_only,
        always_denied
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS
    );
}

#[test]
fn root_cost_counts_constants_tables_and_views_per_stage() {
    use windows::Win32::Graphics::Direct3D12::*;

    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        // 4 dwords for VS
        super::user_data_param(4, D3D12_SHADER_VISIBILITY_VERTEX),
        // 2 dwords (root SRV) for VS
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        },
        // 6 dwords for PS
        super::user_data_param(6, D3D12_SHADER_VISIBILITY_PIXEL),
        // 1 dword (descriptor table) for PS
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
        },
        // 2 dwords (root CBV) visible to ALL
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 1,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    // Total = 4 + 2 + 6 + 1 + 2 = 15.
    // Max stage = ALL (2) + max(VS=6, PS=7) = 9.
    assert_eq!(super::root_cost(&params), (15, 9));
}

#[test]
fn user_data_param_targets_user_data_space_b0_with_stage_visibility() {
    use windows::Win32::Graphics::Direct3D12::*;

    let p = super::user_data_param(8, D3D12_SHADER_VISIBILITY_PIXEL);
    assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
    assert_eq!(p.ShaderVisibility, D3D12_SHADER_VISIBILITY_PIXEL);
    // SAFETY: `ParameterType` is `32BIT_CONSTANTS`.
    let c = unsafe { p.Anonymous.Constants };
    assert_eq!(c.ShaderRegister, 0);
    assert_eq!(c.RegisterSpace, larp_shader::emit::USER_DATA_SPACE);
    assert_eq!(c.Num32BitValues, 8);
}

#[test]
fn hoisted_user_data_takes_the_first_root_indices_in_stage_order() {
    use windows::Win32::Graphics::Direct3D12::*;

    let mut params = Vec::new();
    let at = super::hoist_user_data(
        &mut params,
        &[(4, D3D12_SHADER_VISIBILITY_VERTEX), (0, D3D12_SHADER_VISIBILITY_PIXEL), (6, D3D12_SHADER_VISIBILITY_PIXEL)],
    );
    assert_eq!(at, [Some((0, 4)), None, Some((1, 6))]);
    assert_eq!(params.len(), 2);
    for (p, (dwords, visibility)) in params.iter().zip([(4, D3D12_SHADER_VISIBILITY_VERTEX), (6, D3D12_SHADER_VISIBILITY_PIXEL)]) {
        assert_eq!(p.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(p.ShaderVisibility, visibility);
        // SAFETY: `ParameterType` is `32BIT_CONSTANTS`.
        assert_eq!(unsafe { p.Anonymous.Constants.Num32BitValues }, dwords);
    }
}

/// vodka v0.9.0-rc.3 42d8d1285: pipelines at addresses of the same alignment
/// (here 256 bytes apart) spread over most stripes, not a few.
#[test]
fn first_bind_stripes_spread_aligned_addresses() {
    let used: std::collections::HashSet<usize> =
        (0..256usize).map(|i| super::first_bind_stripe(0x1_2340_0000 + i * 0x100)).collect();
    assert!(used.iter().all(|&s| s < super::FIRST_BIND_STRIPES));
    // 256 keys over 64 stripes: an even spread leaves about one stripe empty.
    assert!(used.len() > super::FIRST_BIND_STRIPES / 2, "{} stripes used", used.len());
}

/// vodka v0.9.0-rc.3 42d8d1285 and faade5099: while a first bind of a
/// pipeline runs, every other bind of it waits on the same stripe; once one
/// has returned, binds take no lock and do not ask for the switch.
#[test]
fn first_binds_of_one_pipeline_never_overlap_and_later_binds_skip_the_lock() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::sync::mpsc::channel;
    let key = 0x7ff0_1234_5670;
    let stripe = &super::FIRST_BIND_LOCKS[super::first_bind_stripe(key)];
    let (first, finished) = (&super::FirstBind::default(), &AtomicBool::new(false));
    std::thread::scope(|scope| {
        let (entered, is_in) = channel();
        let (let_go, go) = channel::<()>();
        scope.spawn(move || {
            first.run_if(
                || true,
                key,
                || {
                    entered.send(()).unwrap();
                    go.recv().unwrap();
                    finished.store(true, SeqCst);
                },
            );
        });
        is_in.recv().unwrap();
        // The first bind is held open: under its stripe, and not done.
        assert!(stripe.try_lock().is_err(), "the first bind runs without its lock");
        assert!(!first.done(), "done before it returned");
        let (asked, asking) = channel();
        let others: Vec<_> = (0..7)
            .map(|_| {
                let asked = asked.clone();
                scope.spawn(move || {
                    // The switch is asked on the way to the lock alone.
                    let enabled = || {
                        asked.send(()).unwrap();
                        true
                    };
                    first.run_if(enabled, key, || finished.load(SeqCst))
                })
            })
            .collect();
        // All seven saw no bind done and are on the locked path.
        for _ in &others {
            asking.recv().unwrap();
        }
        let_go.send(()).unwrap();
        for other in others {
            assert!(other.join().unwrap(), "a bind ran beside the first");
        }
    });
    assert!(first.done());
    // Done: binds run even while the stripe is held (here by this thread).
    let _held = stripe.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(first.run_if(|| unreachable!(), key, || 7), 7);
}

/// vodka v0.9.0-rc.3 42d8d1285: with `LARP_PSO_FIRST_BIND_LOCK=0` a first
/// bind takes no lock (it runs while its stripe is held) and notes nothing.
#[test]
fn a_first_bind_with_the_lock_turned_off_takes_none() {
    let key = 0x7ff0_1234_5680;
    let first = super::FirstBind::default();
    let _held = super::FIRST_BIND_LOCKS[super::first_bind_stripe(key)].lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(first.run_if(|| false, key, || 7), 7);
    assert!(!first.done(), "nothing is noted of it");
}

/// vodka v0.9.0-rc.3 59c056f58: an indirect dispatch's bound is decided
/// once, by the first stage's program: a program of `indirect.rs`'s
/// `BOUNDED` table its listed bound, one of `OVER` none (cut in parts), any
/// other program unread; and none at all without a first group's number.
#[test]
fn a_pipelines_indirect_bound_is_its_first_programs_with_a_group_base() {
    use crate::indirect::Bound;
    let base = Some((3, 1));
    // `BOUNDED`: Gather_Classified_8, its writer's bound.
    assert_eq!(super::ByProgram::of(Some("0184869d6e47e5fa"), base).bound, Some(Bound::Writer));
    // `OVER`: TemporalResolve2_Opaque_FrameStatistics, executed in parts.
    assert_eq!(super::ByProgram::of(Some("71883e40620a567a"), base).bound, None);
    // In neither table.
    assert_eq!(super::ByProgram::of(Some("0000000000000000"), base).bound, Some(Bound::Unread));
    // No first group's number, or no stage: nothing decided.
    assert_eq!(super::ByProgram::of(Some("0184869d6e47e5fa"), None), super::ByProgram::default());
    assert_eq!(super::ByProgram::of(None, base), super::ByProgram::default());
}

/// vodka v0.9.0-rc.3 31c12b6f7: a pipeline whose first program is one of
/// the hair resolve's eight is known as one, with a group base or not.
#[test]
fn a_hair_resolve_pipeline_is_known_by_its_first_program() {
    for hash in [
        "1c8165626a581de4",
        "0ccc14877cbec21e",
        "a83a0864ccef9b67",
        "738350c1a01b713a",
        "d240837d597ce9d1",
        "f7fecc64e2b98ed5",
        "0c0380d9ec648626",
        "54bcc8478432ba15",
    ] {
        assert!(super::ByProgram::of(Some(hash), None).hair_resolve, "{hash}");
        assert!(super::ByProgram::of(Some(hash), Some((0, 0))).hair_resolve, "{hash}");
    }
    // The water resolve, or no stage: not.
    assert!(!super::ByProgram::of(Some("9a33a94e28209a2f"), None).hair_resolve);
    assert!(!super::ByProgram::of(None, None).hair_resolve);
}

/// vodka v0.9.0-rc.3: Ray Reconstruction reads the camera from one program's
/// constants and the hit distance from another's table (`crate::rr`).
#[test]
fn ray_reconstructions_two_programs_are_known_by_their_first_program() {
    for base in [None, Some((0, 0))] {
        let view = super::ByProgram::of(Some("71883e40620a567a"), base);
        assert!(view.rr_view && !view.rr_hit_distance);
        let hit = super::ByProgram::of(Some("63381c3250b287fa"), base);
        assert!(hit.rr_hit_distance && !hit.rr_view);
        for hash in ["049459e0c78e0d50", "11276d0c8bbe180a"] {
            let water = super::ByProgram::of(Some(hash), base);
            assert!(water.rr_water && !water.rr_view && !water.rr_hit_distance, "{hash}");
        }
        assert!(!view.rr_water && !hit.rr_water);
    }
    for other in [Some("1c8165626a581de4"), Some("0000000000000000"), None] {
        let p = super::ByProgram::of(other, None);
        assert!(!p.rr_view && !p.rr_hit_distance && !p.rr_water, "{other:?}");
    }
}
