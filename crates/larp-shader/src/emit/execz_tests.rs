use super::{HostShader, WIDENED, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_CMP_EQ_S0_0: u32 = 0xBF06_8000;

const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;
const NOT_WIDENED: usize = usize::MAX;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn v_cmp_eq_v0(k: u32) -> u32 {
    0x7C00_0000 | 0xC2 << 17 | (128 + k)
}

const fn s_and_saveexec_vcc(sdst: u32, wave64: bool) -> u32 {
    0xBE80_0000 | sdst << 16 | (if wave64 { 0x24 } else { 0x3C }) << 8 | VCC_LO
}

const fn s_or_exec(s: u32, wave64: bool) -> u32 {
    0x8000_0000 | (if wave64 { 0x11 } else { 0x10 }) << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
}

const fn s_cbranch_execz(skip: u32) -> u32 {
    0xBF80_0000 | 8 << 16 | skip
}

fn native(body: &[u32], threads: u32, wave64: bool) -> NativeProgram {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8));
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn emitted(native: &NativeProgram, host_wave32: bool) -> (Result<HostShader, ShaderError>, usize) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    emitted_program(native, &p, host_wave32)
}

fn emitted_program(
    native: &NativeProgram,
    p: &ir::Program,
    host_wave32: bool,
) -> (Result<HostShader, ShaderError>, usize) {
    let st = structure::structure(p).expect("structure");
    let res = resource::track(p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(p, native).expect("io::raise");
    let c = crate::dxbc::Container {
        digest: [0; 16],
        version: (0, 0),
        size: 0,
        parts: Vec::new(),
        raw: &[],
    };
    WIDENED.set(NOT_WIDENED);
    let was = lower::TEST_HOST_WAVE32.replace(Some(host_wave32));
    let shader = super::emit(&c, native, p, &st, &io, &res);
    lower::TEST_HOST_WAVE32.set(was);
    (shader, WIDENED.get())
}

fn scalar_set_behind_a_skip(wave64: bool, barrier: bool) -> Vec<u32> {
    let mut body = vec![
        s_mov_b32(16, 129),
        v_cmp_eq_v0(16),
        s_and_saveexec_vcc(20, wave64),
        s_cbranch_execz(1 + u32::from(barrier)),
        s_mov_b32(16, 130),
    ];
    if barrier {
        body.push(S_BARRIER);
    }
    body.extend([s_or_exec(20, wave64), vop1(1, 0, 16)]);
    body
}

fn refused(shader: &Result<HostShader, ShaderError>, why: &str) -> bool {
    matches!(shader, Err(ShaderError::Unsupported { what, .. }) if *what == why)
}

fn barrier_blocks_run_by_every_lane(p: &ir::Program) -> bool {
    let st = structure::structure(p).expect("structure");
    let every = lower::all_lane_blocks(&st).expect("lane regions");
    p.blocks
        .iter()
        .enumerate()
        .filter(|(_, block)| block.insts.iter().any(|inst| inst.name() == "s_barrier"))
        .all(|(b, _)| every[b])
}

#[test]
fn a_scalar_set_behind_an_execz_skip_and_read_after_the_join_takes_the_skip_wave_wide() {
    for (wave64, threads, host_wave32) in [
        (false, 32, true),
        (false, 32, false),
        (false, 128, true),
        (true, 64, false),
        (true, 64, true),
        (true, 128, false),
        (true, 128, true),
    ] {
        let native = native(&scalar_set_behind_a_skip(wave64, false), threads, wave64);
        let (shader, widened) = emitted(&native, host_wave32);
        let case = format!("wave64 {wave64}, {threads} threads, wave32 host {host_wave32}");
        assert!(shader.is_ok(), "{case}: {:?}", shader.err());
        assert_eq!(widened, 1, "{case}");
    }
}

#[test]
fn a_scalar_set_before_a_group_barrier_behind_the_entry_skip_takes_both_skips_wave_wide() {
    for host_wave32 in [true, false] {
        let native = native(&scalar_set_behind_a_skip(true, true), 128, true);
        let (shader, widened) = emitted(&native, host_wave32);
        assert!(
            shader.is_ok(),
            "wave32 host {host_wave32}: {:?}",
            shader.err()
        );
        assert_eq!(widened, 2, "wave32 host {host_wave32}");
    }
}

#[test]
fn a_scalar_join_whose_skipped_arm_holds_a_group_barrier_is_refused_in_a_group_of_several_waves() {
    let body = [
        s_mov_b32(16, 129),
        S_CMP_EQ_S0_0,
        0xBF84_0001,
        vop1(1, 2, 128),
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc(20, true),
        s_cbranch_execz(2),
        s_mov_b32(16, 130),
        S_BARRIER,
        s_or_exec(20, true),
        vop1(1, 0, 16),
    ];
    for host_wave32 in [true, false] {
        let (shader, _) = emitted(&native(&body, 128, true), host_wave32);
        assert!(
            refused(&shader, lower::EXECZ_BYPASSES_BARRIER),
            "wave32 host {host_wave32}: {:?}",
            shader.err()
        );
        let (shader, widened) = emitted(&native(&body, 64, true), host_wave32);
        assert!(
            shader.is_ok(),
            "one wave, wave32 host {host_wave32}: {:?}",
            shader.err()
        );
        assert_eq!(widened, 1, "one wave, wave32 host {host_wave32}");
    }
}

#[test]
fn a_scalar_vote_split_across_host_waves_inside_a_branch_is_refused_in_a_group_of_several_waves() {
    let body = [
        s_mov_b32(16, 129),
        S_CMP_EQ_S0_0,
        0xBF85_0006,
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc(20, true),
        s_cbranch_execz(1),
        s_mov_b32(16, 130),
        s_or_exec(20, true),
        vop1(1, 0, 16),
    ];
    let (shader, _) = emitted(&native(&body, 128, true), true);
    assert!(
        refused(&shader, lower::SPLIT_WAVE_VOTE),
        "{:?}",
        shader.err()
    );
    for (threads, host_wave32) in [(128, false), (64, true)] {
        let (shader, widened) = emitted(&native(&body, threads, true), host_wave32);
        let case = format!("{threads} threads, wave32 host {host_wave32}");
        assert!(shader.is_ok(), "{case}: {:?}", shader.err());
        assert_eq!(widened, 1, "{case}");
    }
}

#[test]
fn an_entry_skip_over_a_group_barrier_then_a_scalar_join_is_not_taken_for_a_loop() {
    let body = [
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc(20, true),
        s_cbranch_execz(1),
        S_BARRIER,
        s_or_exec(20, true),
        s_mov_b32(16, 129),
        v_cmp_eq_v0(32),
        s_and_saveexec_vcc(20, true),
        s_cbranch_execz(1),
        s_mov_b32(16, 130),
        s_or_exec(20, true),
        vop1(1, 0, 16),
    ];
    let native = native(&body, 128, true);
    for host_wave32 in [true, false] {
        let (shader, widened) = emitted(&native, host_wave32);
        assert!(
            shader.is_ok(),
            "wave32 host {host_wave32}: {:?}",
            shader.err()
        );
        assert_eq!(widened, 1, "wave32 host {host_wave32}");
    }
    let p = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    let mut met = ir::reconverge_entry_barrier(&p).expect("an entry skip over the barrier");
    let st = structure::structure(&met).expect("structure");
    let wide = lower::escaping_execz_branches(&met, &st);
    assert_eq!(wide.len(), 1);
    assert!(!lower::unsafe_scalar_widening(&met, &wide));
    let end = met
        .blocks
        .iter_mut()
        .find(|b| b.exit == ir::Exit::End)
        .expect("an end");
    end.exit = ir::Exit::Jump(0);
    assert!(lower::unsafe_scalar_widening(&met, &wide));
}

#[test]
fn an_entry_skip_over_a_group_barrier_meets_every_thread_at_the_barrier() {
    let body = [
        v_cmp_eq_v0(0),
        s_and_saveexec_vcc(20, true),
        s_cbranch_execz(3),
        vop1(1, 0, 129),
        S_BARRIER,
        vop1(1, 0, 130),
        s_or_exec(20, true),
    ];
    let native = native(&body, 128, true);
    let p = ir::build(&native.code, true, native.vgprs).expect("ir::build");
    assert!(!barrier_blocks_run_by_every_lane(&p));
    let met = ir::reconverge_entry_barrier(&p).expect("an entry skip over the barrier");
    assert!(barrier_blocks_run_by_every_lane(&met));
    for host_wave32 in [true, false] {
        let (shader, _) = emitted_program(&native, &p, host_wave32);
        let (met_shader, _) = emitted_program(&native, &met, host_wave32);
        let shader = shader.expect("emit");
        assert_eq!(
            shader.dxil,
            met_shader.expect("emit").dxil,
            "wave32 host {host_wave32}"
        );
    }
}

#[test]
#[ignore = "requires the title particle and vegetation DXBC containers"]
fn particle_wave32_translation_preserves_the_original_exec_branches() {
    use super::{by_hash, lane_pairs, translate};
    use std::path::PathBuf;

    let fixtures = PathBuf::from(
        std::env::var_os("LARP_TEST_PARTICLE_DXBC_DIR").expect("particle DXBC fixture directory"),
    );
    let output = std::env::var_os("LARP_TEST_PARTICLE_DXIL_DIR").map(PathBuf::from);
    let prior = lower::TEST_HOST_WAVE.get();
    struct RestoreWave(Option<u32>);
    impl Drop for RestoreWave {
        fn drop(&mut self) {
            lower::TEST_HOST_WAVE.set(self.0);
        }
    }
    let _restore = RestoreWave(prior);
    for (hash, rule) in [
        (0xc9da71da40af2e28, by_hash::Rule::WaveWideMade),
        (0xdf3cf10a274e26ca, by_hash::Rule::WaveWideMade),
        (0xe75ab410050ae3e0, by_hash::Rule::LanePairs),
    ] {
        let bytes = std::fs::read(fixtures.join(format!("{hash:016x}.dxbc"))).unwrap();
        let c = crate::Container::parse(&bytes).unwrap();
        assert_eq!(by_hash::hash(&c), hash);
        assert_eq!(by_hash::rule(&c), Some(rule));
        let native = super::translated_program(&c).unwrap();
        let StageIo::Cs(compute) = native.io else {
            panic!("{hash:016x}: expected a compute shader");
        };
        assert!(native.wave64);
        assert_eq!(compute.threads.iter().product::<u32>(), 64);
        let original = crate::spill::build(&native).unwrap();
        assert!(ir::left(&original).is_empty());
        if rule == by_hash::Rule::LanePairs {
            assert_eq!(by_hash::lds_bytes(&native.code, &compute), 0);
            assert!(original.blocks.iter().flat_map(|b| &b.insts).all(|inst| {
                inst.name() != "s_barrier"
                    && !matches!(inst.fields, crate::gfx10::Fields::Ds { .. })
            }));
        }

        lower::TEST_HOST_WAVE.set(Some(32));
        WIDENED.set(NOT_WIDENED);
        let actual = translate(&bytes).unwrap();
        let production_widened = WIDENED.get();
        let _rules = by_hash::enter(by_hash::rules(&c));
        let _hash = by_hash::enter_hash(hash);
        let _lowering = by_hash::enter_lowering(by_hash::lowering(&c));
        let structured = structure::structure(&original).unwrap();
        let io = io::raise(&original, &native).unwrap();
        let resources =
            resource::track(&original, &native.layout, native.stage, Some(&structured)).unwrap();
        let (expected, wave) = if rule == by_hash::Rule::LanePairs {
            assert_eq!(production_widened, NOT_WIDENED);
            lane_pairs(&c, &native, &original).unwrap()
        } else {
            WIDENED.set(NOT_WIDENED);
            let (wide, wave) = lower::with_made(|| {
                super::widen(
                    &c,
                    &native,
                    &original,
                    false,
                    Some((&structured, &io, &resources)),
                )
            })
            .unwrap();
            assert!((1..NOT_WIDENED).contains(&production_widened));
            assert_eq!(production_widened, WIDENED.get());
            (wide.shader, wave)
        };
        assert_eq!(wave, Some(32));
        assert!(
            actual.dxil == expected.dxil,
            "{hash:016x}: production must emit the original control flow"
        );
        if let Some(output) = &output {
            std::fs::write(output.join(format!("{hash:016x}.dxil")), &actual.dxil).unwrap();
        }

        lower::TEST_HOST_WAVE.set(Some(64));
        WIDENED.set(NOT_WIDENED);
        let actual_wide = translate(&bytes).unwrap();
        let (expected_wide, wave) =
            super::emit_program(&c, &native, &original, &structured, &io, &resources).unwrap();
        assert_eq!(wave, Some(64));
        assert_eq!(WIDENED.get(), NOT_WIDENED);
        assert!(
            actual_wide.dxil == expected_wide.shader.dxil,
            "{hash:016x}: expected native wave64"
        );
    }
}
